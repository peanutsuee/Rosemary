"""Online-safe embedding reindexing for Rosemary."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from rosemary.errors import ValidationError
from rosemary.providers import EmbeddingProvider, normalize_cues, pack_vector

if TYPE_CHECKING:
    from rosemary.service import RosemaryService

_SQLITE_NON_EMPTY_CONTENT_EXPR = "trim(p.content, char(9, 10, 13, 32)) != ''"


def _eligible_sensitivity_clause(
    *,
    include_dark: bool,
    allow_external_dark_derivation: bool,
) -> str:
    if include_dark and allow_external_dark_derivation:
        return ""
    return "AND p.sensitivity = 'light' AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity != 'dark')"


def count_missing_embeddings(
    service: RosemaryService,
    *,
    include_dark: bool = False,
) -> dict[str, Any]:
    """Count active eligible parts and how many are missing vectors for the configured embed model.

    Respects BOTH:
    - `include_dark=False` (Day mode): strictly hides dark parts (zero dark count leakage).
    - `service.config.allow_external_dark_derivation=False`: excludes dark parts even when `include_dark=True`.
    """
    provider = getattr(service, "embed_provider", None)
    raw_model_name = getattr(provider, "model_name", None) if provider is not None else None
    if not isinstance(raw_model_name, str) or not raw_model_name.strip():
        return {
            "configured": False,
            "model_name": None,
            "total_parts": 0,
            "indexed_parts": 0,
            "missing_parts": 0,
        }

    model_name = raw_model_name.strip()
    sens_clause = _eligible_sensitivity_clause(
        include_dark=bool(include_dark),
        allow_external_dark_derivation=bool(service.config.allow_external_dark_derivation),
    )

    with service.db.read_conn() as conn:
        row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_parts,
                COUNT(pe.part_id) AS indexed_parts
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            LEFT JOIN part_embeddings pe
                ON pe.part_id = p.id AND pe.model_name = ?
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND {_SQLITE_NON_EMPTY_CONTENT_EXPR}
              {sens_clause}
            """,
            (model_name,),
        ).fetchone()

    total_parts = int(row["total_parts"] or 0) if row is not None else 0
    indexed_parts = int(row["indexed_parts"] or 0) if row is not None else 0
    missing_parts = max(0, total_parts - indexed_parts)

    return {
        "configured": True,
        "model_name": model_name,
        "total_parts": total_parts,
        "indexed_parts": indexed_parts,
        "missing_parts": missing_parts,
    }


def _load_existing_cue_keys(
    conn: Any,
    *,
    model_name: str,
    part_ids: list[str],
    chunk_size: int = 400,
) -> set[tuple[str, int]]:
    existing: set[tuple[str, int]] = set()
    if not part_ids:
        return existing
    for start in range(0, len(part_ids), chunk_size):
        chunk = part_ids[start : start + chunk_size]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"""
            SELECT part_id, cue_index
            FROM part_cue_embeddings
            WHERE model_name = ?
              AND part_id IN ({placeholders})
            """,
            [model_name, *chunk],
        ).fetchall()
        for row in rows:
            existing.add((str(row["part_id"]), int(row["cue_index"])))
    return existing


def reindex_missing_embeddings(
    service: RosemaryService,
    embed_provider: EmbeddingProvider,
    *,
    batch_size: int = 32,
    max_parts: int | None = None,
) -> dict[str, Any]:
    """Incrementally embed ONLY active non-deleted parts (and cues) missing vectors for `embed_provider.model_name`.

    Safety guarantees:
    - Strictly respects `service.config.allow_external_dark_derivation`.
    - Computes embeddings OUTSIDE SQLite write locks in `batch_size` chunks.
    - Re-verifies parts are still active (and sensitivity-eligible) inside `write_tx()` before upserting.
    - When `max_parts` is set (>0), embeds at most `max_parts` missing parts in this invocation
      and returns the exact `remaining_missing_parts` count afterward.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValidationError("batch_size must be an integer >= 1", code="invalid_batch_size")
    if max_parts is not None:
        if not isinstance(max_parts, int) or isinstance(max_parts, bool) or max_parts < 1:
            raise ValidationError("max_parts must be an integer >= 1", code="invalid_max_parts")

    model_name = getattr(embed_provider, "model_name", "")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError("embed_provider must expose a non-empty model_name", code="invalid_embed_model")
    model_name = model_name.strip()

    allow_ext_dark = bool(service.config.allow_external_dark_derivation)
    sens_clause = _eligible_sensitivity_clause(
        include_dark=True,
        allow_external_dark_derivation=allow_ext_dark,
    )

    with service.db.read_conn() as conn:
        limit_sql = "LIMIT ?" if max_parts is not None else ""
        params: list[Any] = [model_name]
        if max_parts is not None:
            params.append(max_parts)

        missing_rows = conn.execute(
            f"""
            SELECT p.id AS part_id, p.content, p.cues_json
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            LEFT JOIN part_embeddings pe
                ON pe.part_id = p.id AND pe.model_name = ?
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND {_SQLITE_NON_EMPTY_CONTENT_EXPR}
              AND pe.part_id IS NULL
              {sens_clause}
            ORDER BY p.created_at ASC, p.id ASC
            {limit_sql}
            """,
            params,
        ).fetchall()

        parts_to_index: list[tuple[str, str]] = [
            (str(row["part_id"]), str(row["content"]))
            for row in missing_rows
            if isinstance(row["content"], str) and row["content"].strip()
        ]

        # Collect cues for selected missing parts, plus (when budget allows) already-indexed parts
        # whose cue embeddings are still missing for `model_name`.
        extra_cue_rows: list[Any] = []
        if max_parts is None or len(missing_rows) < max_parts:
            extra_cue_rows = conn.execute(
                f"""
                SELECT p.id AS part_id, p.cues_json
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                JOIN part_embeddings pe
                    ON pe.part_id = p.id AND pe.model_name = ?
                WHERE p.deleted_at IS NULL
                  AND e.deleted_at IS NULL
                  AND d.deleted_at IS NULL
                  AND {_SQLITE_NON_EMPTY_CONTENT_EXPR}
                  AND p.cues_json IS NOT NULL
                  AND trim(p.cues_json, char(9, 10, 13, 32)) != ''
                  {sens_clause}
                ORDER BY p.created_at ASC, p.id ASC
                """,
                (model_name,),
            ).fetchall()

        cue_candidate_rows = [*missing_rows, *extra_cue_rows]
        cue_part_ids = [
            str(row["part_id"])
            for row in cue_candidate_rows
            if row["cues_json"]
        ]
        existing_cue_keys = _load_existing_cue_keys(
            conn,
            model_name=model_name,
            part_ids=cue_part_ids,
        )

    cues_to_index: list[tuple[str, int, str]] = []
    extra_cue_parts_used = 0
    remaining_cue_part_budget = (
        None if max_parts is None else max(0, max_parts - len(missing_rows))
    )
    missing_row_ids = {str(row["part_id"]) for row in missing_rows}

    for row in cue_candidate_rows:
        raw_cues_json = row["cues_json"]
        if not raw_cues_json:
            continue
        try:
            parsed_cues = json.loads(raw_cues_json)
        except (TypeError, ValueError):
            continue
        cleaned_cues = normalize_cues(parsed_cues)
        if not cleaned_cues:
            continue
        part_id = str(row["part_id"])
        part_missing_cues = [
            (part_id, cue_idx, cue_text)
            for cue_idx, cue_text in enumerate(cleaned_cues)
            if (part_id, cue_idx) not in existing_cue_keys
        ]
        if not part_missing_cues:
            continue
        if part_id not in missing_row_ids and remaining_cue_part_budget is not None:
            if extra_cue_parts_used >= remaining_cue_part_budget:
                break
            extra_cue_parts_used += 1
        cues_to_index.extend(part_missing_cues)

    indexed_parts = 0
    indexed_cues = 0
    batch_count = 0

    for start in range(0, len(parts_to_index), batch_size):
        batch = parts_to_index[start : start + batch_size]
        texts = [content for _, content in batch]
        vectors = embed_provider.embed_texts(texts)
        if len(vectors) != len(batch):
            raise ValidationError(
                f"Embedding provider returned {len(vectors)} vectors for batch of {len(batch)} parts",
                code="embed_count_mismatch",
            )
        batch_count += 1

        batch_ids = [pid for pid, _ in batch]
        placeholders = ",".join("?" for _ in batch_ids)

        with service.db.write_tx() as conn:
            still_active = {
                row["id"]
                for row in conn.execute(
                    f"""
                    SELECT p.id
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = p.doc_id
                    WHERE p.id IN ({placeholders})
                      AND p.deleted_at IS NULL
                      AND e.deleted_at IS NULL
                      AND d.deleted_at IS NULL
                      {sens_clause}
                    """,
                    batch_ids,
                ).fetchall()
            }
            for (part_id, _), vec in zip(batch, vectors):
                if part_id not in still_active:
                    continue
                dim = len(vec)
                if dim <= 0:
                    raise ValidationError(
                        f"Embedding provider returned empty vector for part {part_id}",
                        code="empty_embedding_vector",
                    )
                conn.execute(
                    """
                    INSERT INTO part_embeddings (part_id, model_name, dim, vector)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(part_id, model_name) DO UPDATE SET
                        dim    = excluded.dim,
                        vector = excluded.vector
                    """,
                    (part_id, model_name, dim, pack_vector(vec)),
                )
                indexed_parts += 1

    for start in range(0, len(cues_to_index), batch_size):
        cue_batch = cues_to_index[start : start + batch_size]
        cue_texts = [cue_text for _, _, cue_text in cue_batch]
        cue_vectors = embed_provider.embed_texts(cue_texts)
        if len(cue_vectors) != len(cue_batch):
            raise ValidationError(
                f"Embedding provider returned {len(cue_vectors)} cue vectors for batch of {len(cue_batch)} cues",
                code="embed_count_mismatch",
            )
        batch_count += 1

        cue_part_ids_batch = list(dict.fromkeys(pid for pid, _, _ in cue_batch))
        placeholders = ",".join("?" for _ in cue_part_ids_batch)
        with service.db.write_tx() as conn:
            still_active = {
                row["id"]
                for row in conn.execute(
                    f"""
                    SELECT p.id
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = p.doc_id
                    WHERE p.id IN ({placeholders})
                      AND p.deleted_at IS NULL
                      AND e.deleted_at IS NULL
                      AND d.deleted_at IS NULL
                      {sens_clause}
                    """,
                    cue_part_ids_batch,
                ).fetchall()
            }
            for (part_id, cue_idx, _), vec in zip(cue_batch, cue_vectors):
                if part_id not in still_active:
                    continue
                dim = len(vec)
                if dim <= 0:
                    raise ValidationError(
                        f"Embedding provider returned empty cue vector for part {part_id} cue {cue_idx}",
                        code="empty_embedding_vector",
                    )
                conn.execute(
                    """
                    INSERT INTO part_cue_embeddings (part_id, cue_index, model_name, dim, vector)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(part_id, cue_index, model_name) DO UPDATE SET
                        dim    = excluded.dim,
                        vector = excluded.vector
                    """,
                    (part_id, cue_idx, model_name, dim, pack_vector(vec)),
                )
                indexed_cues += 1

    with service.db.read_conn() as conn:
        rem_row = conn.execute(
            f"""
            SELECT COUNT(*) AS remaining
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            LEFT JOIN part_embeddings pe
                ON pe.part_id = p.id AND pe.model_name = ?
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND {_SQLITE_NON_EMPTY_CONTENT_EXPR}
              AND pe.part_id IS NULL
              {sens_clause}
            """,
            (model_name,),
        ).fetchone()
    remaining_missing_parts = int(rem_row["remaining"] or 0) if rem_row is not None else 0

    return {
        "model_name": model_name,
        "indexed_parts": indexed_parts,
        "indexed_cues": indexed_cues,
        "remaining_missing_parts": remaining_missing_parts,
        "batches": batch_count,
    }


def reindex_embeddings(
    service: RosemaryService,
    embed_provider: EmbeddingProvider,
    *,
    batch_size: int = 32,
    clear_old_models: bool = False,
) -> dict[str, Any]:
    """Recompute embeddings for all non-deleted parts under `embed_provider.model_name`.

    Safety guarantees:
    - Computes vectors in batches OUTSIDE the SQLite write lock.
    - Upserts new `model_name` embeddings FIRST before optionally removing old model rows
      (`clear_old_models=True`), so concurrent `recall` stays live and gracefully degrades
      to pure BM25 while the new model index is being built.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValidationError("batch_size must be an integer >= 1", code="invalid_batch_size")

    model_name = getattr(embed_provider, "model_name", "")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError("embed_provider must expose a non-empty model_name", code="invalid_embed_model")
    model_name = model_name.strip()

    allow_ext_dark = bool(service.config.allow_external_dark_derivation)
    sens_clause = (
        ""
        if allow_ext_dark
        else "AND p.sensitivity = 'light' AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity != 'dark')"
    )

    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT p.id AS part_id, p.content, p.cues_json
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              {sens_clause}
            ORDER BY p.created_at ASC, p.id ASC
            """
        ).fetchall()

    parts_to_index: list[tuple[str, str]] = [
        (str(row["part_id"]), str(row["content"]))
        for row in rows
        if isinstance(row["content"], str) and row["content"].strip()
    ]

    cues_to_index: list[tuple[str, int, str]] = []
    for row in rows:
        raw_cues_json = row["cues_json"]
        if not raw_cues_json:
            continue
        try:
            parsed_cues = json.loads(raw_cues_json)
        except (TypeError, ValueError):
            continue
        cleaned_cues = normalize_cues(parsed_cues)
        part_id = str(row["part_id"])
        for cue_idx, cue_text in enumerate(cleaned_cues):
            cues_to_index.append((part_id, cue_idx, cue_text))

    total_parts = len(parts_to_index)
    indexed_parts = 0
    indexed_cues = 0
    skipped_deleted_during_run = 0
    batch_count = 0
    vector_dim: int | None = None

    active_sens_clause = (
        ""
        if allow_ext_dark
        else "AND p.sensitivity = 'light' AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity != 'dark')"
    )

    for start in range(0, total_parts, batch_size):
        batch = parts_to_index[start : start + batch_size]
        texts = [content for _, content in batch]
        vectors = embed_provider.embed_texts(texts)
        if len(vectors) != len(batch):
            raise ValidationError(
                f"Embedding provider returned {len(vectors)} vectors for batch of {len(batch)} parts",
                code="embed_count_mismatch",
            )
        batch_count += 1

        batch_ids = [pid for pid, _ in batch]
        placeholders = ",".join("?" for _ in batch_ids)

        with service.db.write_tx() as conn:
            still_active = {
                row["id"]
                for row in conn.execute(
                    f"""
                    SELECT p.id
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = p.doc_id
                    WHERE p.id IN ({placeholders})
                      AND p.deleted_at IS NULL
                      AND e.deleted_at IS NULL
                      AND d.deleted_at IS NULL
                      {active_sens_clause}
                    """,
                    batch_ids,
                ).fetchall()
            }
            for (part_id, _), vec in zip(batch, vectors):
                if part_id not in still_active:
                    skipped_deleted_during_run += 1
                    continue
                dim = len(vec)
                if dim <= 0:
                    raise ValidationError(
                        f"Embedding provider returned empty vector for part {part_id}",
                        code="empty_embedding_vector",
                    )
                vector_dim = dim
                conn.execute(
                    """
                    INSERT INTO part_embeddings (part_id, model_name, dim, vector)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(part_id, model_name) DO UPDATE SET
                        dim    = excluded.dim,
                        vector = excluded.vector
                    """,
                    (part_id, model_name, dim, pack_vector(vec)),
                )
                indexed_parts += 1

    # Reindex cross-topic cue embeddings (only calls embed_texts when cues exist).
    for start in range(0, len(cues_to_index), batch_size):
        cue_batch = cues_to_index[start : start + batch_size]
        cue_texts = [cue_text for _, _, cue_text in cue_batch]
        cue_vectors = embed_provider.embed_texts(cue_texts)
        if len(cue_vectors) != len(cue_batch):
            raise ValidationError(
                f"Embedding provider returned {len(cue_vectors)} cue vectors for batch of {len(cue_batch)} cues",
                code="embed_count_mismatch",
            )

        cue_part_ids = list(dict.fromkeys(pid for pid, _, _ in cue_batch))
        placeholders = ",".join("?" for _ in cue_part_ids)
        with service.db.write_tx() as conn:
            still_active = {
                row["id"]
                for row in conn.execute(
                    f"""
                    SELECT p.id
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = p.doc_id
                    WHERE p.id IN ({placeholders})
                      AND p.deleted_at IS NULL
                      AND e.deleted_at IS NULL
                      AND d.deleted_at IS NULL
                      {active_sens_clause}
                    """,
                    cue_part_ids,
                ).fetchall()
            }
            for (part_id, cue_idx, _), vec in zip(cue_batch, cue_vectors):
                if part_id not in still_active:
                    continue
                dim = len(vec)
                if dim <= 0:
                    raise ValidationError(
                        f"Embedding provider returned empty cue vector for part {part_id} cue {cue_idx}",
                        code="empty_embedding_vector",
                    )
                vector_dim = dim
                conn.execute(
                    """
                    INSERT INTO part_cue_embeddings (part_id, cue_index, model_name, dim, vector)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(part_id, cue_index, model_name) DO UPDATE SET
                        dim    = excluded.dim,
                        vector = excluded.vector
                    """,
                    (part_id, cue_idx, model_name, dim, pack_vector(vec)),
                )
                indexed_cues += 1

    cleared_old_models = 0
    cleared_old_cue_models = 0
    if clear_old_models:
        with service.db.write_tx() as conn:
            cur = conn.execute(
                "DELETE FROM part_embeddings WHERE model_name != ?",
                (model_name,),
            )
            cleared_old_models = int(cur.rowcount)
            cue_cur = conn.execute(
                "DELETE FROM part_cue_embeddings WHERE model_name != ?",
                (model_name,),
            )
            cleared_old_cue_models = int(cue_cur.rowcount)

    return {
        "model_name": model_name,
        "batch_size": batch_size,
        "total_parts": total_parts,
        "indexed_parts": indexed_parts,
        "indexed_cues": indexed_cues,
        "skipped_concurrently_deleted": skipped_deleted_during_run,
        "batches": batch_count,
        "dim": vector_dim,
        "cleared_old_models": cleared_old_models,
        "cleared_old_cue_models": cleared_old_cue_models,
    }
