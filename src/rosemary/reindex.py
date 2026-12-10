"""Online-safe embedding reindexing for Rosemary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rosemary.errors import ValidationError
from rosemary.providers import EmbeddingProvider, pack_vector

if TYPE_CHECKING:
    from rosemary.service import RosemaryService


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
    sens_clause = "" if allow_ext_dark else "AND p.sensitivity = 'light'"

    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT p.id AS part_id, p.content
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

    total_parts = len(parts_to_index)
    indexed_parts = 0
    skipped_deleted_during_run = 0
    batch_count = 0
    vector_dim: int | None = None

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

        active_sens_clause = "" if allow_ext_dark else "AND sensitivity = 'light'"
        with service.db.write_tx() as conn:
            still_active = {
                row["id"]
                for row in conn.execute(
                    f"SELECT id FROM parts WHERE id IN ({placeholders}) AND deleted_at IS NULL {active_sens_clause}",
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

    cleared_old_models = 0
    if clear_old_models:
        with service.db.write_tx() as conn:
            cur = conn.execute(
                "DELETE FROM part_embeddings WHERE model_name != ?",
                (model_name,),
            )
            cleared_old_models = int(cur.rowcount)

    return {
        "model_name": model_name,
        "batch_size": batch_size,
        "total_parts": total_parts,
        "indexed_parts": indexed_parts,
        "skipped_concurrently_deleted": skipped_deleted_during_run,
        "batches": batch_count,
        "dim": vector_dim,
        "cleared_old_models": cleared_old_models,
    }
