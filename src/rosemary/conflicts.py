"""Phase 2A conflict detection and superseded_at persistence helpers for Rosemary."""

from __future__ import annotations

import re
import sqlite3
import uuid
from typing import Any

from rosemary.config import RosemaryConfig
from rosemary.db import Database
from rosemary.providers import LLMProvider, RuleBasedLLMProvider, cosine_similarity, unpack_vector
from rosemary.tokenizer import ChineseTokenizer, is_stopword

_RESIDENCE_HINT_RE = re.compile(r"(?:住在|搬到|搬去|定居在|移居到|搬家到)")
_TOKEN_CLEAN_RE = re.compile(r"[^\w\u4e00-\u9fff]+")

DEFAULT_CONFLICT_MIN_SIMILARITY = 0.68
_VECTOR_CANDIDATE_CAP = 3
_FTS_FALLBACK_CAP = 2


def _new_conflict_id() -> str:
    return f"cfl_{uuid.uuid4().hex[:16]}"


def snapshot_part_supersessions(
    conn: sqlite3.Connection,
    entry_id: str,
) -> tuple[
    dict[tuple[str, str], tuple[str, str | None, str | None]],
    dict[str, tuple[str, str | None, str | None]],
]:
    """Snapshot `superseded_at` metadata before rebuilding/re-deriving an entry's parts.

    Implements DESIGN.md Phase-2 persistence memo:
    - Exact match key: `(seg_id, content.strip())`
    - Uniform fallback key: `seg_id` when ALL previous parts of that segment were superseded,
      so re-splitting or minor patching of a superseded segment never drops its superseded mark.
    """
    rows = conn.execute(
        """
        SELECT seg_id, content, superseded_at, superseded_by_part_id, supersede_reason
        FROM parts
        WHERE entry_id = ?
        ORDER BY part_index ASC, id ASC
        """,
        (entry_id,),
    ).fetchall()

    by_seg_content: dict[tuple[str, str], tuple[str, str | None, str | None]] = {}
    seg_total: dict[str, int] = {}
    seg_superseded: dict[str, list[tuple[str, str | None, str | None]]] = {}

    for row in rows:
        sid = str(row["seg_id"])
        seg_total[sid] = seg_total.get(sid, 0) + 1
        if row["superseded_at"] is not None:
            meta = (
                str(row["superseded_at"]),
                row["superseded_by_part_id"],
                row["supersede_reason"],
            )
            by_seg_content[(sid, str(row["content"]).strip())] = meta
            seg_superseded.setdefault(sid, []).append(meta)

    uniform_by_seg: dict[str, tuple[str, str | None, str | None]] = {}
    for sid, total_cnt in seg_total.items():
        metas = seg_superseded.get(sid, [])
        if total_cnt > 0 and len(metas) == total_cnt:
            uniform_by_seg[sid] = metas[0]

    return by_seg_content, uniform_by_seg


def resolve_preserved_supersession(
    *,
    seg_id: str,
    content: str,
    by_seg_content: dict[tuple[str, str], tuple[str, str | None, str | None]],
    uniform_by_seg: dict[str, tuple[str, str | None, str | None]],
) -> tuple[str | None, str | None, str | None]:
    """Look up preserved `(superseded_at, superseded_by_part_id, supersede_reason)` for a rebuilt part."""
    exact = by_seg_content.get((seg_id, content.strip()))
    if exact is not None:
        return exact
    uniform = uniform_by_seg.get(seg_id)
    if uniform is not None:
        return uniform
    return None, None, None


def _build_or_fts_query(tokenizer: ChineseTokenizer, text: str, max_terms: int = 16) -> str:
    """Build a safe stopword-filtered FTS5 OR query from a part's content terms."""
    content_terms = tokenizer.extract_query_terms(text, filter_stops=True)
    terms: list[str] = []
    seen: set[str] = set()
    for raw in content_terms:
        cleaned = _TOKEN_CLEAN_RE.sub("", raw).strip()
        if len(cleaned) < 2 or is_stopword(cleaned):
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            escaped = cleaned.replace('"', '""')
            terms.append(f'"{escaped}"')
            if len(terms) >= max_terms:
                break
    return " OR ".join(terms)


def detect_and_record_conflicts(
    db: Database,
    *,
    tokenizer: ChineseTokenizer,
    entry_id: str,
    new_part_ids: list[str],
    llm_provider: LLMProvider | None,
    allow_external_dark_derivation: bool,
    now_str: str,
    max_candidates: int = 3,
    embed_model_name: str | None = None,
    conflict_min_similarity: float | None = None,
    conflict_detection_enabled: bool | None = None,
    config: RosemaryConfig | None = None,
) -> list[dict[str, Any]]:
    """Detect factual contradictions between newly derived parts and existing active parts.

    Red-line invariants:
    - Honors `conflict_detection_enabled` and `conflict_min_similarity` (direct args or `config`).
    - Skips `boot` documents, deleted rows, and `is_playful = 1` parts.
    - When vectors exist for `embed_model_name` and vector use is allowed for the part's visibility,
      first filters Top 2-3 candidates by cosine similarity >= `conflict_min_similarity`
      (strictly `WHERE model_name = current_model`); otherwise falls back to stopword-filtered
      FTS Top 2.
    - Enforces `pair_sensitivity = 'dark'` whenever either part or either parent document is dark.
    - When `pair_sensitivity == 'dark'` and `not allow_external_dark_derivation`, strictly uses
      local `RuleBasedLLMProvider` and NEVER calls the external `llm_provider`.
    - Runs conflict evaluation OUTSIDE the SQLite write lock, then re-verifies liveness and
      writes `conflicts` + bidirectional `sensitivity_links` inside `BEGIN IMMEDIATE`.
    """
    effective_enabled = (
        bool(conflict_detection_enabled)
        if conflict_detection_enabled is not None
        else (bool(config.conflict_detection_enabled) if config is not None else True)
    )
    if not effective_enabled or not new_part_ids or max_candidates < 1:
        return []

    effective_min_sim = (
        float(conflict_min_similarity)
        if conflict_min_similarity is not None
        else (
            float(config.conflict_min_similarity)
            if config is not None
            else DEFAULT_CONFLICT_MIN_SIMILARITY
        )
    )
    active_model = (
        (embed_model_name if embed_model_name is not None else "")
        or (config.embed_model if config is not None else "")
    ).strip()

    vector_top_k = min(max_candidates, _VECTOR_CANDIDATE_CAP)
    fts_top_k = min(max_candidates, _FTS_FALLBACK_CAP)

    placeholders = ",".join("?" for _ in new_part_ids)
    candidate_jobs: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    with db.read_conn() as conn:
        new_parts = conn.execute(
            f"""
            SELECT
                p.id AS part_id,
                p.entry_id,
                p.doc_id,
                p.content,
                p.sensitivity,
                e.occurred_start,
                d.slug AS doc_slug,
                d.doc_type,
                d.fixed_sensitivity AS doc_fixed_sensitivity
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.id IN ({placeholders})
              AND p.entry_id = ?
              AND p.deleted_at IS NULL
              AND p.is_playful = 0
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND d.doc_type != 'boot'
            ORDER BY p.part_index ASC, p.id ASC
            """,
            [*new_part_ids, entry_id],
        ).fetchall()

        if not new_parts:
            return []

        # Preload vectors strictly for active_model when configured.
        new_part_vecs: dict[str, tuple[float, ...]] = {}
        existing_vec_rows: list[tuple[sqlite3.Row, tuple[float, ...]]] = []
        if active_model:
            np_emb_rows = conn.execute(
                f"""
                SELECT part_id, dim, vector
                FROM part_embeddings
                WHERE model_name = ?
                  AND part_id IN ({placeholders})
                """,
                [active_model, *new_part_ids],
            ).fetchall()
            for erow in np_emb_rows:
                try:
                    new_part_vecs[str(erow["part_id"])] = unpack_vector(
                        erow["vector"], expected_dim=int(erow["dim"])
                    )
                except ValueError:
                    continue

            if new_part_vecs:
                sens_guard = (
                    ""
                    if allow_external_dark_derivation
                    else "AND p.sensitivity = 'light' AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
                )
                raw_existing_embs = conn.execute(
                    f"""
                    SELECT
                        p.id AS part_id,
                        p.entry_id,
                        p.doc_id,
                        p.content,
                        p.sensitivity,
                        e.occurred_start,
                        d.slug AS doc_slug,
                        d.fixed_sensitivity AS doc_fixed_sensitivity,
                        pe.dim,
                        pe.vector
                    FROM part_embeddings pe
                    JOIN parts p ON p.id = pe.part_id
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = p.doc_id
                    WHERE pe.model_name = ?
                      AND p.entry_id != ?
                      AND p.deleted_at IS NULL
                      AND p.superseded_at IS NULL
                      AND p.is_playful = 0
                      AND e.deleted_at IS NULL
                      AND d.deleted_at IS NULL
                      AND d.doc_type != 'boot'
                      {sens_guard}
                    """,
                    (active_model, entry_id),
                ).fetchall()
                for erow in raw_existing_embs:
                    try:
                        vec = unpack_vector(erow["vector"], expected_dim=int(erow["dim"]))
                    except ValueError:
                        continue
                    existing_vec_rows.append((erow, vec))

        for np in new_parts:
            np_dict = dict(np)
            np_is_dark = (
                np_dict["sensitivity"] == "dark"
                or np_dict["doc_fixed_sensitivity"] == "dark"
            )
            vector_allowed = bool(active_model) and (allow_external_dark_derivation or not np_is_dark)
            np_vec = new_part_vecs.get(np_dict["part_id"]) if vector_allowed else None

            candidates: list[sqlite3.Row] = []

            if np_vec is not None and existing_vec_rows:
                # Vector primary channel: strictly model-isolated high-similarity Top 2-3.
                scored: list[tuple[float, str, str, sqlite3.Row]] = []
                np_dim = len(np_vec)
                for cand_row, cand_vec in existing_vec_rows:
                    if len(cand_vec) != np_dim:
                        continue
                    sim = cosine_similarity(np_vec, cand_vec)
                    if sim >= effective_min_sim:
                        scored.append(
                            (sim, str(cand_row["occurred_start"] or ""), str(cand_row["part_id"]), cand_row)
                        )
                scored.sort(key=lambda item: item[2])
                scored.sort(key=lambda item: item[1], reverse=True)
                scored.sort(key=lambda item: item[0], reverse=True)
                candidates = [item[3] for item in scored[:vector_top_k]]
            else:
                # Fallback when no vector exists or external dark derivation is disabled:
                # stopword-filtered FTS Top 2 (+ lightweight residence hint within Top 2).
                found_ids: set[str] = set()
                fts_or_query = _build_or_fts_query(tokenizer, np_dict["content"])
                if fts_or_query:
                    try:
                        fts_rows = conn.execute(
                            """
                            SELECT
                                p.id AS part_id,
                                p.entry_id,
                                p.doc_id,
                                p.content,
                                p.sensitivity,
                                e.occurred_start,
                                d.slug AS doc_slug,
                                d.fixed_sensitivity AS doc_fixed_sensitivity
                            FROM parts_fts
                            JOIN parts p ON p.id = parts_fts.part_id
                            JOIN entries e ON e.id = p.entry_id
                            JOIN documents d ON d.id = p.doc_id
                            WHERE parts_fts MATCH ?
                              AND p.entry_id != ?
                              AND p.deleted_at IS NULL
                              AND p.superseded_at IS NULL
                              AND p.is_playful = 0
                              AND e.deleted_at IS NULL
                              AND d.deleted_at IS NULL
                              AND d.doc_type != 'boot'
                            ORDER BY bm25(parts_fts) ASC, e.occurred_start DESC, p.id ASC
                            LIMIT ?
                            """,
                            (fts_or_query, entry_id, fts_top_k),
                        ).fetchall()
                        for row in fts_rows:
                            if row["part_id"] not in found_ids:
                                found_ids.add(row["part_id"])
                                candidates.append(row)
                    except sqlite3.OperationalError:
                        pass

                # Lightweight fallback for residence/move changes where city names don't overlap lexically
                if len(candidates) < fts_top_k and _RESIDENCE_HINT_RE.search(np_dict["content"]):
                    remaining = fts_top_k - len(candidates)
                    res_rows = conn.execute(
                        """
                        SELECT
                            p.id AS part_id,
                            p.entry_id,
                            p.doc_id,
                            p.content,
                            p.sensitivity,
                            e.occurred_start,
                            d.slug AS doc_slug,
                            d.fixed_sensitivity AS doc_fixed_sensitivity
                        FROM parts p
                        JOIN entries e ON e.id = p.entry_id
                        JOIN documents d ON d.id = p.doc_id
                        WHERE p.entry_id != ?
                          AND p.deleted_at IS NULL
                          AND p.superseded_at IS NULL
                          AND p.is_playful = 0
                          AND e.deleted_at IS NULL
                          AND d.deleted_at IS NULL
                          AND d.doc_type != 'boot'
                          AND (
                              p.content LIKE '%住在%'
                              OR p.content LIKE '%搬到%'
                              OR p.content LIKE '%搬去%'
                              OR p.content LIKE '%定居在%'
                          )
                        ORDER BY e.occurred_start DESC, p.id ASC
                        LIMIT ?
                        """,
                        (entry_id, remaining + len(found_ids)),
                    ).fetchall()
                    for row in res_rows:
                        if row["part_id"] not in found_ids and len(candidates) < fts_top_k:
                            found_ids.add(row["part_id"])
                            candidates.append(row)

            for cand in candidates:
                cand_dict = dict(cand)
                pair_sens = (
                    "dark"
                    if (
                        np_dict["sensitivity"] == "dark"
                        or np_dict["doc_fixed_sensitivity"] == "dark"
                        or cand_dict["sensitivity"] == "dark"
                        or cand_dict["doc_fixed_sensitivity"] == "dark"
                    )
                    else "light"
                )
                candidate_jobs.append((np_dict, cand_dict, pair_sens))

    if not candidate_jobs:
        return []

    local_provider = RuleBasedLLMProvider()
    detected: list[tuple[str, str, str, str]] = []

    # Run model/rule conflict checks strictly OUTSIDE the SQLite write lock.
    for np_dict, cand_dict, pair_sens in candidate_jobs:
        if pair_sens == "dark" and not allow_external_dark_derivation:
            provider: LLMProvider = local_provider
        else:
            provider = llm_provider if llm_provider is not None else local_provider

        verdict = provider.detect_conflict(
            np_dict["content"],
            cand_dict["content"],
            new_context=f"{np_dict['doc_slug']} ({np_dict['occurred_start']})",
            existing_context=f"{cand_dict['doc_slug']} ({cand_dict['occurred_start']})",
        )
        if bool(verdict.get("is_conflict", False)):
            evidence = str(verdict.get("evidence") or "新旧记忆存在事实矛盾或状态更新").strip()
            detected.append((np_dict["part_id"], cand_dict["part_id"], evidence, pair_sens))

    if not detected:
        return []

    created_conflicts: list[dict[str, Any]] = []
    with db.write_tx() as conn:
        for new_pid, existing_pid, evidence, pair_sens in detected:
            new_row = conn.execute(
                """
                SELECT p.id, p.sensitivity, p.deleted_at, d.fixed_sensitivity
                FROM parts p
                JOIN documents d ON d.id = p.doc_id
                WHERE p.id = ?
                """,
                (new_pid,),
            ).fetchone()
            old_row = conn.execute(
                """
                SELECT p.id, p.sensitivity, p.deleted_at, p.superseded_at, d.fixed_sensitivity
                FROM parts p
                JOIN documents d ON d.id = p.doc_id
                WHERE p.id = ?
                """,
                (existing_pid,),
            ).fetchone()
            if (
                new_row is None
                or new_row["deleted_at"] is not None
                or old_row is None
                or old_row["deleted_at"] is not None
                or old_row["superseded_at"] is not None
            ):
                continue

            dup = conn.execute(
                "SELECT id FROM conflicts WHERE new_part_id = ? AND existing_part_id = ? LIMIT 1",
                (new_pid, existing_pid),
            ).fetchone()
            if dup is not None:
                continue

            final_sens = (
                "dark"
                if (
                    pair_sens == "dark"
                    or new_row["sensitivity"] == "dark"
                    or new_row["fixed_sensitivity"] == "dark"
                    or old_row["sensitivity"] == "dark"
                    or old_row["fixed_sensitivity"] == "dark"
                )
                else "light"
            )
            conflict_id = _new_conflict_id()
            conn.execute(
                """
                INSERT INTO conflicts (
                    id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (conflict_id, new_pid, existing_pid, evidence, final_sens, now_str),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO sensitivity_links (source_type, source_id, target_type, target_id)
                VALUES ('part', ?, 'conflict', ?), ('part', ?, 'conflict', ?)
                """,
                (new_pid, conflict_id, existing_pid, conflict_id),
            )
            created_conflicts.append(
                {
                    "id": conflict_id,
                    "new_part_id": new_pid,
                    "existing_part_id": existing_pid,
                    "evidence": evidence,
                    "sensitivity": final_sens,
                    "status": "pending",
                    "created_at": now_str,
                }
            )

    return created_conflicts
