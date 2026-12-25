"""Hybrid Chinese retrieval (FTS5 BM25 + CJK short LIKE fallback + Vector RRF) for Rosemary."""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timedelta
from typing import Any
from weakref import WeakKeyDictionary

from rosemary.db import Database
from rosemary.errors import ValidationError
from rosemary.providers import EmbeddingProvider, cosine_similarity, unpack_vector
from rosemary.time_utils import DEFAULT_DAY_CUTOFF, DEFAULT_TZ, compute_diary_date, now_iso
from rosemary.tokenizer import ChineseTokenizer, is_stopword

_VALID_RECALL_MODES = frozenset({"hybrid", "exact", "flashback"})
_VALID_SCOPES_AS_DOC_TYPES = frozenset({"diary", "topic", "boot"})
_SHORT_CJK_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf]{1,2}$")

# Extract custom proper nouns / glossary terms from light boot documents
_DELIMITED_TERM_RE = re.compile(
    r"[「『【《`\"]([^「」『』【】《》`\"\n]{2,16})[」』】》`\"]|\*\*([^\*\n]{2,16})\*\*"
)
_KV_LINE_RE = re.compile(
    r"(?:^|\n)\s*[-*•]?\s*([\u4e00-\u9fffA-Za-z0-9_]{1,10})\s*[：:]\s*([^\n]+)"
)
_TERM_SPLIT_RE = re.compile(r"[、,，/／|｜\s;；()（）「」『』【】《》]+")
_CLEAN_DELIMITED_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_]{2,16}$")
_ASCII_TERM_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.+-]{1,15}$")
_CJK_PROPER_TERM_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf]{2,6}$")
_MIXED_PROPER_TERM_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_]{2,10}$")
_SENTENCE_PUNCT_RE = re.compile(r"[。！？!?]")
_CLAUSE_CHAR_RE = re.compile(r"[的了着过不别要是就在有会能都很太请把被让给说写提用而但因所若]")
_PROSE_KV_KEY_SUFFIXES: tuple[str, ...] = (
    "规矩",
    "规则",
    "原则",
    "底线",
    "风格",
    "说明",
    "备注",
    "习惯",
    "注意",
    "要求",
    "偏好",
    "总结",
    "摘要",
    "记录",
    "简介",
    "描述",
    "目标",
    "计划",
    "约定",
    "提醒",
    "背景",
    "正文",
    "内容",
    "原因",
    "理由",
)

RRF_K = 60
DEFAULT_MIN_VECTOR_SIMILARITY = 0.45

# Cache light boot custom-dict sync per (tokenizer, db_file) keyed by latest boot watermark.
_LIGHT_BOOT_CACHE: WeakKeyDictionary[
    ChineseTokenizer,
    dict[str, tuple[tuple[int, int, str, str], list[str]]],
] = WeakKeyDictionary()


def extract_custom_terms_from_text(text: str) -> list[str]:
    """Extract candidate proper nouns / custom dictionary terms from light boot text.

    Strictly avoids swallowing long prose clauses after colons into jieba's custom dict.
    """
    if not text:
        return []

    terms: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        cleaned = candidate.strip()
        if not cleaned or cleaned in seen or is_stopword(cleaned):
            return
        seen.add(cleaned)
        terms.append(cleaned)

    for match in _DELIMITED_TERM_RE.finditer(text):
        raw = (match.group(1) or match.group(2) or "").strip()
        if not raw or not _CLEAN_DELIMITED_RE.match(raw):
            continue
        # Reject long prose phrases inside quotes/bold markers
        if not raw.isascii() and len(raw) > 8 and _CLAUSE_CHAR_RE.search(raw):
            continue
        _add(raw)

    for match in _KV_LINE_RE.finditer(text):
        key = match.group(1).strip()
        rhs = match.group(2).strip()
        if not rhs:
            continue
        if any(key == suf or key.endswith(suf) for suf in _PROSE_KV_KEY_SUFFIXES):
            continue
        if _SENTENCE_PUNCT_RE.search(rhs):
            continue
        for piece in _TERM_SPLIT_RE.split(rhs):
            cleaned = piece.strip()
            if not cleaned:
                continue
            if _ASCII_TERM_RE.match(cleaned):
                _add(cleaned)
            elif _CJK_PROPER_TERM_RE.match(cleaned):
                if not _CLAUSE_CHAR_RE.search(cleaned):
                    _add(cleaned)
            elif _MIXED_PROPER_TERM_RE.match(cleaned) and len(cleaned) <= 8:
                if not _CLAUSE_CHAR_RE.search(cleaned):
                    _add(cleaned)

    return terms


def _get_main_db_file(conn: sqlite3.Connection) -> str:
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error:
        return ""
    for row in rows:
        name = row["name"] if isinstance(row, sqlite3.Row) else row[1]
        if name == "main":
            file_path = row["file"] if isinstance(row, sqlite3.Row) else row[2]
            return str(file_path or "")
    return ""


def load_light_boot_custom_terms(
    conn: sqlite3.Connection,
    tokenizer: ChineseTokenizer,
    *,
    force: bool = False,
) -> list[str]:
    """Auto-load custom dictionary terms from ONLY light boot documents.

    Strictly filters `d.doc_type = 'boot' AND d.fixed_sensitivity = 'light'` so
    dark boot terms NEVER leak into the shared light tokenizer.
    Caches sync by latest light boot watermark (`COUNT`, `SUM(version)`, `MAX(updated_at)`)
    so repeated retrievals do not rescan/reparse light boot documents.
    """
    wm_row = conn.execute(
        """
        SELECT
            COUNT(e.id) AS entry_cnt,
            COALESCE(SUM(e.version), 0) AS version_sum,
            COALESCE(MAX(e.updated_at), '') AS max_entry_updated,
            COALESCE(MAX(d.updated_at), '') AS max_doc_updated
        FROM entries e
        JOIN documents d ON d.id = e.doc_id
        WHERE d.doc_type = 'boot'
          AND d.fixed_sensitivity = 'light'
          AND d.deleted_at IS NULL
          AND e.deleted_at IS NULL
        """
    ).fetchone()
    watermark = (
        int(wm_row["entry_cnt"]),
        int(wm_row["version_sum"]),
        str(wm_row["max_entry_updated"]),
        str(wm_row["max_doc_updated"]),
    )

    db_file = _get_main_db_file(conn)
    if not force and db_file:
        tok_cache = _LIGHT_BOOT_CACHE.get(tokenizer)
        if tok_cache is not None:
            cached = tok_cache.get(db_file)
            if cached is not None and cached[0] == watermark:
                return list(cached[1])

    candidates: list[str] = []
    if watermark[0] > 0:
        rows = conn.execute(
            """
            SELECT e.raw_segments_json
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'boot'
              AND d.fixed_sensitivity = 'light'
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
            ORDER BY d.slug ASC, e.seq ASC
            """
        ).fetchall()

        for row in rows:
            try:
                segments = json.loads(row["raw_segments_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            for seg in segments:
                if isinstance(seg, dict) and seg.get("sensitivity") == "light":
                    content = seg.get("content")
                    if isinstance(content, str) and content.strip():
                        candidates.extend(extract_custom_terms_from_text(content))

        if candidates:
            tokenizer.add_terms(candidates)

    if db_file:
        tok_cache = _LIGHT_BOOT_CACHE.setdefault(tokenizer, {})
        tok_cache[db_file] = (watermark, list(candidates))

    return candidates


def _escape_like_pattern(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_common_filters(
    *,
    include_dark: bool,
    scope: str | None,
    date_from: str | None,
    date_to: str | None,
    include_superseded: bool,
    include_archived: bool,
    only_key: bool,
    only_resurfaceable: bool,
    exclude_doc_types: Sequence[str] | set[str] | None,
    exclude_entry_ids: Sequence[str] | set[str] | None,
) -> tuple[list[str], list[Any]]:
    clauses: list[str] = [
        "d.deleted_at IS NULL",
        "e.deleted_at IS NULL",
        "p.deleted_at IS NULL",
    ]
    params: list[Any] = []

    if not include_dark:
        clauses.append("p.sensitivity = 'light'")
        clauses.append("(d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')")

    if not include_superseded:
        clauses.append("p.superseded_at IS NULL")

    if not include_archived:
        clauses.append("(d.doc_type != 'topic' OR d.status = 'active')")

    if only_key:
        clauses.append("p.keep_longer = 1")

    if only_resurfaceable:
        clauses.append("p.allow_resurface = 1")
        clauses.append("e.allow_resurface = 1")

    if scope is not None and scope.strip():
        cleaned_scope = scope.strip()
        if cleaned_scope in _VALID_SCOPES_AS_DOC_TYPES:
            clauses.append("d.doc_type = ?")
            params.append(cleaned_scope)
        else:
            clauses.append("(d.slug = ? OR d.id = ?)")
            params.extend([cleaned_scope, cleaned_scope])

    if date_from is not None and date_from.strip():
        clauses.append("COALESCE(d.diary_date, substr(e.occurred_start, 1, 10)) >= ?")
        params.append(date_from.strip())

    if date_to is not None and date_to.strip():
        clauses.append("COALESCE(d.diary_date, substr(e.occurred_start, 1, 10)) <= ?")
        params.append(date_to.strip())

    if exclude_doc_types:
        cleaned_types = [str(t).strip() for t in exclude_doc_types if str(t).strip()]
        if cleaned_types:
            placeholders = ",".join("?" for _ in cleaned_types)
            clauses.append(f"d.doc_type NOT IN ({placeholders})")
            params.extend(cleaned_types)

    if exclude_entry_ids:
        cleaned_eids = [str(eid).strip() for eid in exclude_entry_ids if str(eid).strip()]
        if cleaned_eids:
            placeholders = ",".join("?" for _ in cleaned_eids)
            clauses.append(f"e.id NOT IN ({placeholders})")
            params.extend(cleaned_eids)

    return clauses, params


def _fetch_context_window(
    conn: sqlite3.Connection,
    *,
    doc_id: str,
    target_part_id: str,
    context_window: int,
    include_dark: bool,
    doc_parts_cache: dict[str, list[sqlite3.Row]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if context_window <= 0:
        return [], []

    if doc_id not in doc_parts_cache:
        sens_clause = (
            ""
            if include_dark
            else "AND p.sensitivity = 'light' AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
        )
        doc_parts_cache[doc_id] = conn.execute(
            f"""
            SELECT
                p.id AS part_id,
                p.entry_id,
                e.seq,
                p.part_index,
                p.content,
                p.sensitivity,
                e.occurred_start,
                e.recorded_tz,
                e.created_at
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.doc_id = ?
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND p.deleted_at IS NULL
              {sens_clause}
            ORDER BY e.seq ASC, p.part_index ASC, p.id ASC
            """,
            (doc_id,),
        ).fetchall()

    ordered = doc_parts_cache[doc_id]
    idx: int | None = None
    for pos, row in enumerate(ordered):
        if row["part_id"] == target_part_id:
            idx = pos
            break
    if idx is None:
        return [], []

    def _serialize_ctx(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "part_id": row["part_id"],
            "entry_id": row["entry_id"],
            "seq": int(row["seq"]),
            "part_index": int(row["part_index"]),
            "content": row["content"],
            "sensitivity": row["sensitivity"],
            "occurred_start": row["occurred_start"],
            "recorded_tz": row["recorded_tz"],
            "occurred_display": f"{row['occurred_start']} ({row['recorded_tz']})",
            "created_at": row["created_at"],
        }

    start_pos = max(0, idx - context_window)
    end_pos = min(len(ordered), idx + context_window + 1)
    before = [_serialize_ctx(r) for r in ordered[start_pos:idx]]
    after = [_serialize_ctx(r) for r in ordered[idx + 1 : end_pos]]
    return before, after


def _collect_all_lexical_ids(
    conn: sqlite3.Connection,
    *,
    fts_query: str | None,
    like_pattern: str | None,
    where_common: str,
    base_params: list[Any],
) -> set[str]:
    """Collect the complete set of distinct lexical-matching part IDs (without candidate_limit)."""
    matched: set[str] = set()
    if fts_query:
        for r in conn.execute(
            f"""
            SELECT p.id AS part_id
            FROM parts_fts
            JOIN parts p ON p.id = parts_fts.part_id
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE parts_fts MATCH ?
              AND {where_common}
            """,
            [fts_query, *base_params],
        ).fetchall():
            matched.add(str(r["part_id"]))
    if like_pattern is not None:
        for r in conn.execute(
            f"""
            SELECT p.id AS part_id
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.content LIKE ? ESCAPE '\\'
              AND {where_common}
            """,
            [like_pattern, *base_params],
        ).fetchall():
            matched.add(str(r["part_id"]))
    return matched


def _finalize_recall_hits(
    conn: sqlite3.Connection,
    *,
    all_candidate_ids: list[str],
    where_common: str,
    base_params: list[Any],
    lexical_ranks: dict[str, int],
    vector_ranks: dict[str, int],
    vector_sims: dict[str, float],
    matched_via_map: dict[str, list[str]],
    min_score: float | None,
    limit: int,
    context_window: int,
    include_dark: bool,
) -> tuple[list[dict[str, Any]], int]:
    if not all_candidate_ids:
        return [], 0

    placeholders = ",".join("?" for _ in all_candidate_ids)
    meta_rows = conn.execute(
        f"""
        SELECT
            p.id AS part_id, p.entry_id, p.doc_id, p.seg_id, p.part_index,
            p.source, p.content, p.sensitivity, p.is_verbatim, p.is_playful, p.keep_longer,
            p.allow_resurface, p.cues_json,
            e.seq, e.author, e.occurred_start, e.occurred_end, e.recorded_tz, e.created_at,
            d.slug AS doc_slug, d.doc_type, d.title AS doc_title, d.diary_date
        FROM parts p
        JOIN entries e ON e.id = p.entry_id
        JOIN documents d ON d.id = p.doc_id
        WHERE p.id IN ({placeholders})
          AND {where_common}
        """,
        [*all_candidate_ids, *base_params],
    ).fetchall()
    row_by_id = {r["part_id"]: r for r in meta_rows}

    fused: list[tuple[float, str, sqlite3.Row]] = []
    for pid in all_candidate_ids:
        row = row_by_id.get(pid)
        if row is None:
            continue
        lex_r = lexical_ranks.get(pid)
        vec_r = vector_ranks.get(pid)
        score = (1.0 / (RRF_K + lex_r) if lex_r is not None else 0.0) + (
            1.0 / (RRF_K + vec_r) if vec_r is not None else 0.0
        )
        if min_score is not None and score < min_score:
            continue
        fused.append((score, pid, row))

    # Stable multi-key sort: score DESC, occurred_start DESC, part_id ASC
    fused.sort(key=lambda item: item[1])
    fused.sort(key=lambda item: item[2]["occurred_start"] or "", reverse=True)
    fused.sort(key=lambda item: item[0], reverse=True)

    selected = fused[:limit]
    doc_parts_cache: dict[str, list[sqlite3.Row]] = {}
    results: list[dict[str, Any]] = []
    for score, pid, row in selected:
        before, after = _fetch_context_window(
            conn,
            doc_id=row["doc_id"],
            target_part_id=pid,
            context_window=context_window,
            include_dark=include_dark,
            doc_parts_cache=doc_parts_cache,
        )
        results.append(
            _format_hit(
                row,
                score=score,
                bm25_rank=lexical_ranks.get(pid),
                vector_rank=vector_ranks.get(pid),
                vector_similarity=vector_sims.get(pid),
                matched_via=matched_via_map.get(pid, []),
                context_before=before,
                context_after=after,
            )
        )
    return results, len(fused)


def recall_parts(
    db: Database,
    tokenizer: ChineseTokenizer,
    *,
    query: str | None = None,
    mode: str = "hybrid",
    include_dark: bool = False,
    scope: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    include_superseded: bool = False,
    include_archived: bool = True,
    only_key: bool = False,
    only_resurfaceable: bool = False,
    context_window: int = 1,
    limit: int = 8,
    exclude_doc_types: Iterable[str] | None = None,
    exclude_entry_ids: Iterable[str] | None = None,
    min_score: float | None = None,
    min_vector_similarity: float | None = None,
    vector_calibrated: bool = True,
    embed_provider: EmbeddingProvider | None = None,
    flashback_seed: int | None = None,
    exclude_recent_days: int = 7,
    now: str | datetime | None = None,
    user_tz: str = DEFAULT_TZ,
    day_cutoff: str = DEFAULT_DAY_CUTOFF,
) -> dict[str, Any]:
    """Execute hybrid / exact / flashback retrieval over Rosemary parts with strict isolation."""
    if mode not in _VALID_RECALL_MODES:
        raise ValidationError(
            f"Unsupported recall mode {mode!r}; expected one of {sorted(_VALID_RECALL_MODES)}",
            code="invalid_recall_mode",
        )
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValidationError("limit must be an integer >= 1", code="invalid_limit")
    if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window < 0:
        raise ValidationError("context_window must be an integer >= 0", code="invalid_context_window")
    if not isinstance(exclude_recent_days, int) or isinstance(exclude_recent_days, bool) or exclude_recent_days < 0:
        raise ValidationError("exclude_recent_days must be an integer >= 0", code="invalid_exclude_recent_days")

    if min_vector_similarity is not None:
        if (
            isinstance(min_vector_similarity, bool)
            or not isinstance(min_vector_similarity, (int, float))
            or not math.isfinite(float(min_vector_similarity))
            or float(min_vector_similarity) < -1.0
            or float(min_vector_similarity) > 1.0
        ):
            raise ValidationError(
                "min_vector_similarity must be a finite float between -1.0 and 1.0",
                code="invalid_min_vector_similarity",
            )
    effective_min_vec_sim = (
        DEFAULT_MIN_VECTOR_SIMILARITY
        if min_vector_similarity is None
        else float(min_vector_similarity)
    )

    if mode == "flashback":
        fb_excl_types: list[str] = list(exclude_doc_types) if exclude_doc_types is not None else []
        if "boot" not in fb_excl_types:
            fb_excl_types.append("boot")
        # Default flashback pool excludes topic (diary-only) unless scope is explicitly specified.
        if scope is None or not scope.strip():
            if "topic" not in fb_excl_types:
                fb_excl_types.append("topic")
        fb_excl_eids = list(exclude_entry_ids) if exclude_entry_ids is not None else None

        fb_clauses, fb_params = _build_common_filters(
            include_dark=include_dark,
            scope=scope,
            date_from=date_from,
            date_to=date_to,
            include_superseded=include_superseded,
            include_archived=include_archived,
            only_key=only_key,
            # Flashback strictly samples allow_resurface = 1 memories.
            only_resurfaceable=True,
            exclude_doc_types=fb_excl_types,
            exclude_entry_ids=fb_excl_eids,
        )
        fb_where = " AND ".join(fb_clauses)

        with db.read_conn() as conn:
            all_rows = conn.execute(
                f"""
                SELECT
                    p.id AS part_id, p.entry_id, p.doc_id, p.seg_id, p.part_index,
                    p.source, p.content, p.sensitivity, p.is_verbatim, p.is_playful, p.keep_longer,
                    p.allow_resurface, p.cues_json,
                    e.seq, e.author, e.occurred_start, e.occurred_end, e.recorded_tz, e.created_at,
                    d.slug AS doc_slug, d.doc_type, d.title AS doc_title, d.diary_date
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                WHERE {fb_where}
                ORDER BY e.occurred_start ASC, e.seq ASC, p.part_index ASC, p.id ASC
                """,
                fb_params,
            ).fetchall()

            if not all_rows:
                return {
                    "mode": "flashback",
                    "query": query,
                    "results": [],
                    "total": 0,
                    "total_matched": 0,
                    "has_more": False,
                    "used_vector": False,
                    "embed_model": None,
                    "degraded_to_bm25": False,
                    "like_fallback_used": False,
                }

            pool: list[sqlite3.Row] = list(all_rows)
            if exclude_recent_days > 0:
                ref_ts = now if now not in (None, "") else now_iso(user_tz)
                today_str = compute_diary_date(ref_ts, user_tz, day_cutoff)
                cutoff_str = (date.fromisoformat(today_str) - timedelta(days=exclude_recent_days)).isoformat()
                pool = [
                    r
                    for r in all_rows
                    if (r["diary_date"] or str(r["occurred_start"])[:10]) <= cutoff_str
                ]
                # Never silently fall back into recent days when no older records exist.
                if not pool:
                    return {
                        "mode": "flashback",
                        "query": query,
                        "results": [],
                        "total": 0,
                        "total_matched": 0,
                        "has_more": False,
                        "used_vector": False,
                        "embed_model": None,
                        "degraded_to_bm25": False,
                        "like_fallback_used": False,
                    }

            total_pool = len(pool)

            rng = random.Random(flashback_seed) if flashback_seed is not None else random.Random()
            remaining: list[tuple[sqlite3.Row, float]] = [
                (r, 3.0 if bool(r["keep_longer"]) else 1.0) for r in pool
            ]
            sampled: list[tuple[sqlite3.Row, float]] = []
            draw_count = min(limit, len(remaining))
            for _ in range(draw_count):
                total_w = sum(w for _, w in remaining)
                pick = rng.uniform(0.0, total_w)
                cumulative = 0.0
                chosen_idx = len(remaining) - 1
                for idx, (_, w) in enumerate(remaining):
                    cumulative += w
                    if pick <= cumulative:
                        chosen_idx = idx
                        break
                sampled.append(remaining.pop(chosen_idx))

            doc_parts_cache: dict[str, list[sqlite3.Row]] = {}
            fb_results: list[dict[str, Any]] = []
            for row, weight in sampled:
                before, after = _fetch_context_window(
                    conn,
                    doc_id=row["doc_id"],
                    target_part_id=row["part_id"],
                    context_window=context_window,
                    include_dark=include_dark,
                    doc_parts_cache=doc_parts_cache,
                )
                fb_results.append(
                    _format_hit(
                        row,
                        score=weight,
                        bm25_rank=None,
                        vector_rank=None,
                        vector_similarity=None,
                        matched_via=["flashback"],
                        context_before=before,
                        context_after=after,
                    )
                )

        return {
            "mode": "flashback",
            "query": query,
            "results": fb_results,
            "total": len(fb_results),
            "total_matched": total_pool,
            "has_more": total_pool > len(fb_results),
            "used_vector": False,
            "embed_model": None,
            "degraded_to_bm25": False,
            "like_fallback_used": False,
        }

    trimmed_query = query.strip() if isinstance(query, str) else ""
    if not trimmed_query and not only_key:
        raise ValidationError(
            "query must be a non-empty string unless only_key=True",
            code="missing_query",
        )

    excl_types = list(exclude_doc_types) if exclude_doc_types is not None else None
    excl_eids = list(exclude_entry_ids) if exclude_entry_ids is not None else None
    clauses, base_params = _build_common_filters(
        include_dark=include_dark,
        scope=scope,
        date_from=date_from,
        date_to=date_to,
        include_superseded=include_superseded,
        include_archived=include_archived,
        only_key=only_key,
        only_resurfaceable=only_resurfaceable,
        exclude_doc_types=excl_types,
        exclude_entry_ids=excl_eids,
    )
    where_common = " AND ".join(clauses)
    candidate_limit = max(limit * 4, 32)

    want_vector = (
        mode == "hybrid"
        and bool(trimmed_query)
        and embed_provider is not None
        and bool(getattr(embed_provider, "model_name", "").strip())
    )
    active_embed_model: str | None = embed_provider.model_name.strip() if want_vector and embed_provider is not None else None

    lexical_ids: list[str] = []
    matched_via_map: dict[str, list[str]] = {}
    like_fallback_used = False
    emb_snapshot: list[tuple[str, int, bytes]] = []
    cue_emb_snapshot: list[tuple[str, int, bytes]] = []
    used_vector = False
    degraded_to_bm25 = False
    degraded_reason: str | None = None

    with db.read_conn() as conn:
        # Cached light custom dictionary sync without ever touching dark boot docs.
        load_light_boot_custom_terms(conn, tokenizer)

        # Special case: empty query with only_key=True returns key_longer items directly.
        if not trimmed_query and only_key:
            total_key_matched = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) AS cnt
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = p.doc_id
                    WHERE {where_common}
                    """,
                    base_params,
                ).fetchone()["cnt"]
            )
            key_rows = conn.execute(
                f"""
                SELECT
                    p.id AS part_id, p.entry_id, p.doc_id, p.seg_id, p.part_index,
                    p.source, p.content, p.sensitivity, p.is_verbatim, p.is_playful, p.keep_longer,
                    p.allow_resurface, p.cues_json,
                    e.seq, e.author, e.occurred_start, e.occurred_end, e.recorded_tz, e.created_at,
                    d.slug AS doc_slug, d.doc_type, d.title AS doc_title, d.diary_date
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                WHERE {where_common}
                ORDER BY e.occurred_start DESC, e.seq DESC, p.part_index ASC
                LIMIT ?
                """,
                [*base_params, limit],
            ).fetchall()

            doc_parts_cache = {}
            results: list[dict[str, Any]] = []
            for idx, row in enumerate(key_rows, start=1):
                before, after = _fetch_context_window(
                    conn,
                    doc_id=row["doc_id"],
                    target_part_id=row["part_id"],
                    context_window=context_window,
                    include_dark=include_dark,
                    doc_parts_cache=doc_parts_cache,
                )
                results.append(
                    _format_hit(
                        row,
                        score=1.0 / (RRF_K + idx),
                        bm25_rank=None,
                        vector_rank=None,
                        vector_similarity=None,
                        matched_via=["only_key"],
                        context_before=before,
                        context_after=after,
                    )
                )
            return {
                "mode": mode,
                "query": query,
                "results": results,
                "total": len(results),
                "total_matched": total_key_matched,
                "has_more": total_key_matched > len(results),
                "used_vector": False,
                "embed_model": None,
                "degraded_to_bm25": False,
                "like_fallback_used": False,
            }

        # 1. BM25 / FTS5 lexical channel
        fts_query = tokenizer.escape_fts_query(trimmed_query)
        fts_part_ids: list[str] = []

        if fts_query:
            fts_rows = conn.execute(
                f"""
                SELECT p.id AS part_id
                FROM parts_fts
                JOIN parts p ON p.id = parts_fts.part_id
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                WHERE parts_fts MATCH ?
                  AND {where_common}
                ORDER BY bm25(parts_fts) ASC, e.occurred_start DESC, p.part_index ASC
                LIMIT ?
                """,
                [fts_query, *base_params, candidate_limit],
            ).fetchall()
            for r in fts_rows:
                pid = r["part_id"]
                if pid not in matched_via_map:
                    fts_part_ids.append(pid)
                    matched_via_map[pid] = ["fts"]

        # 2. Short 1-2 CJK char LIKE fallback (and exact mode substring match)
        lexical_ids = list(fts_part_ids)
        is_short_cjk = bool(_SHORT_CJK_RE.match(trimmed_query))
        need_like = mode == "exact" or (is_short_cjk and len(fts_part_ids) < 3)
        effective_like_pattern: str | None = None
        like_rows_count = 0

        if need_like:
            effective_like_pattern = f"%{_escape_like_pattern(trimmed_query)}%"
            like_rows = conn.execute(
                f"""
                SELECT p.id AS part_id
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                WHERE p.content LIKE ? ESCAPE '\\'
                  AND {where_common}
                ORDER BY e.occurred_start DESC, e.seq DESC, p.part_index ASC
                LIMIT ?
                """,
                [effective_like_pattern, *base_params, candidate_limit],
            ).fetchall()
            like_rows_count = len(like_rows)

            if is_short_cjk and len(fts_part_ids) < 3:
                like_fallback_used = True

            if mode == "exact":
                exact_ordered: list[str] = []
                seen_exact: set[str] = set()
                for r in like_rows:
                    pid = r["part_id"]
                    if pid not in seen_exact:
                        seen_exact.add(pid)
                        exact_ordered.append(pid)
                        matched_via_map.setdefault(pid, [])
                        if "like" not in matched_via_map[pid]:
                            matched_via_map[pid].append("like")
                for pid in fts_part_ids:
                    if pid not in seen_exact:
                        seen_exact.add(pid)
                        exact_ordered.append(pid)
                lexical_ids = exact_ordered
            else:
                seen_lex = set(lexical_ids)
                for r in like_rows:
                    pid = r["part_id"]
                    if pid not in seen_lex:
                        seen_lex.add(pid)
                        lexical_ids.append(pid)
                        matched_via_map[pid] = ["like"]

        # Snapshot candidate part + cue embeddings for the active model while in read_conn,
        # but NEVER call embed_provider.embed_texts() inside a SQLite read transaction.
        if want_vector and active_embed_model is not None:
            emb_rows = conn.execute(
                f"""
                SELECT pe.part_id, pe.dim, pe.vector
                FROM part_embeddings pe
                JOIN parts p ON p.id = pe.part_id
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                WHERE pe.model_name = ?
                  AND {where_common}
                """,
                [active_embed_model, *base_params],
            ).fetchall()
            cue_emb_rows = conn.execute(
                f"""
                SELECT pce.part_id, pce.dim, pce.vector
                FROM part_cue_embeddings pce
                JOIN parts p ON p.id = pce.part_id
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = p.doc_id
                WHERE pce.model_name = ?
                  AND {where_common}
                """,
                [active_embed_model, *base_params],
            ).fetchall()
            if not emb_rows and not cue_emb_rows:
                degraded_to_bm25 = True
                degraded_reason = f"no_embeddings_for_model:{active_embed_model}"
            else:
                emb_snapshot = [(str(r["part_id"]), int(r["dim"]), bytes(r["vector"])) for r in emb_rows]
                cue_emb_snapshot = [(str(r["part_id"]), int(r["dim"]), bytes(r["vector"])) for r in cue_emb_rows]

        lexical_ranks: dict[str, int] = {pid: rank for rank, pid in enumerate(lexical_ids, start=1)}
        lexical_capped = len(fts_part_ids) >= candidate_limit or (need_like and like_rows_count >= candidate_limit)

        # Fast path: when no external embedding call is needed (or uncalibrated model with 0 lexical hits),
        # finalize in this single read_conn.
        need_vector_call = bool(emb_snapshot or cue_emb_snapshot) and (vector_calibrated or bool(lexical_ids))
        if not need_vector_call:
            results, total_fused = _finalize_recall_hits(
                conn,
                all_candidate_ids=list(dict.fromkeys(lexical_ids)),
                where_common=where_common,
                base_params=base_params,
                lexical_ranks=lexical_ranks,
                vector_ranks={},
                vector_sims={},
                matched_via_map=matched_via_map,
                min_score=min_score,
                limit=limit,
                context_window=context_window,
                include_dark=include_dark,
            )
            if min_score is None and lexical_capped:
                all_lex_ids = _collect_all_lexical_ids(
                    conn,
                    fts_query=fts_query,
                    like_pattern=effective_like_pattern,
                    where_common=where_common,
                    base_params=base_params,
                )
                total_matched = max(total_fused, len(all_lex_ids))
            else:
                total_matched = total_fused
            response: dict[str, Any] = {
                "mode": mode,
                "query": query,
                "results": results,
                "total": len(results),
                "total_matched": total_matched,
                "has_more": total_matched > len(results),
                "used_vector": used_vector,
                "embed_model": active_embed_model,
                "degraded_to_bm25": degraded_to_bm25,
                "like_fallback_used": like_fallback_used,
                "vector_calibrated": vector_calibrated,
                "vector_rerank_only": (not vector_calibrated and bool(emb_snapshot or cue_emb_snapshot)),
            }
            if degraded_reason:
                response["degraded_reason"] = degraded_reason
            return response

    # 3. Vector channel strictly OUTSIDE db.read_conn() (network call + cosine scoring)
    vector_ranks: dict[str, int] = {}
    vector_sims: dict[str, float] = {}
    all_vec_ids: set[str] = set()
    assert embed_provider is not None
    try:
        query_vecs = embed_provider.embed_texts([trimmed_query])
        if not query_vecs or not query_vecs[0]:
            raise ValueError("embed_provider returned empty query vector")
        q_vec = query_vecs[0]
    except Exception as exc:
        degraded_to_bm25 = True
        degraded_reason = f"embed_provider_error:{type(exc).__name__}"
    else:
        used_vector = True
        q_dim = len(q_vec)
        lexical_id_set = set(lexical_ids)

        # Max-pool cosine similarity per part_id across content vector + all cue vectors (never duplicate a part).
        best_sim_by_part: dict[str, float] = {}
        best_via_cue: dict[str, bool] = {}

        for pid, dim, blob in emb_snapshot:
            if dim != q_dim:
                continue
            if not vector_calibrated and pid not in lexical_id_set:
                continue
            p_vec = unpack_vector(blob, expected_dim=q_dim)
            sim = cosine_similarity(q_vec, p_vec)
            prev = best_sim_by_part.get(pid)
            if prev is None or sim > prev:
                best_sim_by_part[pid] = sim
                best_via_cue[pid] = False

        for pid, dim, blob in cue_emb_snapshot:
            if dim != q_dim:
                continue
            if not vector_calibrated and pid not in lexical_id_set:
                continue
            c_vec = unpack_vector(blob, expected_dim=q_dim)
            sim = cosine_similarity(q_vec, c_vec)
            prev = best_sim_by_part.get(pid)
            if prev is None or sim > prev:
                best_sim_by_part[pid] = sim
                best_via_cue[pid] = True

        scored_vecs: list[tuple[float, str]] = []
        if vector_calibrated:
            for pid, sim in best_sim_by_part.items():
                if sim >= effective_min_vec_sim and (effective_min_vec_sim != 0.0 or sim > 0.0):
                    scored_vecs.append((sim, pid))
        else:
            # Uncalibrated safeguard: vectors ONLY rerank already-lexically-matched candidates,
            # NEVER admitting zero-lexical candidates on their own.
            for pid, sim in best_sim_by_part.items():
                if pid in lexical_id_set and sim > 0.0:
                    scored_vecs.append((sim, pid))

        if scored_vecs:
            scored_vecs.sort(key=lambda item: (-item[0], item[1]))
            all_vec_ids = {pid for _, pid in scored_vecs}
            for rank, (sim, pid) in enumerate(scored_vecs[:candidate_limit], start=1):
                vector_ranks[pid] = rank
                vector_sims[pid] = sim
                matched_via_map.setdefault(pid, [])
                if "vector" not in matched_via_map[pid]:
                    matched_via_map[pid].append("vector")
                if best_via_cue.get(pid) and "cue_vector" not in matched_via_map[pid]:
                    matched_via_map[pid].append("cue_vector")

    # 4. RRF fusion (k=60) — strictly allows 0 recall when neither lexical nor calibrated vector meets floor.
    all_candidate_ids = (
        list(dict.fromkeys([*lexical_ids, *vector_ranks.keys()]))
        if vector_calibrated
        else list(dict.fromkeys(lexical_ids))
    )
    if not all_candidate_ids:
        response = {
            "mode": mode,
            "query": query,
            "results": [],
            "total": 0,
            "total_matched": 0,
            "has_more": False,
            "used_vector": used_vector,
            "embed_model": active_embed_model,
            "degraded_to_bm25": degraded_to_bm25,
            "like_fallback_used": like_fallback_used,
            "vector_calibrated": vector_calibrated,
            "vector_rerank_only": (not vector_calibrated and used_vector),
        }
        if degraded_reason:
            response["degraded_reason"] = degraded_reason
        return response

    with db.read_conn() as conn:
        results, total_fused = _finalize_recall_hits(
            conn,
            all_candidate_ids=all_candidate_ids,
            where_common=where_common,
            base_params=base_params,
            lexical_ranks=lexical_ranks,
            vector_ranks=vector_ranks,
            vector_sims=vector_sims,
            matched_via_map=matched_via_map,
            min_score=min_score,
            limit=limit,
            context_window=context_window,
            include_dark=include_dark,
        )
        if min_score is None:
            if lexical_capped:
                full_lex_ids = _collect_all_lexical_ids(
                    conn,
                    fts_query=fts_query,
                    like_pattern=effective_like_pattern,
                    where_common=where_common,
                    base_params=base_params,
                )
            else:
                full_lex_ids = set(lexical_ids)
            union_ids = (full_lex_ids | all_vec_ids) if vector_calibrated else full_lex_ids
            total_matched = max(total_fused, len(union_ids))
        else:
            total_matched = total_fused

    response = {
        "mode": mode,
        "query": query,
        "results": results,
        "total": len(results),
        "total_matched": total_matched,
        "has_more": total_matched > len(results),
        "used_vector": used_vector,
        "embed_model": active_embed_model,
        "degraded_to_bm25": degraded_to_bm25,
        "like_fallback_used": like_fallback_used,
        "vector_calibrated": vector_calibrated,
        "vector_rerank_only": (not vector_calibrated and used_vector),
    }
    if degraded_reason:
        response["degraded_reason"] = degraded_reason
    return response


def _format_hit(
    row: sqlite3.Row,
    *,
    score: float,
    bm25_rank: int | None,
    vector_rank: int | None,
    vector_similarity: float | None,
    matched_via: list[str],
    context_before: list[dict[str, Any]],
    context_after: list[dict[str, Any]],
) -> dict[str, Any]:
    row_keys = set(row.keys())
    cues: list[str] = []
    if "cues_json" in row_keys and row["cues_json"]:
        try:
            parsed = json.loads(row["cues_json"])
            if isinstance(parsed, list):
                cues = [str(c) for c in parsed if isinstance(c, str) and c.strip()]
        except (TypeError, ValueError):
            cues = []
    allow_resurface = bool(row["allow_resurface"]) if "allow_resurface" in row_keys else True
    return {
        "part_id": row["part_id"],
        "entry_id": row["entry_id"],
        "doc_id": row["doc_id"],
        "doc_slug": row["doc_slug"],
        "doc_type": row["doc_type"],
        "doc_title": row["doc_title"],
        "diary_date": row["diary_date"],
        "seq": int(row["seq"]),
        "part_index": int(row["part_index"]),
        "seg_id": row["seg_id"],
        "source": row["source"],
        "author": row["author"] if "author" in row_keys else None,
        "content": row["content"],
        "sensitivity": row["sensitivity"],
        "is_verbatim": bool(row["is_verbatim"]),
        "is_playful": bool(row["is_playful"]),
        "keep_longer": bool(row["keep_longer"]),
        "allow_resurface": allow_resurface,
        "cues": cues,
        # Primary timestamp display: occurred_start + recorded_tz
        "occurred_start": row["occurred_start"],
        "occurred_end": row["occurred_end"],
        "recorded_tz": row["recorded_tz"],
        "occurred_display": f"{row['occurred_start']} ({row['recorded_tz']})",
        # Secondary archival timestamp
        "created_at": row["created_at"],
        # Retrieval scoring & context
        "score": round(score, 6),
        "bm25_rank": bm25_rank,
        "vector_rank": vector_rank,
        "vector_similarity": round(vector_similarity, 6) if vector_similarity is not None else None,
        "matched_via": matched_via,
        "context_before": context_before,
        "context_after": context_after,
    }
