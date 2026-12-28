"""White-box natural-week ladder calculations and dual-track summary pipeline for Rosemary."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from rosemary.config import RosemaryConfig
from rosemary.db import Database
from rosemary.errors import ValidationError
from rosemary.providers import LLMProvider, RuleBasedLLMProvider
from rosemary.time_utils import DEFAULT_DAY_CUTOFF, compute_diary_date, iso_week_key, monday_of, now_iso

FINE_TEXT_MAX_CHARS = 320
COARSE_DAY_MAX_CHARS = 140
COARSE_WEEK_MAX_CHARS = 350
MAX_SUMMARY_KEY_POINTS = 5
SUMMARY_KEY_POINT_MAX_CHARS = 40
KEEP_LONGER_KEY_POINT_MAX_CHARS = 80
MAP_REDUCE_CHAR_THRESHOLD = 10_000
MAP_REDUCE_CHUNK_CHARS = 4_000

_VALID_TRACKS = frozenset({"light", "full"})
_ISO_WEEK_RE = re.compile(r"^(\d{4})-W(0[1-9]|[1-4]\d|5[0-3])$")
_SENTENCE_END_RE = re.compile(r"(?<=[。！？!?；;\n])")
_CLOSING_MOOD_LINE_RE = re.compile(r"^(?:收尾心境|未完话头|收尾状态|心境收尾)\s*[：:]")
_CLOSING_MOOD_TAIL_RE = re.compile(
    r"(?:(?:\n|[ \t]+)|(?<=[。！？!?]))((?:收尾心境|未完话头|收尾状态|心境收尾)\s*[：:]\s*[^\n]+)$"
)


@dataclass(frozen=True)
class WeekWindow:
    """One full ISO natural week (Monday..Sunday) in the wake ladder."""

    week_key: str
    start_date: date
    end_date: date
    days: tuple[date, ...]


@dataclass(frozen=True)
class WakeWindows:
    """Exact natural-week wake time ladder with zero overlap and zero gaps."""

    today: date
    w_cut: date
    fine_days: tuple[date, ...]
    coarse_days: tuple[date, ...]
    weeks: tuple[WeekWindow, ...]

    def all_covered_dates(self) -> list[date]:
        """Return every date covered across weeks + coarse_days + fine_days + today."""
        dates: list[date] = []
        for week in self.weeks:
            dates.extend(week.days)
        dates.extend(self.coarse_days)
        dates.extend(self.fine_days)
        dates.append(self.today)
        return dates


def _coerce_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise TypeError(f"Expected date or YYYY-MM-DD str, got {type(value).__name__}")


def iso_week_dates(week_key: str) -> tuple[date, ...]:
    """Return the 7 dates (Mon..Sun) of an ISO week key 'YYYY-Www'."""
    match = _ISO_WEEK_RE.match(week_key.strip())
    if not match:
        raise ValidationError(
            f"Invalid ISO week_key {week_key!r}; expected 'YYYY-Www'",
            code="invalid_week_key",
        )
    iso_year = int(match.group(1))
    iso_week = int(match.group(2))
    try:
        monday = date.fromisocalendar(iso_year, iso_week, 1)
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO week_key {week_key!r}: {exc}", code="invalid_week_key") from exc
    return tuple(monday + timedelta(days=offset) for offset in range(7))


def compute_wake_windows(current_business_date: date | str) -> WakeWindows:
    """Compute the exact DESIGN.md natural-week wake ladder for business date D.

    Formula:
        W_cut      = monday_of(D - 7 days)
        today      = D
        fine_days  = [D-3, D-2, D-1]              (always 3 days, ascending)
        coarse_days= [W_cut .. D-4]               (strictly 4..10 days, ascending)
        weeks      = 3 full ISO weeks before W_cut (always 21 days, ascending)
    """
    d = _coerce_date(current_business_date)
    w_cut = monday_of(d - timedelta(days=7))

    fine_days = tuple(d - timedelta(days=offset) for offset in (3, 2, 1))

    coarse_end = d - timedelta(days=4)
    coarse_span = (coarse_end - w_cut).days + 1
    coarse_days = tuple(w_cut + timedelta(days=offset) for offset in range(coarse_span))

    weeks_list: list[WeekWindow] = []
    for weeks_back in (3, 2, 1):
        start = w_cut - timedelta(days=7 * weeks_back)
        days = tuple(start + timedelta(days=offset) for offset in range(7))
        weeks_list.append(
            WeekWindow(
                week_key=iso_week_key(start),
                start_date=days[0],
                end_date=days[-1],
                days=days,
            )
        )

    return WakeWindows(
        today=d,
        w_cut=w_cut,
        fine_days=fine_days,
        coarse_days=coarse_days,
        weeks=tuple(weeks_list),
    )


def _truncate_at_boundary(text: str, max_chars: int) -> str:
    """Truncate text cleanly at sentence/clause boundaries before falling back to ellipsis."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]

    window = text[:max_chars]
    min_sent_pos = int(max_chars * 0.55)
    last_sent = -1
    for ch in ("。", "！", "？", "!", "?"):
        pos = window.rfind(ch)
        if pos > last_sent:
            last_sent = pos
    if last_sent >= min_sent_pos:
        return window[: last_sent + 1].rstrip()

    min_clause_pos = int(max_chars * 0.65)
    last_clause = -1
    for ch in ("；", "，", ";", ","):
        pos = window.rfind(ch)
        if pos > last_clause:
            last_clause = pos
    if last_clause >= min_clause_pos:
        prefix = window[:last_clause].rstrip()
        if prefix and len(prefix) + 1 <= max_chars:
            return prefix + "。"
        if prefix:
            return prefix

    return text[: max_chars - 1].rstrip() + "…"


def _cap_text(text: str | None, max_chars: int) -> str | None:
    if text is None:
        return None
    raw_lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in str(text).splitlines()]
    non_empty = [line for line in raw_lines if line]
    if not non_empty:
        return None

    parts_joined: list[str] = []
    for idx, line in enumerate(non_empty):
        if idx > 0 and _CLOSING_MOOD_LINE_RE.match(line):
            parts_joined.append("\n" + line)
        elif idx > 0:
            parts_joined.append(" " + line)
        else:
            parts_joined.append(line)
    cleaned = "".join(parts_joined).strip()
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]

    # Prefer keeping a trailing closing-mood cue intact when truncating the main body is feasible.
    mood_match = _CLOSING_MOOD_TAIL_RE.search(cleaned)
    if mood_match is not None:
        tail = mood_match.group(1).strip()
        body = cleaned[: mood_match.start()].rstrip()
        raw_sep = cleaned[mood_match.start() : mood_match.start(1)]
        sep = "\n" if "\n" in raw_sep else (" " if raw_sep else "")
        budget = max_chars - len(sep) - len(tail)
        if body and len(tail) <= int(max_chars * 0.4) and budget >= max(20, int(max_chars * 0.45)):
            trimmed_body = _truncate_at_boundary(body, budget)
            combined = f"{trimmed_body}{sep}{tail}"
            if len(combined) <= max_chars:
                return combined

    return _truncate_at_boundary(cleaned, max_chars)


def _normalize_key_point(text: str, max_chars: int = SUMMARY_KEY_POINT_MAX_CHARS) -> str:
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        return ""
    pieces = [p.strip() for p in _SENTENCE_END_RE.split(cleaned) if p.strip()]
    first = pieces[0] if pieces else cleaned
    return _cap_text(first, max_chars) or ""


def _preserve_keep_longer_points(
    generated_points: Sequence[Any],
    keep_longer_items: Sequence[str],
) -> list[str]:
    """Preserve 100% of keep_longer anchors and cap ordinary AI points to MAX_SUMMARY_KEY_POINTS."""
    anchors: list[str] = []
    seen_anchors: set[str] = set()
    for raw_anchor in keep_longer_items:
        if not isinstance(raw_anchor, str) or not raw_anchor.strip():
            continue
        anchor = _normalize_key_point(raw_anchor, max_chars=KEEP_LONGER_KEY_POINT_MAX_CHARS)
        if not anchor:
            continue
        key = anchor.casefold()
        if key not in seen_anchors:
            seen_anchors.add(key)
            anchors.append(anchor)

    remaining_ordinary = max(0, MAX_SUMMARY_KEY_POINTS - len(anchors))
    if remaining_ordinary == 0:
        return anchors

    ordinary: list[str] = []
    seen_ordinary: set[str] = set()
    for raw_point in generated_points:
        if not isinstance(raw_point, str) or not raw_point.strip():
            continue
        kp = _normalize_key_point(raw_point, max_chars=SUMMARY_KEY_POINT_MAX_CHARS)
        if not kp:
            continue
        key = kp.casefold()
        if key in seen_anchors or key in seen_ordinary:
            continue
        already_covered = any(
            (len(kp) >= 6 and kp in anchor) or (len(anchor) >= 6 and anchor in kp)
            for anchor in anchors
        )
        if already_covered:
            continue
        seen_ordinary.add(key)
        ordinary.append(kp)
        if len(ordinary) >= remaining_ordinary:
            break

    return [*anchors, *ordinary]


def _hash_payload(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _split_records_into_chunks(
    records: list[dict[str, Any]],
    *,
    max_chunk_chars: int = MAP_REDUCE_CHUNK_CHARS,
) -> list[tuple[str, list[str]]]:
    """Partition formatted day entries into <= max_chunk_chars chunks for Map-Reduce."""
    chunks: list[tuple[str, list[str]]] = []
    buf_lines: list[str] = []
    buf_keep: list[str] = []
    buf_len = 0

    for rec in records:
        line = rec["line"]
        is_key = bool(rec["keep_longer"])
        raw_content = rec["content"]

        # Handle pathological single part > max_chunk_chars safely
        if len(line) > max_chunk_chars:
            if buf_lines:
                chunks.append(("\n".join(buf_lines), buf_keep))
                buf_lines, buf_keep, buf_len = [], [], 0
            for start in range(0, len(line), max_chunk_chars):
                piece = line[start : start + max_chunk_chars]
                piece_keep = [raw_content] if (is_key and start == 0) else []
                chunks.append((piece, piece_keep))
            continue

        added_len = len(line) + (1 if buf_lines else 0)
        if buf_lines and buf_len + added_len > max_chunk_chars:
            chunks.append(("\n".join(buf_lines), buf_keep))
            buf_lines = [line]
            buf_keep = [raw_content] if is_key else []
            buf_len = len(line)
        else:
            buf_lines.append(line)
            if is_key:
                buf_keep.append(raw_content)
            buf_len += added_len

    if buf_lines:
        chunks.append(("\n".join(buf_lines), buf_keep))

    return chunks


def _upsert_summary(
    conn: sqlite3.Connection,
    *,
    granularity: str,
    period_key: str,
    track: str,
    fine_text: str | None,
    coarse_text: str | None,
    key_points: list[str],
    status: str,
    source_hash: str | None,
    entry_count: int,
    now_str: str,
) -> dict[str, Any]:
    key_points_json = json.dumps(key_points, ensure_ascii=False)
    conn.execute(
        """
        INSERT INTO summaries (
            granularity, period_key, track, fine_text, coarse_text,
            key_points_json, status, source_hash, entry_count, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(granularity, period_key, track) DO UPDATE SET
            fine_text       = excluded.fine_text,
            coarse_text     = excluded.coarse_text,
            key_points_json = excluded.key_points_json,
            status          = excluded.status,
            source_hash     = excluded.source_hash,
            entry_count     = excluded.entry_count,
            updated_at      = excluded.updated_at
        """,
        (
            granularity,
            period_key,
            track,
            fine_text,
            coarse_text,
            key_points_json,
            status,
            source_hash,
            entry_count,
            now_str,
        ),
    )
    return {
        "granularity": granularity,
        "period_key": period_key,
        "track": track,
        "fine_text": fine_text,
        "coarse_text": coarse_text,
        "key_points": key_points,
        "status": status,
        "source_hash": source_hash,
        "entry_count": entry_count,
        "updated_at": now_str,
    }


def _fetch_day_summary_source(
    conn: sqlite3.Connection,
    *,
    day_str: str,
    track: str,
) -> tuple[list[sqlite3.Row], int, list[dict[str, Any]], list[str], str | None]:
    """Read current active parts for `(day_str, track)` and compute deterministic source_hash."""
    sens_clause = "AND p.sensitivity = 'light'" if track == "light" else ""
    rows = conn.execute(
        f"""
        SELECT
            p.id AS part_id,
            p.entry_id,
            p.content,
            p.sensitivity,
            p.keep_longer,
            p.is_playful,
            e.seq,
            e.occurred_start,
            e.recorded_tz
        FROM parts p
        JOIN entries e ON e.id = p.entry_id
        JOIN documents d ON d.id = e.doc_id
        WHERE d.doc_type = 'diary'
          AND d.diary_date = ?
          AND d.deleted_at IS NULL
          AND e.deleted_at IS NULL
          AND p.deleted_at IS NULL
          {sens_clause}
        ORDER BY e.seq ASC, p.part_index ASC, p.id ASC
        """,
        (day_str,),
    ).fetchall()

    if not rows:
        return [], 0, [], [], None

    entry_count = len({r["entry_id"] for r in rows})
    records: list[dict[str, Any]] = []
    keep_longer_items: list[str] = []
    hash_inputs: list[dict[str, Any]] = []

    for r in rows:
        content = str(r["content"]).strip()
        is_key = bool(r["keep_longer"])
        is_playful = bool(r["is_playful"])
        tags: list[str] = []
        if is_key:
            tags.append("记久一点")
            keep_longer_items.append(content)
        if is_playful:
            tags.append("玩笑/play")
        tag_prefix = f"[{'/'.join(tags)}] " if tags else ""
        line = f"({r['occurred_start']}) {tag_prefix}{content}"
        records.append({"line": line, "content": content, "keep_longer": is_key})
        hash_inputs.append(
            {
                "part_id": r["part_id"],
                "content": content,
                "keep_longer": is_key,
                "sensitivity": r["sensitivity"],
            }
        )

    source_hash = _hash_payload({"granularity": "day", "date": day_str, "track": track, "parts": hash_inputs})
    return list(rows), entry_count, records, keep_longer_items, source_hash


def _fetch_week_summary_source(
    conn: sqlite3.Connection,
    *,
    week_key: str,
    day_keys: list[str],
    track: str,
) -> tuple[list[dict[str, Any]], list[str], int, str | None]:
    """Read strictly sealed day summaries for `(week_key, track)` and compute source_hash.

    ARCHITECTURAL INVARIANT: Never queries `entries` or `parts`.
    """
    placeholders = ",".join("?" for _ in day_keys)
    sealed_day_rows = conn.execute(
        f"""
        SELECT period_key, coarse_text, key_points_json, entry_count, source_hash
        FROM summaries
        WHERE granularity = 'day'
          AND track = ?
          AND status = 'sealed'
          AND period_key IN ({placeholders})
        ORDER BY period_key ASC
        """,
        [track, *day_keys],
    ).fetchall()

    daily_coarses: list[dict[str, Any]] = []
    all_keep_points: list[str] = []
    total_entry_count = 0
    hash_inputs: list[dict[str, Any]] = []

    for r in sealed_day_rows:
        e_cnt = int(r["entry_count"])
        c_text = (r["coarse_text"] or "").strip()
        try:
            kps = json.loads(r["key_points_json"]) if r["key_points_json"] else []
        except json.JSONDecodeError:
            kps = []
        kps_clean = [str(kp).strip() for kp in kps if isinstance(kp, str) and kp.strip()]

        total_entry_count += e_cnt
        if e_cnt > 0 and (c_text or kps_clean):
            daily_coarses.append(
                {
                    "date": r["period_key"],
                    "coarse_text": c_text,
                    "key_points": kps_clean,
                }
            )
            all_keep_points.extend(kps_clean)
            hash_inputs.append(
                {
                    "date": r["period_key"],
                    "coarse_text": c_text,
                    "key_points": kps_clean,
                    "source_hash": r["source_hash"],
                }
            )

    if total_entry_count == 0 or not daily_coarses:
        return [], [], 0, None

    source_hash = _hash_payload({"granularity": "week", "week_key": week_key, "track": track, "days": hash_inputs})
    return daily_coarses, all_keep_points, total_entry_count, source_hash


def _discard_stale_and_requeue(
    conn: sqlite3.Connection,
    *,
    granularity: str,
    period_key: str,
    track: str,
    current_entry_count: int,
    now_str: str,
) -> None:
    """Atomically wipe stale summary text to dirty and requeue refresh_summary inside BEGIN IMMEDIATE."""
    conn.execute(
        """
        INSERT INTO summaries (
            granularity, period_key, track, fine_text, coarse_text,
            key_points_json, status, source_hash, entry_count, updated_at
        )
        VALUES (?, ?, ?, NULL, NULL, NULL, 'dirty', NULL, ?, ?)
        ON CONFLICT(granularity, period_key, track) DO UPDATE SET
            fine_text       = NULL,
            coarse_text     = NULL,
            key_points_json = NULL,
            status          = 'dirty',
            source_hash     = NULL,
            entry_count     = excluded.entry_count,
            updated_at      = excluded.updated_at
        """,
        (granularity, period_key, track, current_entry_count, now_str),
    )
    dedup_key = f"refresh_summary:{granularity}:{period_key}:{track}"
    payload_json = json.dumps(
        {
            "granularity": granularity,
            "period_key": period_key,
            "track": track,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    job_id = f"job_{uuid.uuid4().hex[:16]}"
    conn.execute(
        """
        INSERT INTO jobs (
            id, job_type, dedup_key, payload_json, priority,
            status, attempts, max_attempts, next_run_at, last_error,
            created_at, updated_at
        )
        VALUES (?, 'refresh_summary', ?, ?, 1, 'pending', 0, 3, ?, NULL, ?, ?)
        ON CONFLICT(dedup_key) DO UPDATE SET
            payload_json = excluded.payload_json,
            priority     = MIN(jobs.priority, excluded.priority),
            status       = 'pending',
            attempts     = 0,
            last_error   = NULL,
            next_run_at  = excluded.next_run_at,
            updated_at   = excluded.updated_at
        """,
        (job_id, dedup_key, payload_json, now_str, now_str, now_str),
    )


def generate_day_summary(
    db: Database,
    *,
    diary_date: str | date,
    track: str,
    llm_provider: LLMProvider | None = None,
    now_str: str | None = None,
    status: str = "sealed",
    user_tz: str = "Asia/Shanghai",
    allow_external_dark_derivation: bool = True,
) -> dict[str, Any]:
    """Generate and persist a single-day summary on an independent track ('light' or 'full').

    - Automatically triggers Map-Reduce when total raw text > 10,000 chars.
    - Enforces length caps: fine_text <= 320, coarse_text <= 140.
    - Preserves all keep_longer=1 anchors in key_points (ordinary AI points capped at 5).
    - Re-verifies `source_hash` inside BEGIN IMMEDIATE before committing; discards stale
      computations, wipes to dirty, and re-enqueues `refresh_summary` on any mismatch.
    - Respects `allow_external_dark_derivation`: forces local `RuleBasedLLMProvider` on `full`
      track when disabled.
    """
    if track not in _VALID_TRACKS:
        raise ValidationError(f"Invalid track {track!r}; expected 'light' or 'full'", code="invalid_track")
    if status not in ("draft", "sealed"):
        raise ValidationError(f"Invalid target summary status {status!r}", code="invalid_status")

    day_str = _coerce_date(diary_date).isoformat()
    ts = now_str or now_iso(user_tz)

    with db.read_conn() as conn:
        rows, entry_count, records, keep_longer_items, initial_source_hash = _fetch_day_summary_source(
            conn,
            day_str=day_str,
            track=track,
        )

    if not rows:
        with db.write_tx() as conn:
            _, current_entry_count, _, _, current_source_hash = _fetch_day_summary_source(
                conn,
                day_str=day_str,
                track=track,
            )
            if current_source_hash != initial_source_hash:
                _discard_stale_and_requeue(
                    conn,
                    granularity="day",
                    period_key=day_str,
                    track=track,
                    current_entry_count=current_entry_count,
                    now_str=ts,
                )
                return {
                    "granularity": "day",
                    "period_key": day_str,
                    "track": track,
                    "status": "dirty",
                    "stale_discarded": True,
                    "requeued": True,
                    "expected_source_hash": initial_source_hash,
                    "actual_source_hash": current_source_hash,
                    "entry_count": current_entry_count,
                    "updated_at": ts,
                }
            result = _upsert_summary(
                conn,
                granularity="day",
                period_key=day_str,
                track=track,
                fine_text=None,
                coarse_text=None,
                key_points=[],
                status=status,
                source_hash=None,
                entry_count=0,
                now_str=ts,
            )
            result["stale_discarded"] = False
            return result

    entries_text = "\n".join(rec["line"] for rec in records)
    if track == "full" and not allow_external_dark_derivation:
        provider: LLMProvider = RuleBasedLLMProvider()
    else:
        provider = llm_provider if llm_provider is not None else RuleBasedLLMProvider()

    used_map_reduce = len(entries_text) > MAP_REDUCE_CHAR_THRESHOLD
    if used_map_reduce:
        chunks = _split_records_into_chunks(records, max_chunk_chars=MAP_REDUCE_CHUNK_CHARS)
        chunk_summaries = [
            provider.summarize_chunk(chunk_text, keep_longer_items=chunk_keep, diary_date=day_str)
            for chunk_text, chunk_keep in chunks
        ]
        raw_summary = provider.reduce_day_summaries(
            chunk_summaries,
            keep_longer_items=keep_longer_items,
            track=track,
            diary_date=day_str,
        )
    else:
        raw_summary = provider.summarize_day(
            entries_text,
            keep_longer_items=keep_longer_items,
            track=track,
            diary_date=day_str,
        )

    fine_text = _cap_text(raw_summary.get("fine_text"), FINE_TEXT_MAX_CHARS)
    coarse_text = _cap_text(raw_summary.get("coarse_text"), COARSE_DAY_MAX_CHARS)
    key_points = _preserve_keep_longer_points(raw_summary.get("key_points") or [], keep_longer_items)

    with db.write_tx() as conn:
        _, current_entry_count, _, _, current_source_hash = _fetch_day_summary_source(
            conn,
            day_str=day_str,
            track=track,
        )
        if current_source_hash != initial_source_hash:
            _discard_stale_and_requeue(
                conn,
                granularity="day",
                period_key=day_str,
                track=track,
                current_entry_count=current_entry_count,
                now_str=ts,
            )
            return {
                "granularity": "day",
                "period_key": day_str,
                "track": track,
                "status": "dirty",
                "stale_discarded": True,
                "requeued": True,
                "expected_source_hash": initial_source_hash,
                "actual_source_hash": current_source_hash,
                "entry_count": current_entry_count,
                "updated_at": ts,
            }

        result = _upsert_summary(
            conn,
            granularity="day",
            period_key=day_str,
            track=track,
            fine_text=fine_text,
            coarse_text=coarse_text,
            key_points=key_points,
            status=status,
            source_hash=initial_source_hash,
            entry_count=entry_count,
            now_str=ts,
        )
    result["used_map_reduce"] = used_map_reduce
    result["stale_discarded"] = False
    return result


def generate_week_summary(
    db: Database,
    *,
    week_key: str,
    track: str,
    llm_provider: LLMProvider | None = None,
    now_str: str | None = None,
    current_business_date: date | str | None = None,
    auto_seal_days: bool = True,
    user_tz: str = "Asia/Shanghai",
    day_cutoff: str = DEFAULT_DAY_CUTOFF,
    allow_external_dark_derivation: bool = True,
) -> dict[str, Any]:
    """Generate and seal a natural-week summary strictly from the 7 days' sealed summaries.

    ARCHITECTURAL INVARIANT:
    Never queries raw `entries` or `parts` when rolling up a week!
    Reads ONLY sealed `summaries` rows (`granularity='day'`, `status='sealed'`)
    for that week's 7 days (auto-sealing overdue days first only when requested and unsealed),
    and re-verifies `source_hash` inside BEGIN IMMEDIATE before committing.
    """
    if track not in _VALID_TRACKS:
        raise ValidationError(f"Invalid track {track!r}; expected 'light' or 'full'", code="invalid_track")

    week_days = iso_week_dates(week_key)
    day_keys = [d.isoformat() for d in week_days]
    ts = now_str or now_iso(user_tz)
    cutoff_date = (
        _coerce_date(current_business_date)
        if current_business_date is not None
        else date.fromisoformat(compute_diary_date(ts, user_tz, day_cutoff))
    )

    # Hard ironclad rule: NEVER seal or invoke weekly summary LLM for an unfinished natural week.
    if week_days[-1] >= cutoff_date:
        return {
            "granularity": "week",
            "period_key": week_key,
            "track": track,
            "status": "skipped",
            "skipped": True,
            "reason": "week_not_finished",
            "week_end_date": week_days[-1].isoformat(),
            "current_business_date": cutoff_date.isoformat(),
            "stale_discarded": False,
            "updated_at": ts,
        }

    if auto_seal_days:
        placeholders = ",".join("?" for _ in day_keys)
        with db.read_conn() as conn:
            existing_rows = conn.execute(
                f"""
                SELECT period_key, status
                FROM summaries
                WHERE granularity = 'day'
                  AND track = ?
                  AND period_key IN ({placeholders})
                """,
                [track, *day_keys],
            ).fetchall()
        status_by_day = {r["period_key"]: r["status"] for r in existing_rows}

        for day_obj in week_days:
            day_str = day_obj.isoformat()
            if day_obj >= cutoff_date:
                continue
            if status_by_day.get(day_str) != "sealed":
                day_res = generate_day_summary(
                    db,
                    diary_date=day_str,
                    track=track,
                    llm_provider=llm_provider,
                    now_str=ts,
                    status="sealed",
                    user_tz=user_tz,
                    allow_external_dark_derivation=allow_external_dark_derivation,
                )
                if day_res.get("stale_discarded"):
                    # Abort immediately on any stale day: mark week dirty & requeue, never produce a partial week summary.
                    with db.write_tx() as conn:
                        _, _, current_entry_count, _ = _fetch_week_summary_source(
                            conn,
                            week_key=week_key,
                            day_keys=day_keys,
                            track=track,
                        )
                        _discard_stale_and_requeue(
                            conn,
                            granularity="week",
                            period_key=week_key,
                            track=track,
                            current_entry_count=current_entry_count,
                            now_str=ts,
                        )
                    return {
                        "granularity": "week",
                        "period_key": week_key,
                        "track": track,
                        "status": "dirty",
                        "stale_discarded": True,
                        "requeued": True,
                        "aborted_on_day": day_str,
                        "entry_count": current_entry_count,
                        "updated_at": ts,
                    }

    # STRICT READ: ONLY `summaries` table (NEVER `entries` or `parts`).
    with db.read_conn() as conn:
        daily_coarses, all_keep_points, total_entry_count, initial_source_hash = _fetch_week_summary_source(
            conn,
            week_key=week_key,
            day_keys=day_keys,
            track=track,
        )

    if total_entry_count == 0 or not daily_coarses:
        with db.write_tx() as conn:
            _, _, current_entry_count, current_source_hash = _fetch_week_summary_source(
                conn,
                week_key=week_key,
                day_keys=day_keys,
                track=track,
            )
            if current_source_hash != initial_source_hash:
                _discard_stale_and_requeue(
                    conn,
                    granularity="week",
                    period_key=week_key,
                    track=track,
                    current_entry_count=current_entry_count,
                    now_str=ts,
                )
                return {
                    "granularity": "week",
                    "period_key": week_key,
                    "track": track,
                    "status": "dirty",
                    "stale_discarded": True,
                    "requeued": True,
                    "expected_source_hash": initial_source_hash,
                    "actual_source_hash": current_source_hash,
                    "entry_count": current_entry_count,
                    "updated_at": ts,
                }
            result = _upsert_summary(
                conn,
                granularity="week",
                period_key=week_key,
                track=track,
                fine_text=None,
                coarse_text=None,
                key_points=[],
                status="sealed",
                source_hash=None,
                entry_count=0,
                now_str=ts,
            )
            result["stale_discarded"] = False
            return result

    if track == "full" and not allow_external_dark_derivation:
        provider: LLMProvider = RuleBasedLLMProvider()
    else:
        provider = llm_provider if llm_provider is not None else RuleBasedLLMProvider()

    raw_week = provider.summarize_week(
        daily_coarses,
        keep_longer_items=[],
        week_key=week_key,
        track=track,
    )
    coarse_text = _cap_text(raw_week.get("coarse_text"), COARSE_WEEK_MAX_CHARS)
    week_kp_candidates = raw_week.get("key_points") or all_keep_points
    key_points = _preserve_keep_longer_points(week_kp_candidates, [])

    with db.write_tx() as conn:
        _, _, current_entry_count, current_source_hash = _fetch_week_summary_source(
            conn,
            week_key=week_key,
            day_keys=day_keys,
            track=track,
        )
        if current_source_hash != initial_source_hash:
            _discard_stale_and_requeue(
                conn,
                granularity="week",
                period_key=week_key,
                track=track,
                current_entry_count=current_entry_count,
                now_str=ts,
            )
            return {
                "granularity": "week",
                "period_key": week_key,
                "track": track,
                "status": "dirty",
                "stale_discarded": True,
                "requeued": True,
                "expected_source_hash": initial_source_hash,
                "actual_source_hash": current_source_hash,
                "entry_count": current_entry_count,
                "updated_at": ts,
            }

        result = _upsert_summary(
            conn,
            granularity="week",
            period_key=week_key,
            track=track,
            fine_text=None,
            coarse_text=coarse_text,
            key_points=key_points,
            status="sealed",
            source_hash=initial_source_hash,
            entry_count=total_entry_count,
            now_str=ts,
        )
    result["stale_discarded"] = False
    return result


def mark_recent_summaries_for_rebuild(
    db: Database,
    *,
    config: RosemaryConfig,
    days: int = 35,
    tracks: tuple[str, ...] = ("light", "full"),
    now: str | datetime | None = None,
) -> dict[str, Any]:
    """Mark past-N-days day/week summaries dirty and enqueue async refresh_summary jobs for DerivationWorker."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValidationError(f"days must be an integer >= 1, got {days!r}", code="invalid_days")

    ordered_tracks = list(dict.fromkeys(tracks))
    if not ordered_tracks:
        raise ValidationError("tracks must be non-empty", code="invalid_track")
    for track in ordered_tracks:
        if track not in _VALID_TRACKS:
            raise ValidationError(f"Invalid track {track!r}; expected 'light' or 'full'", code="invalid_track")

    if now is not None and now != "":
        from rosemary.time_utils import to_user_tz

        ts = to_user_tz(now, config.user_tz).isoformat(timespec="seconds")
    else:
        ts = now_iso(config.user_tz)

    today_str = compute_diary_date(ts, config.user_tz, config.day_cutoff)
    today_date = date.fromisoformat(today_str)
    cutoff_date_obj = today_date - timedelta(days=int(days))
    cutoff_date = cutoff_date_obj.isoformat()

    marked_days_count = 0
    marked_weeks_count = 0
    enqueued_jobs_count = 0

    def _enqueue_refresh_if_idle(
        conn: sqlite3.Connection,
        *,
        granularity: str,
        period_key: str,
        track: str,
        priority: int,
    ) -> bool:
        dedup_key = f"refresh_summary:{granularity}:{period_key}:{track}"
        existing = conn.execute(
            "SELECT status FROM jobs WHERE dedup_key = ?",
            (dedup_key,),
        ).fetchone()
        if existing is not None and existing["status"] in ("pending", "running"):
            return False

        payload_json = json.dumps(
            {
                "granularity": granularity,
                "period_key": period_key,
                "track": track,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        job_id = f"job_{uuid.uuid4().hex[:16]}"
        conn.execute(
            """
            INSERT INTO jobs (
                id, job_type, dedup_key, payload_json, priority,
                status, attempts, max_attempts, next_run_at, last_error,
                created_at, updated_at
            )
            VALUES (?, 'refresh_summary', ?, ?, ?, 'pending', 0, 3, ?, NULL, ?, ?)
            ON CONFLICT(dedup_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                priority     = excluded.priority,
                status       = 'pending',
                attempts     = 0,
                last_error   = NULL,
                next_run_at  = excluded.next_run_at,
                updated_at   = excluded.updated_at
            """,
            (job_id, dedup_key, payload_json, priority, ts, ts, ts),
        )
        return True

    with db.write_tx() as conn:
        for track in ordered_tracks:
            sens_clause = "AND p.sensitivity = 'light'" if track == "light" else ""
            active_part_days = {
                str(r["diary_date"])
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT d.diary_date
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = e.doc_id
                    WHERE d.doc_type = 'diary'
                      AND d.diary_date IS NOT NULL
                      AND d.diary_date >= ?
                      AND d.diary_date < ?
                      AND d.deleted_at IS NULL
                      AND e.deleted_at IS NULL
                      AND p.deleted_at IS NULL
                      {sens_clause}
                    """,
                    (cutoff_date, today_str),
                ).fetchall()
            }
            existing_day_rows = {
                str(r["period_key"])
                for r in conn.execute(
                    """
                    SELECT period_key
                    FROM summaries
                    WHERE granularity = 'day'
                      AND track = ?
                      AND period_key >= ?
                      AND period_key < ?
                    """,
                    (track, cutoff_date, today_str),
                ).fetchall()
            }
            target_days = sorted(active_part_days | existing_day_rows)

            for day_str in target_days:
                conn.execute(
                    """
                    INSERT INTO summaries (
                        granularity, period_key, track, fine_text, coarse_text,
                        key_points_json, status, source_hash, entry_count, updated_at
                    )
                    VALUES ('day', ?, ?, NULL, NULL, NULL, 'dirty', NULL, 0, ?)
                    ON CONFLICT(granularity, period_key, track) DO UPDATE SET
                        status     = 'dirty',
                        updated_at = excluded.updated_at
                    """,
                    (day_str, track, ts),
                )
                marked_days_count += 1
                if _enqueue_refresh_if_idle(
                    conn,
                    granularity="day",
                    period_key=day_str,
                    track=track,
                    priority=5,
                ):
                    enqueued_jobs_count += 1

            target_weeks_set: set[str] = set()
            for day_str in target_days:
                wk = iso_week_key(day_str)
                wk_days = iso_week_dates(wk)
                if wk_days[-1] < today_date and wk_days[-1] >= cutoff_date_obj:
                    target_weeks_set.add(wk)

            existing_week_rows = conn.execute(
                """
                SELECT period_key
                FROM summaries
                WHERE granularity = 'week'
                  AND track = ?
                """,
                (track,),
            ).fetchall()
            for r in existing_week_rows:
                wk = str(r["period_key"])
                try:
                    wk_days = iso_week_dates(wk)
                except ValidationError:
                    continue
                if cutoff_date_obj <= wk_days[-1] < today_date:
                    target_weeks_set.add(wk)

            for wk in sorted(target_weeks_set):
                conn.execute(
                    """
                    INSERT INTO summaries (
                        granularity, period_key, track, fine_text, coarse_text,
                        key_points_json, status, source_hash, entry_count, updated_at
                    )
                    VALUES ('week', ?, ?, NULL, NULL, NULL, 'dirty', NULL, 0, ?)
                    ON CONFLICT(granularity, period_key, track) DO UPDATE SET
                        status     = 'dirty',
                        updated_at = excluded.updated_at
                    """,
                    (wk, track, ts),
                )
                marked_weeks_count += 1
                if _enqueue_refresh_if_idle(
                    conn,
                    granularity="week",
                    period_key=wk,
                    track=track,
                    priority=6,
                ):
                    enqueued_jobs_count += 1

    return {
        "days": int(days),
        "tracks": ordered_tracks,
        "cutoff_date": cutoff_date,
        "marked_days": marked_days_count,
        "marked_weeks": marked_weeks_count,
        "enqueued_jobs": enqueued_jobs_count,
    }


def seal_overdue_summaries(
    db: Database,
    *,
    config: RosemaryConfig,
    llm_provider: LLMProvider | None = None,
    now: str | datetime | None = None,
    tracks: tuple[str, ...] = ("light", "full"),
    include_dirty: bool = True,
    force_days: int | None = None,
) -> dict[str, Any]:
    """Seal all overdue past diary days (< D) in the wake window (plus dirty/draft days) and past weeks.

    When `force_days` is provided (>= 1), regenerates and reseals all past diary days in
    `[today - force_days, today)` and their completed past weeks even if already sealed.
    """
    if force_days is not None:
        if isinstance(force_days, bool) or not isinstance(force_days, int) or force_days < 1:
            raise ValidationError(
                f"force_days must be an integer >= 1, got {force_days!r}",
                code="invalid_force_days",
            )

    if now is not None and now != "":
        from rosemary.time_utils import to_user_tz

        ts = to_user_tz(now, config.user_tz).isoformat(timespec="seconds")
    else:
        ts = now_iso(config.user_tz)

    today_str = compute_diary_date(ts, config.user_tz, config.day_cutoff)
    today_date = date.fromisoformat(today_str)
    windows = compute_wake_windows(today_date)
    if force_days is not None:
        force_cutoff_date: date | None = today_date - timedelta(days=int(force_days))
        force_cutoff_str: str | None = force_cutoff_date.isoformat()
        window_start_str = min(windows.weeks[0].start_date, force_cutoff_date).isoformat()
    else:
        force_cutoff_date = None
        force_cutoff_str = None
        window_start_str = windows.weeks[0].start_date.isoformat()

    sealed_days: list[tuple[str, str]] = []
    sealed_weeks: list[tuple[str, str]] = []

    with db.read_conn() as conn:
        diary_doc_dates = [
            r["diary_date"]
            for r in conn.execute(
                """
                SELECT DISTINCT diary_date
                FROM documents
                WHERE doc_type = 'diary'
                  AND diary_date IS NOT NULL
                  AND diary_date >= ?
                  AND diary_date < ?
                  AND deleted_at IS NULL
                ORDER BY diary_date ASC
                """,
                (window_start_str, today_str),
            ).fetchall()
        ]
        summary_rows = conn.execute(
            """
            SELECT granularity, period_key, track, status
            FROM summaries
            """
        ).fetchall()

    existing_status: dict[tuple[str, str, str], str] = {
        (r["granularity"], r["period_key"], r["track"]): r["status"] for r in summary_rows
    }

    for track in tracks:
        if track not in _VALID_TRACKS:
            raise ValidationError(f"Invalid track {track!r}", code="invalid_track")

        # Collect all overdue days < today_str that need sealing on this track.
        candidate_days: set[str] = set(diary_doc_dates)
        for (gran, pkey, tr), st in existing_status.items():
            if gran == "day" and tr == track and pkey < today_str:
                if st == "draft" or (include_dirty and st == "dirty"):
                    candidate_days.add(pkey)
                elif force_cutoff_str is not None and pkey >= force_cutoff_str:
                    candidate_days.add(pkey)

        days_updated_for_weeks: set[str] = set()
        for day_str in sorted(candidate_days):
            cur_status = existing_status.get(("day", day_str, track))
            is_forced_day = force_cutoff_str is not None and force_cutoff_str <= day_str < today_str
            if not is_forced_day:
                if cur_status == "sealed":
                    continue
                if cur_status == "dirty" and not include_dirty:
                    continue
            day_res = generate_day_summary(
                db,
                diary_date=day_str,
                track=track,
                llm_provider=llm_provider,
                now_str=ts,
                status="sealed",
                user_tz=config.user_tz,
                allow_external_dark_derivation=config.allow_external_dark_derivation,
            )
            if not day_res.get("stale_discarded"):
                sealed_days.append((day_str, track))
                days_updated_for_weeks.add(iso_week_key(day_str))
                existing_status[("day", day_str, track)] = "sealed"

        # Seal the 3 completed past natural weeks in the wake window (plus any dirty/forced past weeks)
        target_weeks: list[str] = [w.week_key for w in windows.weeks]
        for wk in sorted(days_updated_for_weeks):
            wk_days = iso_week_dates(wk)
            if wk_days[-1] < today_date and wk not in target_weeks:
                target_weeks.append(wk)
        for (gran, pkey, tr), st in list(existing_status.items()):
            if gran == "week" and tr == track and pkey not in target_weeks:
                wk_days = iso_week_dates(pkey)
                if wk_days[-1] < today_date and (
                    st == "draft"
                    or (include_dirty and st == "dirty")
                    or (force_cutoff_date is not None and wk_days[-1] >= force_cutoff_date)
                ):
                    target_weeks.append(pkey)

        for wk in sorted(set(target_weeks)):
            cur_status = existing_status.get(("week", wk, track))
            wk_days = iso_week_dates(wk)
            is_forced_week = force_cutoff_date is not None and force_cutoff_date <= wk_days[-1] < today_date
            if not is_forced_week:
                if cur_status == "sealed" and wk not in days_updated_for_weeks:
                    continue
                if cur_status == "dirty" and not include_dirty:
                    continue
            week_res = generate_week_summary(
                db,
                week_key=wk,
                track=track,
                llm_provider=llm_provider,
                now_str=ts,
                current_business_date=today_date,
                auto_seal_days=True,
                user_tz=config.user_tz,
                day_cutoff=config.day_cutoff,
                allow_external_dark_derivation=config.allow_external_dark_derivation,
            )
            if not week_res.get("stale_discarded") and not week_res.get("skipped"):
                sealed_weeks.append((wk, track))
                existing_status[("week", wk, track)] = "sealed"

    return {
        "current_business_date": today_str,
        "sealed_days": sealed_days,
        "sealed_weeks": sealed_weeks,
    }
