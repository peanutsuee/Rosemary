"""Web Dashboard service operations delegated from RosemaryService.

All SQLite reads and writes stay strictly inside the service layer and enforce
Rosemary's light/dark physical isolation and one-way dark sensitivity ratchet.
"""

from __future__ import annotations

import calendar
import copy
import hashlib
import io
import json
import logging
import math
import re
import sqlite3
import tempfile
import uuid
import zipfile
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from rosemary.conflicts import resolve_preserved_supersession, snapshot_part_supersessions
from rosemary.errors import ConflictError, NotFoundError, PermissionDeniedError, ValidationError
from rosemary.exporter import export_markdown
from rosemary.migrate_ob import dry_run_ob_migration, run_ob_migration
from rosemary.preferences import (
    _PREF_LINE_RE,
    _TRIGGER_SPLIT_RE,
    _trigger_matches,
    clear_preference_notes_cache,
)
from rosemary.providers import normalize_cues, pack_vector
from rosemary.time_utils import compute_diary_date, iso_week_key, monday_of, parse_iso

if TYPE_CHECKING:
    from rosemary.service import RosemaryService

logger = logging.getLogger("rosemary.dashboard")

UNSET: Any = object()

CORE_BOOT_SLUGS: frozenset[str] = frozenset(
    {"boot:profile", "boot:rules", "boot:code_rules", "boot:intimate"}
)
PROTECTED_BOOT_SLUGS: frozenset[str] = CORE_BOOT_SLUGS | frozenset(
    {"boot:preferences", "boot:people"}
)
_BOOT_DISPLAY_ORDER: dict[str, int] = {
    "boot:profile": 0,
    "boot:rules": 1,
    "boot:code_rules": 2,
    "boot:preferences": 3,
    "boot:intimate": 4,
    "boot:people": 5,
}
_CLOSING_MOOD_RE = re.compile(
    r"(?:收尾心境|未完话头|收尾状态|心境收尾)\s*[：:]\s*([^\n]+)"
)
_PERSON_DESC_WITH_REL_RE = re.compile(
    r"^(?P<name>[^（()）：:]+?)\s*[（(](?P<rel>[^）)]+)[）)]\s*(?:[：:]\s*(?P<note>.*))?$"
)
_PERSON_DESC_NO_REL_RE = re.compile(
    r"^(?P<name>[^：:]+?)(?:\s*[：:]\s*(?P<note>.*))?$"
)
_PERSON_PEER_SUFFIX_RE = re.compile(r"\s*\[关联\s*[：:]\s*(?P<peers>[^\]]*)\]\s*$")
_PERSON_PEER_SPLIT_RE = re.compile(r"[,，、;；]+")
_PERSON_PEER_PAREN_RE = re.compile(r"^(?P<name>[^（()）]+?)\s*[（(](?P<label>[^）)]+)[）)]\s*$")
_INTIMATE_PREFERENCE_CATEGORIES: frozenset[str] = frozenset(
    {"忌口", "雷区", "喜好", "偏好", "禁区"}
)


def _compact(text: str | None, max_chars: int = 120) -> str:
    if not text:
        return ""
    cleaned = " ".join(str(text).split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 1].rstrip() + "…"


def _parse_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _extract_closing_mood(fine_text: str | None) -> str | None:
    if not fine_text:
        return None
    match = _CLOSING_MOOD_RE.search(fine_text)
    if match is None:
        return None
    mood = match.group(1).strip()
    return mood or None


def _serialize_dashboard_part(row: sqlite3.Row) -> dict[str, Any]:
    cues = normalize_cues(_parse_json_list(row["cues_json"]))
    return {
        "part_id": str(row["id"]),
        "seg_id": str(row["seg_id"]),
        "part_index": int(row["part_index"]),
        "text": str(row["content"]),
        "sensitivity": str(row["sensitivity"]),
        "keep_longer": bool(row["keep_longer"]),
        "allow_resurface": bool(row["allow_resurface"]),
        "is_verbatim": bool(row["is_verbatim"]),
        "is_playful": bool(row["is_playful"]),
        "cues": cues,
        "source": str(row["source"]),
    }


def _filter_segments_by_scope(
    segments: list[dict[str, Any]],
    *,
    include_dark: bool,
    dark_only: bool,
) -> list[dict[str, Any]]:
    if not include_dark:
        if dark_only:
            return []
        return [s for s in segments if isinstance(s, dict) and s.get("sensitivity") == "light"]
    if dark_only:
        return [s for s in segments if isinstance(s, dict) and s.get("sensitivity") == "dark"]
    return [s for s in segments if isinstance(s, dict)]


def _entry_revision_info(
    conn: sqlite3.Connection,
    entry_id: str,
    current_version: int,
) -> tuple[bool, int | None]:
    rows = conn.execute(
        """
        SELECT DISTINCT version
        FROM entry_revisions
        WHERE entry_id = ? AND version < ?
        ORDER BY version DESC
        """,
        (entry_id, current_version),
    ).fetchall()
    if not rows:
        return False, None
    return True, int(rows[0]["version"])


def _visible_linked_buckets_for_entry(
    conn: sqlite3.Connection,
    entry_id: str,
    *,
    include_dark: bool,
    dark_only: bool,
) -> list[dict[str, Any]]:
    if not include_dark and dark_only:
        return []
    sens_clause = ""
    if not include_dark:
        sens_clause = "AND COALESCE(d.fixed_sensitivity, 'light') = 'light'"
    elif dark_only:
        sens_clause = "AND d.fixed_sensitivity = 'dark'"

    rows = conn.execute(
        f"""
        SELECT d.id, d.slug, d.title, d.category, d.fixed_sensitivity, d.status
        FROM topic_entry_links l
        JOIN documents d ON d.id = l.topic_doc_id
        WHERE l.entry_id = ?
          AND d.doc_type = 'topic'
          AND d.deleted_at IS NULL
          {sens_clause}
        ORDER BY l.created_at ASC, d.slug ASC
        """,
        (entry_id,),
    ).fetchall()

    return [
        {
            "doc_id": str(r["id"]),
            "slug": str(r["slug"]),
            "title": str(r["title"]),
            "category": str(r["category"] or "code"),
            "sensitivity": str(r["fixed_sensitivity"] or "light"),
            "status": str(r["status"]),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# 1. Meta
# ---------------------------------------------------------------------------


def dashboard_meta(
    service: RosemaryService,
    *,
    include_dark: bool = False,
) -> dict[str, Any]:
    _, now_str = service._resolve_now(None)
    today_str = compute_diary_date(now_str, service.config.user_tz, service.config.day_cutoff)
    gate_slot = service.config.resolve_gate_llm_config()
    summary_slot = service.config.resolve_summary_llm_config()
    floor_res = service.config.resolve_vector_similarity_floor()
    return {
        "ok": True,
        "today": today_str,
        "user_tz": service.config.user_tz,
        "day_cutoff": service.config.day_cutoff,
        "models": {
            "gate_model": gate_slot.model or None,
            "summary_model": summary_slot.model or None,
            "embed_model": service.config.embed_model or None,
            "embed_threshold": floor_res.threshold,
            "allow_external_dark_derivation": bool(service.config.allow_external_dark_derivation),
            "recall_hook_gate_enabled": bool(service.config.recall_hook_gate_enabled),
        },
        "backup": service.get_backup_status(),
        "trash_summary": service.get_trash_summary(include_dark=include_dark),
    }


# ---------------------------------------------------------------------------
# 2. Calendar
# ---------------------------------------------------------------------------


def dashboard_calendar(
    service: RosemaryService,
    *,
    year: int,
    month: int,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    if not isinstance(year, int) or isinstance(year, bool) or year < 1970 or year > 2100:
        raise ValidationError(f"year must be between 1970 and 2100, got {year!r}", code="invalid_year")
    if not isinstance(month, int) or isinstance(month, bool) or month < 1 or month > 12:
        raise ValidationError(f"month must be between 1 and 12, got {month!r}", code="invalid_month")

    _, now_str = service._resolve_now(None)
    today_str = compute_diary_date(now_str, service.config.user_tz, service.config.day_cutoff)

    if not include_dark and dark_only:
        return {
            "year": year,
            "month": month,
            "today": today_str,
            "months_with_data": [],
            "days": {},
            "weeks": {},
        }

    first_day = date(year, month, 1)
    last_day = date(year, month, calendar.monthrange(year, month)[1])
    first_str = first_day.isoformat()
    last_str = last_day.isoformat()

    part_sens_clause = ""
    if not include_dark:
        part_sens_clause = "AND p.sensitivity = 'light'"
    elif dark_only:
        part_sens_clause = "AND p.sensitivity = 'dark'"

    with service.db.read_conn() as conn:
        # Months with visible diary entries
        month_rows = conn.execute(
            f"""
            SELECT DISTINCT substr(d.diary_date, 1, 7) AS ym
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'diary'
              AND d.diary_date IS NOT NULL
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND p.deleted_at IS NULL
              {part_sens_clause}
            ORDER BY ym ASC
            """
        ).fetchall()
        months_with_data = [str(r["ym"]) for r in month_rows if r["ym"]]

        # Visible parts in the target month
        day_part_rows = conn.execute(
            f"""
            SELECT
                d.id AS doc_id,
                d.diary_date,
                p.sensitivity,
                p.keep_longer,
                p.content
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'diary'
              AND d.diary_date >= ? AND d.diary_date <= ?
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND p.deleted_at IS NULL
              {part_sens_clause}
            ORDER BY d.diary_date ASC, e.seq ASC, p.part_index ASC
            """,
            (first_str, last_str),
        ).fetchall()

        # Also check which days in month have light parts (for safe dark_only summary_preview)
        light_days_in_month: set[str] = set()
        if include_dark and dark_only:
            lrows = conn.execute(
                """
                SELECT DISTINCT d.diary_date
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = e.doc_id
                WHERE d.doc_type = 'diary'
                  AND d.diary_date >= ? AND d.diary_date <= ?
                  AND d.deleted_at IS NULL
                  AND e.deleted_at IS NULL
                  AND p.deleted_at IS NULL
                  AND p.sensitivity = 'light'
                """,
                (first_str, last_str),
            ).fetchall()
            light_days_in_month = {str(r["diary_date"]) for r in lrows if r["diary_date"]}

        # Day summaries for the month (strictly respecting track isolation)
        day_sum_tracks = ("light",) if not include_dark else ("light", "full")
        placeholders = ",".join("?" for _ in day_sum_tracks)
        day_sum_rows = conn.execute(
            f"""
            SELECT period_key, track, fine_text, coarse_text, status
            FROM summaries
            WHERE granularity = 'day'
              AND period_key >= ? AND period_key <= ?
              AND track IN ({placeholders})
            """,
            [first_str, last_str, *day_sum_tracks],
        ).fetchall()
        day_summaries: dict[tuple[str, str], sqlite3.Row] = {
            (str(r["period_key"]), str(r["track"])): r for r in day_sum_rows
        }

        days: dict[str, dict[str, Any]] = {}
        first_snippet_by_day: dict[str, str] = {}
        for r in day_part_rows:
            dd = str(r["diary_date"])
            if dd not in days:
                days[dd] = {
                    "doc_id": str(r["doc_id"]),
                    "has_diary": True,
                    "has_dark": False,
                    "has_star": False,
                    "has_remind": False,
                    "part_count": 0,
                    "summary_preview": None,
                }
                first_snippet_by_day[dd] = _compact(r["content"], 90)
            entry_info = days[dd]
            entry_info["part_count"] += 1
            if include_dark and r["sensitivity"] == "dark":
                entry_info["has_dark"] = True
            if int(r["keep_longer"]) == 1:
                entry_info["has_star"] = True

        for dd, info in days.items():
            preview: str | None = None
            if not include_dark:
                srow = day_summaries.get((dd, "light"))
                if srow is not None:
                    preview = _compact(srow["coarse_text"] or srow["fine_text"], 90) or None
            elif dark_only:
                # Only use full summary when day has no light parts (pure dark day); else dark part snippet
                if dd not in light_days_in_month:
                    srow = day_summaries.get((dd, "full"))
                    if srow is not None:
                        preview = _compact(srow["coarse_text"] or srow["fine_text"], 90) or None
            else:
                srow = day_summaries.get((dd, "full")) or day_summaries.get((dd, "light"))
                if srow is not None:
                    preview = _compact(srow["coarse_text"] or srow["fine_text"], 90) or None
            if not preview:
                preview = first_snippet_by_day.get(dd) or None
            info["summary_preview"] = preview

        # Pending reminders due within this month (pad SQL window by +/-1 day to handle cross-tz offsets)
        rem_sens_clause = ""
        if not include_dark:
            rem_sens_clause = "AND sensitivity = 'light'"
        elif dark_only:
            rem_sens_clause = "AND sensitivity = 'dark'"

        tz = ZoneInfo(service.config.user_tz)
        rem_pad_start = (first_day - timedelta(days=1)).isoformat()
        rem_pad_end = (last_day + timedelta(days=1)).isoformat()
        rem_rows = conn.execute(
            f"""
            SELECT due_at, title, sensitivity
            FROM reminders
            WHERE deleted_at IS NULL
              AND completed_at IS NULL
              AND due_at IS NOT NULL
              AND substr(due_at, 1, 10) >= ?
              AND substr(due_at, 1, 10) <= ?
              {rem_sens_clause}
            ORDER BY due_at ASC, id ASC
            """,
            (rem_pad_start, rem_pad_end),
        ).fetchall()
        for r in rem_rows:
            raw_due = str(r["due_at"])
            try:
                dd = parse_iso(raw_due, default_tz=service.config.user_tz).astimezone(tz).date().isoformat()
            except Exception:
                dd = raw_due[:10]
            if dd < first_str or dd > last_str:
                continue
            if dd in days:
                days[dd]["has_remind"] = True
                if include_dark and r["sensitivity"] == "dark":
                    days[dd]["has_dark"] = True
            else:
                days[dd] = {
                    "doc_id": None,
                    "has_diary": False,
                    "has_dark": bool(include_dark and r["sensitivity"] == "dark"),
                    "has_star": False,
                    "has_remind": True,
                    "part_count": 0,
                    "summary_preview": _compact(r["title"], 90) or None,
                }

        # Sealed weeks intersecting this month
        week_spans: list[tuple[date, date, str]] = []
        cur_mon = monday_of(first_day)
        while cur_mon <= last_day:
            cur_sun = cur_mon + timedelta(days=6)
            week_spans.append((cur_mon, cur_sun, iso_week_key(cur_mon)))
            cur_mon += timedelta(days=7)

        weeks: dict[str, dict[str, Any]] = {}
        if week_spans:
            week_keys = [wk for _, _, wk in week_spans]
            wk_ph = ",".join("?" for _ in week_keys)
            trk_ph = ",".join("?" for _ in day_sum_tracks)
            wk_rows = conn.execute(
                f"""
                SELECT period_key, track, fine_text, coarse_text, key_points_json, status, entry_count
                FROM summaries
                WHERE granularity = 'week'
                  AND status = 'sealed'
                  AND period_key IN ({wk_ph})
                  AND track IN ({trk_ph})
                """,
                [*week_keys, *day_sum_tracks],
            ).fetchall()
            wk_map: dict[tuple[str, str], sqlite3.Row] = {
                (str(r["period_key"]), str(r["track"])): r for r in wk_rows
            }

            for mon, sun, wk in week_spans:
                mon_str = mon.isoformat()
                sun_str = sun.isoformat()
                label = f"{mon.month}/{mon.day}–{sun.month}/{sun.day}"

                if not include_dark:
                    lrow = wk_map.get((wk, "light"))
                    if lrow is None:
                        continue
                    l_text = lrow["coarse_text"] or lrow["fine_text"]
                    l_kps = [str(x) for x in _parse_json_list(lrow["key_points_json"]) if str(x).strip()]
                    if not l_text and not l_kps and int(lrow["entry_count"]) == 0:
                        continue
                    weeks[mon_str] = {
                        "period_key": wk,
                        "monday_date": mon_str,
                        "sunday_date": sun_str,
                        "label": label,
                        "status": str(lrow["status"]),
                        "light_text": l_text,
                        "full_text": None,
                        "key_points": l_kps,
                    }
                elif dark_only:
                    # Only include weeks that actually contain dark diary parts
                    dark_cnt = int(
                        conn.execute(
                            """
                            SELECT COUNT(p.id) AS cnt
                            FROM parts p
                            JOIN entries e ON e.id = p.entry_id
                            JOIN documents d ON d.id = e.doc_id
                            WHERE d.doc_type = 'diary'
                              AND d.diary_date >= ? AND d.diary_date <= ?
                              AND d.deleted_at IS NULL
                              AND e.deleted_at IS NULL
                              AND p.deleted_at IS NULL
                              AND p.sensitivity = 'dark'
                            """,
                            (mon_str, sun_str),
                        ).fetchone()["cnt"]
                    )
                    if dark_cnt == 0:
                        continue
                    frow = wk_map.get((wk, "full"))
                    if frow is None:
                        continue
                    f_text = frow["coarse_text"] or frow["fine_text"]
                    f_kps = [str(x) for x in _parse_json_list(frow["key_points_json"]) if str(x).strip()]
                    if not f_text and not f_kps and int(frow["entry_count"]) == 0:
                        continue
                    weeks[mon_str] = {
                        "period_key": wk,
                        "monday_date": mon_str,
                        "sunday_date": sun_str,
                        "label": label,
                        "status": str(frow["status"]),
                        "light_text": None,
                        "full_text": f_text,
                        "key_points": f_kps,
                    }
                else:
                    lrow = wk_map.get((wk, "light"))
                    frow = wk_map.get((wk, "full"))
                    if lrow is None and frow is None:
                        continue
                    l_text = (lrow["coarse_text"] or lrow["fine_text"]) if lrow is not None else None
                    f_text = (frow["coarse_text"] or frow["fine_text"]) if frow is not None else None
                    primary = frow if frow is not None else lrow
                    assert primary is not None
                    kps = [str(x) for x in _parse_json_list(primary["key_points_json"]) if str(x).strip()]
                    if not l_text and not f_text and not kps and int(primary["entry_count"]) == 0:
                        continue
                    weeks[mon_str] = {
                        "period_key": wk,
                        "monday_date": mon_str,
                        "sunday_date": sun_str,
                        "label": label,
                        "status": str(primary["status"]),
                        "light_text": l_text,
                        "full_text": f_text,
                        "key_points": kps,
                    }

    return {
        "year": year,
        "month": month,
        "today": today_str,
        "months_with_data": months_with_data,
        "days": days,
        "weeks": weeks,
    }


# ---------------------------------------------------------------------------
# 3. Chronicle (keep_longer milestones)
# ---------------------------------------------------------------------------


def dashboard_chronicle(
    service: RosemaryService,
    *,
    days: int = 180,
    limit: int = 20,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    if not isinstance(days, int) or isinstance(days, bool) or days < 1:
        raise ValidationError("days must be an integer >= 1", code="invalid_days")
    eff_limit = min(max(int(limit), 1), 50)

    if not include_dark and dark_only:
        return {"items": [], "total": 0}

    _, now_str = service._resolve_now(None)
    today_date = date.fromisoformat(
        compute_diary_date(now_str, service.config.user_tz, service.config.day_cutoff)
    )
    cutoff_date = (today_date - timedelta(days=days)).isoformat()

    sens_clause = ""
    if not include_dark:
        sens_clause = (
            "AND p.sensitivity = 'light' "
            "AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
        )
    elif dark_only:
        sens_clause = "AND (p.sensitivity = 'dark' OR d.fixed_sensitivity = 'dark')"

    with service.db.read_conn() as conn:
        base_where = f"""
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = e.doc_id
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND p.keep_longer = 1
              AND COALESCE(d.diary_date, substr(e.occurred_start, 1, 10)) >= ?
              {sens_clause}
        """
        total = int(conn.execute(f"SELECT COUNT(*) AS cnt {base_where}", (cutoff_date,)).fetchone()["cnt"])
        rows = conn.execute(
            f"""
            SELECT
                p.id AS part_id,
                p.entry_id,
                p.doc_id,
                d.slug AS doc_slug,
                d.doc_type,
                d.diary_date,
                e.occurred_start,
                p.content,
                p.sensitivity,
                p.cues_json
            {base_where}
            ORDER BY COALESCE(d.diary_date, substr(e.occurred_start, 1, 10)) DESC,
                     e.occurred_start DESC,
                     p.part_index ASC
            LIMIT ?
            """,
            (cutoff_date, eff_limit),
        ).fetchall()

    items = [
        {
            "part_id": str(r["part_id"]),
            "entry_id": str(r["entry_id"]),
            "doc_id": str(r["doc_id"]),
            "doc_slug": str(r["doc_slug"]),
            "doc_type": str(r["doc_type"]),
            "diary_date": r["diary_date"],
            "occurred_start": str(r["occurred_start"]),
            "text": str(r["content"]),
            "sensitivity": str(r["sensitivity"]),
            "cues": normalize_cues(_parse_json_list(r["cues_json"])),
        }
        for r in rows
    ]
    return {"items": items, "total": total}


# ---------------------------------------------------------------------------
# 4. Day Detail
# ---------------------------------------------------------------------------


def dashboard_day(
    service: RosemaryService,
    *,
    diary_date: str,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    cleaned_date = diary_date.strip()
    try:
        date.fromisoformat(cleaned_date)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid diary_date {diary_date!r}; expected YYYY-MM-DD",
            code="invalid_diary_date",
        ) from exc

    if not include_dark and dark_only:
        return {
            "diary_date": cleaned_date,
            "doc": None,
            "summary": None,
            "entries": [],
            "linked_buckets": [],
            "reminders": [],
        }

    now_dt, _ = service._resolve_now(None)
    part_sens_clause = ""
    if not include_dark:
        part_sens_clause = "AND sensitivity = 'light'"
    elif dark_only:
        part_sens_clause = "AND sensitivity = 'dark'"

    with service.db.read_conn() as conn:
        doc = conn.execute(
            """
            SELECT *
            FROM documents
            WHERE doc_type = 'diary' AND diary_date = ? AND deleted_at IS NULL
            LIMIT 1
            """,
            (cleaned_date,),
        ).fetchone()

        entries_out: list[dict[str, Any]] = []
        linked_buckets_union: list[dict[str, Any]] = []
        seen_bucket_ids: set[str] = set()

        if doc is not None:
            entry_rows = conn.execute(
                """
                SELECT *
                FROM entries
                WHERE doc_id = ? AND deleted_at IS NULL
                ORDER BY seq ASC, id ASC
                """,
                (doc["id"],),
            ).fetchall()

            for erow in entry_rows:
                raw_segments = _parse_json_list(erow["raw_segments_json"])
                visible_segments = _filter_segments_by_scope(
                    raw_segments,
                    include_dark=include_dark,
                    dark_only=dark_only,
                )
                part_rows = conn.execute(
                    f"""
                    SELECT *
                    FROM parts
                    WHERE entry_id = ? AND deleted_at IS NULL
                      {part_sens_clause}
                    ORDER BY part_index ASC, id ASC
                    """,
                    (erow["id"],),
                ).fetchall()

                if not visible_segments and not part_rows:
                    continue

                has_history, prev_version = _entry_revision_info(
                    conn, str(erow["id"]), int(erow["version"])
                )
                entry_buckets = _visible_linked_buckets_for_entry(
                    conn,
                    str(erow["id"]),
                    include_dark=include_dark,
                    dark_only=dark_only,
                )
                for b in entry_buckets:
                    if b["doc_id"] not in seen_bucket_ids:
                        seen_bucket_ids.add(b["doc_id"])
                        linked_buckets_union.append(b)

                entries_out.append(
                    {
                        "entry_id": str(erow["id"]),
                        "doc_id": str(erow["doc_id"]),
                        "seq": int(erow["seq"]),
                        "version": int(erow["version"]),
                        "has_history": has_history,
                        "prev_version": prev_version,
                        "occurred_start": str(erow["occurred_start"]),
                        "recorded_tz": str(erow["recorded_tz"]),
                        "created_at": str(erow["created_at"]),
                        "author": str(erow["author"]),
                        "derivation_status": str(erow["derivation_status"]),
                        "allow_resurface": bool(erow["allow_resurface"]),
                        "has_dark": bool(erow["has_dark"]) if include_dark else False,
                        "raw_segments": visible_segments,
                        "parts": [_serialize_dashboard_part(p) for p in part_rows],
                        "linked_buckets": entry_buckets,
                    }
                )

        serialized_doc = (
            service._serialize_doc(doc, entry_count=len(entries_out))
            if (doc is not None and len(entries_out) > 0)
            else None
        )

        # Summary strictly follows track isolation
        summary_out: dict[str, Any] | None = None
        if serialized_doc is not None:
            track = "light" if not include_dark else "full"
            srow = conn.execute(
                """
                SELECT status, track, fine_text, coarse_text, key_points_json, entry_count
                FROM summaries
                WHERE granularity = 'day' AND period_key = ? AND track = ?
                LIMIT 1
                """,
                (cleaned_date, track),
            ).fetchone()
            if srow is not None:
                kps = [str(x) for x in _parse_json_list(srow["key_points_json"]) if str(x).strip()]
                if srow["fine_text"] or srow["coarse_text"] or kps or int(srow["entry_count"]) > 0:
                    summary_out = {
                        "status": str(srow["status"]),
                        "track": str(srow["track"]),
                        "fine_text": srow["fine_text"],
                        "coarse_text": srow["coarse_text"],
                        "key_points": kps,
                        "closing_mood": _extract_closing_mood(srow["fine_text"]),
                    }

        # Reminders due on diary_date (pad SQL window by +/-1 day to handle cross-tz offsets)
        rem_sens_clause = ""
        if not include_dark:
            rem_sens_clause = "AND sensitivity = 'light'"
        elif dark_only:
            rem_sens_clause = "AND sensitivity = 'dark'"

        tz = ZoneInfo(service.config.user_tz)
        target_d = date.fromisoformat(cleaned_date)
        rem_pad_start = (target_d - timedelta(days=1)).isoformat()
        rem_pad_end = (target_d + timedelta(days=1)).isoformat()
        rem_rows = conn.execute(
            f"""
            SELECT *
            FROM reminders
            WHERE deleted_at IS NULL
              AND due_at IS NOT NULL
              AND substr(due_at, 1, 10) >= ?
              AND substr(due_at, 1, 10) <= ?
              {rem_sens_clause}
            ORDER BY completed_at IS NOT NULL ASC, due_at ASC, id ASC
            """,
            (rem_pad_start, rem_pad_end),
        ).fetchall()
        reminders_out = []
        for r in rem_rows:
            raw_due = str(r["due_at"])
            try:
                local_due_day = parse_iso(raw_due, default_tz=service.config.user_tz).astimezone(tz).date().isoformat()
            except Exception:
                local_due_day = raw_due[:10]
            if local_due_day == cleaned_date:
                reminders_out.append(service._serialize_reminder(r, now_dt=now_dt))

    return {
        "diary_date": cleaned_date,
        "doc": serialized_doc,
        "summary": summary_out,
        "entries": entries_out,
        "linked_buckets": linked_buckets_union,
        "reminders": reminders_out,
    }


# ---------------------------------------------------------------------------
# 5. Manual Diary-to-Bucket Links (topic_entry_links)
# ---------------------------------------------------------------------------


def _verify_link_targets(
    service: RosemaryService,
    conn: sqlite3.Connection,
    *,
    topic_doc_id: str,
    entry_id: str,
    include_dark: bool,
) -> tuple[sqlite3.Row, sqlite3.Row]:
    topic_ref = topic_doc_id.strip() if isinstance(topic_doc_id, str) else ""
    entry_ref = entry_id.strip() if isinstance(entry_id, str) else ""
    if not topic_ref:
        raise ValidationError("topic_doc_id is required", code="missing_topic_doc_id")
    if not entry_ref:
        raise ValidationError("entry_id is required", code="missing_entry_id")

    tdoc = service._find_doc(conn, topic_ref)
    if tdoc is None or tdoc["deleted_at"] is not None:
        raise NotFoundError(f"Topic document not found: {topic_doc_id}", code="doc_not_found")
    if tdoc["doc_type"] != "topic":
        raise ValidationError(
            f"Document '{tdoc['slug']}' is not a topic document.",
            code="invalid_doc_type",
        )
    if not include_dark and tdoc["fixed_sensitivity"] == "dark":
        raise NotFoundError(f"Topic document not found: {topic_doc_id}", code="doc_not_found")

    entry, edoc = service._find_entry_with_doc(conn, entry_ref)
    if entry["deleted_at"] is not None or edoc["deleted_at"] is not None:
        raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")
    service._check_entry_dark_visibility(entry, edoc, include_dark=include_dark, entry_id=entry_ref)
    return tdoc, entry


def dashboard_add_link(
    service: RosemaryService,
    *,
    topic_doc_id: str,
    entry_id: str,
    include_dark: bool = False,
) -> dict[str, Any]:
    _, now_str = service._resolve_now(None)
    with service.db.write_tx() as conn:
        tdoc, entry = _verify_link_targets(
            service,
            conn,
            topic_doc_id=topic_doc_id,
            entry_id=entry_id,
            include_dark=include_dark,
        )
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO topic_entry_links (topic_doc_id, entry_id, created_at)
            VALUES (?, ?, ?)
            """,
            (tdoc["id"], entry["id"], now_str),
        )
        created = cur.rowcount > 0
    return {
        "ok": True,
        "topic_doc_id": str(tdoc["id"]),
        "entry_id": str(entry["id"]),
        "created": created,
    }


def dashboard_remove_link(
    service: RosemaryService,
    *,
    topic_doc_id: str,
    entry_id: str,
    include_dark: bool = False,
) -> dict[str, Any]:
    with service.db.write_tx() as conn:
        tdoc, entry = _verify_link_targets(
            service,
            conn,
            topic_doc_id=topic_doc_id,
            entry_id=entry_id,
            include_dark=include_dark,
        )
        cur = conn.execute(
            "DELETE FROM topic_entry_links WHERE topic_doc_id = ? AND entry_id = ?",
            (tdoc["id"], entry["id"]),
        )
        removed = cur.rowcount > 0
    return {"ok": True, "removed": removed}


# ---------------------------------------------------------------------------
# 6. Part White-box Edit
# ---------------------------------------------------------------------------


def dashboard_patch_part(
    service: RosemaryService,
    *,
    part_id: str,
    cues: Any = UNSET,
    keep_longer: Any = UNSET,
    allow_resurface: Any = UNSET,
    is_verbatim: Any = UNSET,
    is_playful: Any = UNSET,
    include_dark: bool = False,
) -> dict[str, Any]:
    cleaned_pid = part_id.strip() if isinstance(part_id, str) else ""
    if not cleaned_pid:
        raise ValidationError("part_id is required", code="missing_part_id")

    _, now_str = service._resolve_now(None)
    cues_to_embed: list[str] | None = None
    embed_allowed = False

    with service.db.write_tx() as conn:
        row = conn.execute(
            """
            SELECT p.*,
                   e.raw_segments_json, e.author, e.occurred_start, e.version AS entry_version,
                   e.derivation_status AS entry_derivation_status,
                   e.deleted_at AS entry_deleted_at,
                   d.doc_type, d.slug, d.diary_date, d.fixed_sensitivity, d.deleted_at AS doc_deleted_at
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.id = ?
            """,
            (cleaned_pid,),
        ).fetchone()
        if (
            row is None
            or row["deleted_at"] is not None
            or row["entry_deleted_at"] is not None
            or row["doc_deleted_at"] is not None
        ):
            raise NotFoundError(f"Part not found: {part_id}", code="part_not_found")
        if not include_dark and (
            row["sensitivity"] == "dark" or row["fixed_sensitivity"] == "dark"
        ):
            raise NotFoundError(f"Part not found: {part_id}", code="part_not_found")

        part_content = str(row["content"])
        part_sens = str(row["sensitivity"])
        doc_fixed_sens = row["fixed_sensitivity"]
        part_mutated = False

        if cues is not UNSET:
            norm_cues = normalize_cues(cues)
            cues_json = json.dumps(norm_cues, ensure_ascii=False) if norm_cues else None
            conn.execute(
                "UPDATE parts SET cues_json = ? WHERE id = ?",
                (cues_json, cleaned_pid),
            )
            conn.execute("DELETE FROM parts_fts WHERE part_id = ?", (cleaned_pid,))
            tokens = service.build_part_fts_tokens(
                part_content,
                cues=norm_cues,
                diary_date=row["diary_date"],
                occurred_start=row["occurred_start"],
            )
            conn.execute(
                "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
                (cleaned_pid, tokens),
            )
            conn.execute("DELETE FROM part_cue_embeddings WHERE part_id = ?", (cleaned_pid,))
            if norm_cues:
                cues_to_embed = norm_cues
                embed_allowed = bool(service.config.allow_external_dark_derivation) or (
                    part_sens == "light" and doc_fixed_sens != "dark"
                )
            part_mutated = True

        seg_flag_updates: dict[str, bool] = {}
        if keep_longer is not UNSET:
            if not isinstance(keep_longer, bool):
                raise ValidationError("keep_longer must be a boolean", code="invalid_keep_longer")
            conn.execute(
                "UPDATE parts SET keep_longer = ? WHERE id = ?",
                (1 if keep_longer else 0, cleaned_pid),
            )
            seg_flag_updates["keep_longer"] = bool(keep_longer)
            part_mutated = True

        if is_verbatim is not UNSET:
            if not isinstance(is_verbatim, bool):
                raise ValidationError("is_verbatim must be a boolean", code="invalid_is_verbatim")
            conn.execute(
                "UPDATE parts SET is_verbatim = ? WHERE id = ?",
                (1 if is_verbatim else 0, cleaned_pid),
            )
            seg_flag_updates["verbatim"] = bool(is_verbatim)
            part_mutated = True

        if is_playful is not UNSET:
            if not isinstance(is_playful, bool):
                raise ValidationError("is_playful must be a boolean", code="invalid_is_playful")
            conn.execute(
                "UPDATE parts SET is_playful = ? WHERE id = ?",
                (1 if is_playful else 0, cleaned_pid),
            )
            seg_flag_updates["playful"] = bool(is_playful)
            part_mutated = True

        seg_updated = False
        new_raw: str | None = None
        new_sha: str | None = None
        if seg_flag_updates:
            segments = _parse_json_list(row["raw_segments_json"])
            for seg in segments:
                if isinstance(seg, dict) and seg.get("seg_id") == row["seg_id"]:
                    for fk, fv in seg_flag_updates.items():
                        seg[fk] = fv
                    seg_updated = True
            if seg_updated:
                new_raw = json.dumps(segments, ensure_ascii=False)
                new_sha = service._compute_content_sha256(
                    target_type=str(row["doc_type"]),
                    slug=str(row["slug"]),
                    author=str(row["author"]),
                    segments=segments,
                )
            if keep_longer is not UNSET and row["doc_type"] == "diary" and row["diary_date"]:
                tracks: tuple[str, ...] = ("light", "full") if part_sens == "light" else ("full",)
                service._mark_summary_dirty_on_write(
                    conn,
                    diary_date=str(row["diary_date"]),
                    tracks=tracks,
                    now_str=now_str,
                )

        if part_mutated:
            new_version = int(row["entry_version"]) + 1
            was_pending_or_running = str(row["entry_derivation_status"]) in ("pending", "running")
            if seg_updated and new_raw is not None and new_sha is not None:
                if was_pending_or_running:
                    conn.execute(
                        """
                        UPDATE entries
                        SET raw_segments_json = ?,
                            content_sha256 = ?,
                            version = ?,
                            derivation_status = 'pending',
                            derivation_attempts = 0,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (new_raw, new_sha, new_version, now_str, row["entry_id"]),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE entries
                        SET raw_segments_json = ?,
                            content_sha256 = ?,
                            version = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (new_raw, new_sha, new_version, now_str, row["entry_id"]),
                    )
            else:
                if was_pending_or_running:
                    conn.execute(
                        """
                        UPDATE entries
                        SET version = ?,
                            derivation_status = 'pending',
                            derivation_attempts = 0,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (new_version, now_str, row["entry_id"]),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE entries
                        SET version = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (new_version, now_str, row["entry_id"]),
                    )

            if was_pending_or_running:
                service._enqueue_job(
                    conn,
                    job_type="derive_entry",
                    dedup_key=f"derive_entry:{row['entry_id']}",
                    payload={"entry_id": str(row["entry_id"]), "expected_version": new_version},
                    priority=10,
                    now_str=now_str,
                )

    if allow_resurface is not UNSET:
        service.mend(
            action="set_resurface",
            part_id=cleaned_pid,
            allow_resurface=allow_resurface,
            include_dark=include_dark,
        )

    # Best-effort cue embedding refresh outside write lock (never fail request if offline)
    if (
        cues_to_embed
        and embed_allowed
        and service.embed_provider is not None
        and getattr(service.embed_provider, "model_name", "").strip()
    ):
        model_name = service.embed_provider.model_name.strip()
        try:
            vecs = service.embed_provider.embed_texts(cues_to_embed)
            if len(vecs) == len(cues_to_embed):
                with service.db.write_tx() as conn:
                    conn.execute(
                        "DELETE FROM part_cue_embeddings WHERE part_id = ? AND model_name = ?",
                        (cleaned_pid, model_name),
                    )
                    for cue_idx, vec in enumerate(vecs):
                        conn.execute(
                            """
                            INSERT INTO part_cue_embeddings (part_id, cue_index, model_name, dim, vector)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (cleaned_pid, cue_idx, model_name, len(vec), pack_vector(vec)),
                        )
        except Exception:
            logger.warning("Failed to refresh cue embeddings for part %s (non-blocking)", cleaned_pid, exc_info=True)

    with service.db.read_conn() as conn:
        updated = conn.execute(
            """
            SELECT p.*, e.version AS entry_version
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            WHERE p.id = ?
            """,
            (cleaned_pid,),
        ).fetchone()
        if updated is None:
            raise NotFoundError(f"Part not found: {part_id}", code="part_not_found")
        out = _serialize_dashboard_part(updated)
        out["entry_version"] = int(updated["entry_version"])
        return out


# ---------------------------------------------------------------------------
# 7. Manual Brush Slicing & Forced Re-slice
# ---------------------------------------------------------------------------


def dashboard_manual_slice(
    service: RosemaryService,
    *,
    entry_id: str,
    slices: list[str] | None = None,
    segment_slices: list[dict[str, Any]] | None = None,
    sensitivity: str | None = None,
    include_dark: bool = False,
    dark_only: bool = False,
    expected_version: int | None = None,
) -> dict[str, Any]:
    cleaned_eid = entry_id.strip() if isinstance(entry_id, str) else ""
    if not cleaned_eid:
        raise ValidationError("entry_id is required", code="missing_entry_id")

    cleaned_seg_slices: list[tuple[str, str]] | None = None
    cleaned_slices: list[str] | None = None
    if segment_slices is not None:
        if not isinstance(segment_slices, list) or not segment_slices:
            raise ValidationError(
                "segment_slices must be a non-empty list of {seg_id, text}",
                code="invalid_slices",
            )
        parsed_items: list[tuple[str, str]] = []
        for item in segment_slices:
            if not isinstance(item, dict):
                raise ValidationError(
                    "Each segment_slices item must be an object with seg_id and text",
                    code="invalid_slices",
                )
            sid = str(item.get("seg_id") or "").strip()
            txt = str(item.get("text") or "").strip()
            if not sid or not txt:
                raise ValidationError(
                    "Each segment_slices item must have non-empty seg_id and text",
                    code="invalid_slices",
                )
            parsed_items.append((sid, txt))
        cleaned_seg_slices = parsed_items
    elif slices is not None:
        if not isinstance(slices, list):
            raise ValidationError("slices must be a non-empty list of strings", code="invalid_slices")
        cleaned_slices = [str(s).strip() for s in slices if isinstance(s, str) and str(s).strip()]
        if not cleaned_slices:
            raise ValidationError("slices must contain at least one non-empty string", code="invalid_slices")
    else:
        raise ValidationError(
            "Either segment_slices or slices must be provided",
            code="invalid_slices",
        )

    if sensitivity is not None and sensitivity not in ("light", "dark"):
        raise ValidationError(
            f"sensitivity must be 'light' or 'dark', got {sensitivity!r}",
            code="invalid_sensitivity",
        )
    if not include_dark and dark_only:
        raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")

    _, now_str = service._resolve_now(None)

    with service.db.write_tx() as conn:
        entry, doc = service._find_entry_with_doc(conn, cleaned_eid)
        if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")

        old_segments, _ = service._check_entry_dark_visibility(
            entry, doc, include_dark=include_dark, entry_id=cleaned_eid
        )
        doc_is_dark = doc["fixed_sensitivity"] == "dark"
        if dark_only and not doc_is_dark and not any(s.get("sensitivity") == "dark" for s in old_segments):
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")

        cur_version = int(entry["version"])
        if expected_version is not None and cur_version != int(expected_version):
            raise ConflictError(
                f"Version conflict on entry {cleaned_eid}: expected {expected_version}, actual {cur_version}.",
                code="version_conflict",
                details={"expected_version": expected_version, "actual_version": cur_version},
            )

        # Determine segments visible in the current (include_dark, dark_only) scope
        if not include_dark:
            visible_segments = [
                s for s in old_segments if isinstance(s, dict) and s.get("sensitivity") == "light"
            ]
        elif dark_only:
            visible_segments = [
                s
                for s in old_segments
                if isinstance(s, dict) and (doc_is_dark or s.get("sensitivity") == "dark")
            ]
        else:
            visible_segments = [s for s in old_segments if isinstance(s, dict)]

        if not visible_segments:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")

        all_seg_ids = {str(s.get("seg_id")) for s in old_segments if isinstance(s, dict) and s.get("seg_id")}
        visible_by_id = {
            str(s.get("seg_id")): s
            for s in visible_segments
            if isinstance(s, dict) and s.get("seg_id")
        }

        slices_by_seg: dict[str, list[str]] = {}
        target_seg_ids: set[str] = set()

        if cleaned_seg_slices is not None:
            for sid, txt in cleaned_seg_slices:
                if sid not in visible_by_id:
                    if not include_dark and sid in all_seg_ids:
                        raise NotFoundError(f"Segment not found: {sid}", code="segment_not_found")
                    raise ValidationError(
                        f"Segment {sid!r} is not in scope for entry {cleaned_eid}",
                        code="invalid_seg_id",
                    )
                slices_by_seg.setdefault(sid, []).append(txt)
                target_seg_ids.add(sid)
        else:
            assert cleaned_slices is not None
            if len(visible_segments) == 1:
                only_sid = str(visible_segments[0]["seg_id"])
                slices_by_seg[only_sid] = list(cleaned_slices)
                target_seg_ids.add(only_sid)
            else:
                distinct_sens = {
                    ("dark" if (doc_is_dark or s.get("sensitivity") == "dark") else "light")
                    for s in visible_segments
                }
                if len(distinct_sens) == 1:
                    fallback_sid = str(visible_segments[-1]["seg_id"])
                    for txt in cleaned_slices:
                        matched_sid: str | None = None
                        for seg in visible_segments:
                            if txt in str(seg.get("content") or ""):
                                matched_sid = str(seg["seg_id"])
                                break
                        chosen_sid = matched_sid or fallback_sid
                        slices_by_seg.setdefault(chosen_sid, []).append(txt)
                    target_seg_ids = set(visible_by_id.keys())
                else:
                    # Mixed light + dark in legacy slices mode: only accept unambiguous per-segment attribution
                    for txt in cleaned_slices:
                        matches = [
                            str(seg["seg_id"])
                            for seg in visible_segments
                            if txt in str(seg.get("content") or "")
                        ]
                        if len(matches) != 1:
                            raise ValidationError(
                                "Ambiguous slice across mixed light/dark segments; pass segment_slices with explicit seg_id.",
                                code="ambiguous_mixed_slice",
                            )
                        chosen_sid = matches[0]
                        slices_by_seg.setdefault(chosen_sid, []).append(txt)
                        target_seg_ids.add(chosen_sid)

        old_had_light = any(
            not doc_is_dark and s.get("sensitivity") == "light" for s in old_segments if isinstance(s, dict)
        )
        old_had_dark = doc_is_dark or any(
            s.get("sensitivity") == "dark" for s in old_segments if isinstance(s, dict)
        )
        target_had_dark = any(
            doc_is_dark or visible_by_id[sid].get("sensitivity") == "dark"
            for sid in target_seg_ids
            if sid in visible_by_id
        )

        if sensitivity == "light" and (dark_only or doc_is_dark or target_had_dark):
            raise PermissionDeniedError(
                "Cannot declassify dark segments to light via manual-slice; use mend(action='set_sensitivity').",
                code="declassify_confirmation_required",
            )

        # Build candidate new parts per target segment and run sensitivity guard
        candidate_new_parts: list[dict[str, Any]] = []
        for seg in old_segments:
            if not isinstance(seg, dict):
                continue
            sid = str(seg.get("seg_id") or "")
            if sid not in target_seg_ids:
                continue
            seg_base_sens = (
                "dark"
                if (doc_is_dark or sensitivity == "dark" or seg.get("sensitivity") == "dark")
                else "light"
            )
            for txt in slices_by_seg.get(sid, []):
                candidate_new_parts.append(
                    {
                        "seg_id": sid,
                        "content": txt,
                        "sensitivity": seg_base_sens,
                        "verbatim": bool(seg.get("verbatim", False)),
                        "playful": bool(seg.get("playful", False)),
                        "keep_longer": bool(seg.get("keep_longer", False)),
                        "allow_resurface": seg.get("allow_resurface", bool(entry["allow_resurface"])),
                    }
                )

        checked_new, auto_upgraded = service._apply_sensitivity_guard(
            doc_type=str(doc["doc_type"]),
            doc_slug=str(doc["slug"]),
            fixed_sensitivity=doc["fixed_sensitivity"],
            segments=candidate_new_parts,
        )

        # Snapshot supersessions and allow_resurface BEFORE deleting target segments' old parts
        by_seg_content, uniform_by_seg = snapshot_part_supersessions(conn, cleaned_eid)
        resurface_by_seg_content: dict[tuple[str, str], int] = {}
        seg_resurface_vals: dict[str, list[int]] = {}
        for prev_row in conn.execute(
            """
            SELECT seg_id, content, allow_resurface
            FROM parts
            WHERE entry_id = ? AND deleted_at IS NULL
            ORDER BY part_index ASC, id ASC
            """,
            (cleaned_eid,),
        ).fetchall():
            psid = str(prev_row["seg_id"])
            val = int(prev_row["allow_resurface"])
            resurface_by_seg_content[(psid, str(prev_row["content"]).strip())] = val
            seg_resurface_vals.setdefault(psid, []).append(val)

        # Determine if any light content became dark
        any_new_dark = any(p.get("sensitivity") == "dark" for p in checked_new)
        new_has_dark = 1 if (int(entry["has_dark"]) == 1 or any_new_dark) else 0
        light_became_dark = bool(auto_upgraded) or (not old_had_dark and bool(new_has_dark))

        if light_became_dark:
            old_part_ids_for_ratchet = [
                str(r["id"])
                for r in conn.execute(
                    "SELECT id FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
                    (cleaned_eid,),
                ).fetchall()
            ]
            service._ratchet_sensitivity_dark(
                conn,
                entry_id=cleaned_eid,
                affected_part_ids=old_part_ids_for_ratchet,
                now_str=now_str,
            )

        # Only delete old parts belonging to target_seg_ids; untouched & hidden segments stay intact!
        target_seg_list = sorted(target_seg_ids)
        seg_ph = ",".join("?" for _ in target_seg_list)
        old_target_part_ids = [
            str(r["id"])
            for r in conn.execute(
                f"SELECT id FROM parts WHERE entry_id = ? AND seg_id IN ({seg_ph})",
                [cleaned_eid, *target_seg_list],
            ).fetchall()
        ]
        if old_target_part_ids:
            ph = ",".join("?" for _ in old_target_part_ids)
            conn.execute(f"DELETE FROM parts_fts WHERE part_id IN ({ph})", old_target_part_ids)
            conn.execute(f"DELETE FROM part_cue_embeddings WHERE part_id IN ({ph})", old_target_part_ids)
            conn.execute(f"DELETE FROM part_embeddings WHERE part_id IN ({ph})", old_target_part_ids)
            conn.execute(
                f"DELETE FROM conflicts WHERE new_part_id IN ({ph}) OR existing_part_id IN ({ph})",
                old_target_part_ids + old_target_part_ids,
            )
            conn.execute(
                f"""
                DELETE FROM sensitivity_links
                WHERE (source_type = 'part' AND source_id IN ({ph}))
                   OR (target_type = 'part' AND target_id IN ({ph}))
                """,
                old_target_part_ids + old_target_part_ids,
            )
            conn.execute(f"DELETE FROM parts WHERE id IN ({ph})", old_target_part_ids)

        # Insert new rule_split parts for target segments, preserving flags, allow_resurface & supersessions
        entry_allow_resurface = bool(entry["allow_resurface"])
        allow_ext_dark = bool(service.config.allow_external_dark_derivation)
        has_embeddable_new_part = False

        for local_idx, part_spec in enumerate(checked_new):
            pid = f"prt_{uuid.uuid4().hex[:16]}"
            sid = str(part_spec["seg_id"])
            content_str = str(part_spec["content"])
            part_sens = str(part_spec["sensitivity"])

            exact_resurf = resurface_by_seg_content.get((sid, content_str.strip()))
            if exact_resurf is not None:
                part_allow_resurface = exact_resurf
            else:
                prev_vals = seg_resurface_vals.get(sid)
                if prev_vals and all(v == 0 for v in prev_vals):
                    part_allow_resurface = 0
                else:
                    part_allow_resurface = int(bool(part_spec.get("allow_resurface", entry_allow_resurface)))

            sup_at, sup_by, sup_reason = resolve_preserved_supersession(
                seg_id=sid,
                content=content_str,
                by_seg_content=by_seg_content,
                uniform_by_seg=uniform_by_seg,
            )

            conn.execute(
                """
                INSERT INTO parts (
                    id, entry_id, doc_id, seg_id, part_index, source, content,
                    sensitivity, is_verbatim, is_playful, keep_longer,
                    allow_resurface, cues_json,
                    superseded_at, superseded_by_part_id, supersede_reason,
                    deleted_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'rule_split', ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, ?)
                """,
                (
                    pid,
                    cleaned_eid,
                    doc["id"],
                    sid,
                    100000 + local_idx,
                    content_str,
                    part_sens,
                    int(bool(part_spec.get("verbatim", False))),
                    int(bool(part_spec.get("playful", False))),
                    int(bool(part_spec.get("keep_longer", False))),
                    part_allow_resurface,
                    sup_at,
                    sup_by,
                    sup_reason,
                    now_str,
                ),
            )
            tokens = service.build_part_fts_tokens(
                content_str,
                cues=None,
                diary_date=doc["diary_date"],
                occurred_start=entry["occurred_start"],
            )
            conn.execute(
                "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
                (pid, tokens),
            )
            if allow_ext_dark or (part_sens == "light" and not doc_is_dark):
                has_embeddable_new_part = True

        # Re-normalize part_index across all active parts of the entry in raw_segments order (0..N-1)
        seg_order = {
            str(s.get("seg_id")): idx
            for idx, s in enumerate(old_segments)
            if isinstance(s, dict) and s.get("seg_id")
        }
        all_active_parts = conn.execute(
            """
            SELECT *
            FROM parts
            WHERE entry_id = ? AND deleted_at IS NULL
            ORDER BY part_index ASC, id ASC
            """,
            (cleaned_eid,),
        ).fetchall()
        all_active_parts.sort(
            key=lambda r: (seg_order.get(str(r["seg_id"]), 999999), int(r["part_index"]), str(r["id"]))
        )
        for final_idx, prow in enumerate(all_active_parts):
            if int(prow["part_index"]) != final_idx:
                conn.execute(
                    "UPDATE parts SET part_index = ? WHERE id = ?",
                    (final_idx, prow["id"]),
                )

        # Update entry version & status WITHOUT modifying raw_segments_json / content_sha256 / entry_revisions
        new_version = cur_version + 1
        conn.execute(
            """
            UPDATE entries
            SET has_dark            = ?,
                version             = ?,
                derivation_status   = 'ready',
                derivation_attempts = 0,
                derivation_error    = NULL,
                updated_at          = ?
            WHERE id = ?
            """,
            (new_has_dark, new_version, now_str, cleaned_eid),
        )

        # Do NOT enqueue derive_entry LLM split; remove any stale pending derive job
        conn.execute(
            "DELETE FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{cleaned_eid}",),
        )

        # Enqueue backfill_embeddings if embed_provider is configured and any new part is embeddable
        embed_model_name = (
            getattr(service.embed_provider, "model_name", None)
            if service.embed_provider is not None
            else None
        )
        if (
            has_embeddable_new_part
            and service.embed_provider is not None
            and isinstance(embed_model_name, str)
            and embed_model_name.strip()
        ):
            existing_bf = conn.execute(
                "SELECT status FROM jobs WHERE dedup_key = ?",
                ("backfill_embeddings:all",),
            ).fetchone()
            if existing_bf is None or str(existing_bf["status"]) not in ("pending", "running"):
                service._enqueue_job(
                    conn,
                    job_type="backfill_embeddings",
                    dedup_key="backfill_embeddings:all",
                    payload={"batch_size": 32, "max_parts_per_job": 128},
                    priority=0,
                    now_str=now_str,
                )
            elif str(existing_bf["status"]) == "pending":
                conn.execute(
                    "UPDATE jobs SET priority = 0, next_run_at = ?, updated_at = ? WHERE dedup_key = ?",
                    (now_str, now_str, "backfill_embeddings:all"),
                )

        if doc["doc_type"] == "topic" and new_has_dark:
            service._upgrade_topic_dark_if_needed(
                conn,
                doc=doc,
                now_str=now_str,
                skip_version_bump_entry_id=cleaned_eid,
            )

        conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (now_str, doc["id"]))

        new_has_light = any(
            not doc_is_dark and str(r["sensitivity"]) == "light" for r in all_active_parts
        )
        if doc["doc_type"] == "diary" and doc["diary_date"]:
            if old_had_light and (light_became_dark or not new_has_light):
                service._reconcile_summary_zero_window(
                    conn,
                    diary_date=str(doc["diary_date"]),
                    track="light",
                    now_str=now_str,
                )
                service._mark_summary_dirty_on_write(
                    conn,
                    diary_date=str(doc["diary_date"]),
                    tracks=("full",),
                    now_str=now_str,
                )
            else:
                tracks: tuple[str, ...] = ("light", "full") if (new_has_light or old_had_light) else ("full",)
                service._mark_summary_dirty_on_write(
                    conn,
                    diary_date=str(doc["diary_date"]),
                    tracks=tracks,
                    now_str=now_str,
                )

        # Fetch updated visible parts in final part_index order
        final_rows = conn.execute(
            """
            SELECT *
            FROM parts
            WHERE entry_id = ? AND deleted_at IS NULL
            ORDER BY part_index ASC, id ASC
            """,
            (cleaned_eid,),
        ).fetchall()
        created_parts: list[dict[str, Any]] = []
        for prow in final_rows:
            pdict = _serialize_dashboard_part(prow)
            if doc_is_dark:
                pdict["sensitivity"] = "dark"
            if not include_dark:
                if pdict["sensitivity"] == "light":
                    created_parts.append(pdict)
            elif dark_only:
                if pdict["sensitivity"] == "dark":
                    created_parts.append(pdict)
            else:
                created_parts.append(pdict)

    if doc["doc_type"] == "boot" and doc["fixed_sensitivity"] == "light":
        service.sync_light_boot_tokenizer()

    return {
        "entry_id": cleaned_eid,
        "version": new_version,
        "parts": created_parts,
        "auto_upgraded_segments": auto_upgraded,
    }


def dashboard_reslice_entry(
    service: RosemaryService,
    *,
    entry_id: str,
    include_dark: bool = False,
) -> dict[str, Any]:
    cleaned_eid = entry_id.strip() if isinstance(entry_id, str) else ""
    if not cleaned_eid:
        raise ValidationError("entry_id is required", code="missing_entry_id")

    _, now_str = service._resolve_now(None)
    with service.db.write_tx() as conn:
        entry, doc = service._find_entry_with_doc(conn, cleaned_eid)
        if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")
        service._check_entry_dark_visibility(entry, doc, include_dark=include_dark, entry_id=cleaned_eid)

        conn.execute(
            """
            UPDATE entries
            SET derivation_status   = 'pending',
                derivation_attempts = 0,
                derivation_error    = NULL,
                updated_at          = ?
            WHERE id = ?
            """,
            (now_str, cleaned_eid),
        )
        service._enqueue_job(
            conn,
            job_type="derive_entry",
            dedup_key=f"derive_entry:{cleaned_eid}",
            payload={
                "entry_id": cleaned_eid,
                "expected_version": int(entry["version"]),
                "skip_conflict_check": False,
            },
            priority=1,
            now_str=now_str,
        )

    return {
        "ok": True,
        "entry_id": cleaned_eid,
        "derivation_status": "pending",
    }


# ---------------------------------------------------------------------------
# 8. Topic Buckets & Doc Metadata Patch
# ---------------------------------------------------------------------------


def dashboard_list_buckets(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    dark_only: bool = False,
    include_archived: bool = False,
    category: str | None = None,
) -> dict[str, Any]:
    if not include_dark and dark_only:
        return {"buckets": [], "total": 0}

    clauses = ["doc_type = 'topic'", "deleted_at IS NULL"]
    params: list[Any] = []

    if not include_archived:
        clauses.append("status = 'active'")
    if category is not None and category.strip():
        clauses.append("COALESCE(category, 'code') = ?")
        params.append(category.strip().lower())
    if not include_dark:
        clauses.append("COALESCE(fixed_sensitivity, 'light') = 'light'")
    elif dark_only:
        clauses.append("fixed_sensitivity = 'dark'")

    where_sql = " AND ".join(clauses)
    part_sens_clause = ""
    if not include_dark:
        part_sens_clause = "AND sensitivity = 'light'"

    link_vis_clause = ""
    if not include_dark:
        link_vis_clause = (
            "AND EXISTS (SELECT 1 FROM parts lp WHERE lp.entry_id = e.id AND lp.deleted_at IS NULL AND lp.sensitivity = 'light')"
        )
    elif dark_only:
        link_vis_clause = (
            "AND EXISTS (SELECT 1 FROM parts lp WHERE lp.entry_id = e.id AND lp.deleted_at IS NULL AND lp.sensitivity = 'dark')"
        )

    with service.db.read_conn() as conn:
        docs = conn.execute(
            f"""
            SELECT *
            FROM documents
            WHERE {where_sql}
            ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END ASC, updated_at DESC, slug ASC
            """,
            params,
        ).fetchall()

        buckets: list[dict[str, Any]] = []
        for doc in docs:
            did = str(doc["id"])
            entry_rows = conn.execute(
                "SELECT id, raw_segments_json FROM entries WHERE doc_id = ? AND deleted_at IS NULL",
                (did,),
            ).fetchall()
            if not include_dark:
                entry_count = sum(
                    1
                    for er in entry_rows
                    if any(
                        isinstance(s, dict) and s.get("sensitivity") == "light"
                        for s in _parse_json_list(er["raw_segments_json"])
                    )
                )
            else:
                entry_count = len(entry_rows)

            part_count = int(
                conn.execute(
                    f"""
                    SELECT COUNT(p.id) AS cnt
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    WHERE p.doc_id = ?
                      AND p.deleted_at IS NULL
                      AND e.deleted_at IS NULL
                      {part_sens_clause}
                    """,
                    (did,),
                ).fetchone()["cnt"]
            )

            linked_days_count = int(
                conn.execute(
                    f"""
                    SELECT COUNT(DISTINCT COALESCE(dd.diary_date, substr(e.occurred_start, 1, 10))) AS cnt
                    FROM topic_entry_links l
                    JOIN entries e ON e.id = l.entry_id
                    JOIN documents dd ON dd.id = e.doc_id
                    WHERE l.topic_doc_id = ?
                      AND e.deleted_at IS NULL
                      AND dd.deleted_at IS NULL
                      {link_vis_clause}
                    """,
                    (did,),
                ).fetchone()["cnt"]
            )

            buckets.append(
                {
                    "doc_id": did,
                    "slug": str(doc["slug"]),
                    "title": str(doc["title"]),
                    "category": str(doc["category"] or "code"),
                    "summary_hint": doc["summary_hint"],
                    "sensitivity": str(doc["fixed_sensitivity"] or "light"),
                    "status": str(doc["status"]),
                    "updated_at": str(doc["updated_at"]),
                    "entry_count": entry_count,
                    "part_count": part_count,
                    "linked_days_count": linked_days_count,
                }
            )

    return {"buckets": buckets, "total": len(buckets)}


def dashboard_get_bucket(
    service: RosemaryService,
    *,
    doc_id: str,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    if not include_dark and dark_only:
        raise NotFoundError(f"Topic bucket not found: {doc_id}", code="doc_not_found")

    with service.db.read_conn() as conn:
        doc = service._find_doc(conn, doc_id.strip())
        if doc is None or doc["deleted_at"] is not None or doc["doc_type"] != "topic":
            raise NotFoundError(f"Topic bucket not found: {doc_id}", code="doc_not_found")

        doc_sens = str(doc["fixed_sensitivity"] or "light")
        if not include_dark and doc_sens == "dark":
            raise NotFoundError(f"Topic bucket not found: {doc_id}", code="doc_not_found")
        if include_dark and dark_only and doc_sens != "dark":
            raise NotFoundError(f"Topic bucket not found: {doc_id}", code="doc_not_found")

        part_sens_clause = "AND sensitivity = 'light'" if not include_dark else ""
        entry_rows = conn.execute(
            """
            SELECT *
            FROM entries
            WHERE doc_id = ? AND deleted_at IS NULL
            ORDER BY seq ASC, id ASC
            """,
            (doc["id"],),
        ).fetchall()

        entries_out: list[dict[str, Any]] = []
        for erow in entry_rows:
            raw_segments = _parse_json_list(erow["raw_segments_json"])
            visible_segments = (
                [s for s in raw_segments if isinstance(s, dict) and s.get("sensitivity") == "light"]
                if not include_dark
                else [
                    ({**s, "sensitivity": "dark"} if doc_sens == "dark" else s)
                    for s in raw_segments
                    if isinstance(s, dict)
                ]
            )
            part_rows = conn.execute(
                f"""
                SELECT *
                FROM parts
                WHERE entry_id = ? AND deleted_at IS NULL
                  {part_sens_clause}
                ORDER BY part_index ASC, id ASC
                """,
                (erow["id"],),
            ).fetchall()
            if not visible_segments and not part_rows:
                continue

            has_history, prev_version = _entry_revision_info(
                conn, str(erow["id"]), int(erow["version"])
            )
            serialized_parts = []
            for p in part_rows:
                pdict = _serialize_dashboard_part(p)
                if doc_sens == "dark":
                    pdict["sensitivity"] = "dark"
                serialized_parts.append(pdict)
            entries_out.append(
                {
                    "entry_id": str(erow["id"]),
                    "doc_id": str(erow["doc_id"]),
                    "seq": int(erow["seq"]),
                    "version": int(erow["version"]),
                    "has_history": has_history,
                    "prev_version": prev_version,
                    "occurred_start": str(erow["occurred_start"]),
                    "recorded_tz": str(erow["recorded_tz"]),
                    "created_at": str(erow["created_at"]),
                    "author": str(erow["author"]),
                    "derivation_status": str(erow["derivation_status"]),
                    "allow_resurface": bool(erow["allow_resurface"]),
                    "has_dark": (doc_sens == "dark" or bool(erow["has_dark"])) if include_dark else False,
                    "raw_segments": visible_segments,
                    "parts": serialized_parts,
                }
            )

        # Linked diary entries (strictly filtered by include_dark / dark_only)
        link_rows = conn.execute(
            """
            SELECT e.id AS entry_id, e.occurred_start, dd.diary_date
            FROM topic_entry_links l
            JOIN entries e ON e.id = l.entry_id
            JOIN documents dd ON dd.id = e.doc_id
            WHERE l.topic_doc_id = ?
              AND e.deleted_at IS NULL
              AND dd.deleted_at IS NULL
            ORDER BY COALESCE(dd.diary_date, substr(e.occurred_start, 1, 10)) DESC,
                     e.occurred_start DESC
            """,
            (doc["id"],),
        ).fetchall()

        linked_part_clause = ""
        if not include_dark:
            linked_part_clause = "AND sensitivity = 'light'"
        elif dark_only:
            linked_part_clause = "AND sensitivity = 'dark'"

        linked_days: list[dict[str, Any]] = []
        for lr in link_rows:
            first_part = conn.execute(
                f"""
                SELECT id, content, sensitivity
                FROM parts
                WHERE entry_id = ? AND deleted_at IS NULL
                  {linked_part_clause}
                ORDER BY part_index ASC, id ASC
                LIMIT 1
                """,
                (lr["entry_id"],),
            ).fetchone()
            if first_part is None:
                continue
            ddate = lr["diary_date"] or str(lr["occurred_start"])[:10]
            linked_days.append(
                {
                    "diary_date": str(ddate),
                    "entry_id": str(lr["entry_id"]),
                    "first_part_id": str(first_part["id"]),
                    "preview": _compact(first_part["content"], 100),
                    "sensitivity": str(first_part["sensitivity"]),
                }
            )

        doc_payload = {
            "doc_id": str(doc["id"]),
            "slug": str(doc["slug"]),
            "title": str(doc["title"]),
            "category": str(doc["category"] or "code"),
            "summary_hint": doc["summary_hint"],
            "sensitivity": doc_sens,
            "status": str(doc["status"]),
            "updated_at": str(doc["updated_at"]),
            "created_at": str(doc["created_at"]),
            "entry_count": len(entries_out),
            "linked_days_count": len({x["diary_date"] for x in linked_days}),
        }

    return {
        "doc": doc_payload,
        "entries": entries_out,
        "linked_days": linked_days,
    }


def dashboard_patch_doc(
    service: RosemaryService,
    *,
    doc_id: str,
    title: Any = UNSET,
    category: Any = UNSET,
    summary_hint: Any = UNSET,
    include_dark: bool = False,
) -> dict[str, Any]:
    _, now_str = service._resolve_now(None)
    with service.db.write_tx() as conn:
        doc = service._find_doc(conn, doc_id.strip())
        if doc is None or doc["deleted_at"] is not None:
            raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")
        if not include_dark and doc["fixed_sensitivity"] == "dark":
            raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")

        doc_type = str(doc["doc_type"])
        if doc_type == "diary":
            raise ValidationError(
                "Diary document metadata cannot be patched via this endpoint.",
                code="invalid_doc_type",
            )
        if doc_type == "boot":
            if str(doc["slug"]) in CORE_BOOT_SLUGS:
                raise PermissionDeniedError(
                    f"Core boot document '{doc['slug']}' metadata cannot be modified.",
                    code="core_boot_protected",
                )
            if category is not UNSET or summary_hint is not UNSET:
                raise ValidationError(
                    "Only 'title' can be updated on custom boot documents.",
                    code="invalid_boot_patch",
                )

        new_title = str(doc["title"])
        new_category = doc["category"]
        new_summary_hint = doc["summary_hint"]

        if title is not UNSET:
            if not isinstance(title, str) or not title.strip():
                raise ValidationError("title must be a non-empty string", code="invalid_title")
            new_title = title.strip()

        if category is not UNSET:
            new_category = service._normalize_category(category)

        if summary_hint is not UNSET:
            if summary_hint is None:
                new_summary_hint = None
            elif isinstance(summary_hint, str):
                new_summary_hint = summary_hint.strip() or None
            else:
                raise ValidationError("summary_hint must be a string or null", code="invalid_summary_hint")

        conn.execute(
            """
            UPDATE documents
            SET title = ?, category = ?, summary_hint = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_title, new_category, new_summary_hint, now_str, doc["id"]),
        )
        updated = conn.execute("SELECT * FROM documents WHERE id = ?", (doc["id"],)).fetchone()
        assert updated is not None
        return service._serialize_doc(updated)


# ---------------------------------------------------------------------------
# 9. People Network (boot:people + boot:intimate)
# ---------------------------------------------------------------------------


def _stable_person_id(source_slug: str, name: str, used: set[str]) -> str:
    base = f"ppl_{hashlib.sha256(f'{source_slug}:{name}'.encode('utf-8')).hexdigest()[:12]}"
    if base not in used:
        return base
    suffix = 2
    while f"{base}_{suffix}" in used:
        suffix += 1
    return f"{base}_{suffix}"


def _normalize_person_peers(
    peers: list[dict[str, Any]] | None,
    *,
    self_id: str | None = None,
    allowed_target_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    if not isinstance(peers, list):
        return []
    result: list[dict[str, str]] = []
    index_by_to: dict[str, int] = {}
    for item in peers:
        if not isinstance(item, dict):
            continue
        to_id = str(item.get("to") or "").strip()
        if not to_id:
            continue
        if self_id and to_id == self_id:
            continue
        if allowed_target_ids is not None and to_id not in allowed_target_ids:
            continue
        raw_label = str(item.get("label") or "")
        label = " ".join(raw_label.replace("[", "").replace("]", "").replace("|", "").split()).strip()[:32]
        if to_id in index_by_to:
            prev_idx = index_by_to[to_id]
            if not result[prev_idx]["label"] and label:
                result[prev_idx]["label"] = label
            continue
        index_by_to[to_id] = len(result)
        result.append({"to": to_id, "label": label})
    return result


def _format_peer_suffix(
    peers: list[dict[str, Any]] | None,
    id_to_name: dict[str, str] | None,
) -> str:
    if not peers or not id_to_name:
        return ""
    parts: list[str] = []
    for pr in peers:
        if not isinstance(pr, dict):
            continue
        to_id = str(pr.get("to") or "").strip()
        target_name = str(id_to_name.get(to_id) or "").strip()
        if not target_name:
            continue
        label = str(pr.get("label") or "").strip()
        parts.append(f"{target_name}·{label}" if label else target_name)
    if not parts:
        return ""
    return f" [关联: {', '.join(parts)}]"


def _format_person_line(
    *,
    circle: str,
    name: str,
    relation: str,
    note: str,
    triggers: list[str],
    peers: list[dict[str, Any]] | None = None,
    id_to_name: dict[str, str] | None = None,
) -> str:
    rel_part = f"（{relation}）" if relation else ""
    note_part = f"：{note}" if note else ""
    peer_part = _format_peer_suffix(peers, id_to_name)
    trig_part = ", ".join(triggers)
    return f"- [{circle}] {name}{rel_part}{note_part}{peer_part} | 触发词: {trig_part}"


def _normalize_person_triggers(triggers: list[str] | None, fallback_name: str) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in triggers or []:
        if not isinstance(raw, str):
            continue
        for piece in _TRIGGER_SPLIT_RE.split(raw):
            cleaned = piece.strip()
            if not cleaned:
                continue
            folded = cleaned.casefold()
            if folded not in seen:
                seen.add(folded)
                result.append(cleaned)
    if not result:
        result.append(fallback_name)
    return result


def _parse_inline_peer_specs(raw_peers: str) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for token in _PERSON_PEER_SPLIT_RE.split(raw_peers or ""):
        item = token.strip()
        if not item:
            continue
        target_name = ""
        label = ""
        if "·" in item:
            left, right = item.split("·", 1)
            target_name, label = left.strip(), right.strip()
        else:
            m_paren = _PERSON_PEER_PAREN_RE.match(item)
            if m_paren is not None:
                target_name = m_paren.group("name").strip()
                label = m_paren.group("label").strip()
            elif ":" in item or "：" in item:
                sep = "：" if "：" in item else ":"
                left, right = item.split(sep, 1)
                target_name, label = left.strip(), right.strip()
            else:
                target_name = item
        if not target_name:
            continue
        folded = target_name.casefold()
        if folded in seen_names:
            continue
        seen_names.add(folded)
        specs.append({"name": target_name, "label": label[:32]})
    return specs


def _parse_person_from_line(
    line: str,
    *,
    is_intimate: bool,
    known_meta_names: set[str],
) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped or "触发词" not in stripped:
        return None
    m = _PREF_LINE_RE.match(stripped)
    if m is None:
        return None

    cat_raw = (m.group(1) or m.group(2) or "").strip()
    desc = m.group(3).strip().rstrip("|｜").strip()
    inline_peers: list[dict[str, str]] = []
    m_peers = _PERSON_PEER_SUFFIX_RE.search(desc)
    if m_peers is not None:
        inline_peers = _parse_inline_peer_specs(m_peers.group("peers") or "")
        desc = desc[: m_peers.start()].strip()
    triggers_raw = m.group(4).strip()
    if not desc or not triggers_raw:
        return None

    triggers: list[str] = []
    seen: set[str] = set()
    for piece in _TRIGGER_SPLIT_RE.split(triggers_raw):
        cleaned = piece.strip()
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            triggers.append(cleaned)
    if not triggers:
        return None

    m_rel = _PERSON_DESC_WITH_REL_RE.match(desc)
    if m_rel is not None:
        name = m_rel.group("name").strip()
        relation = m_rel.group("rel").strip()
        note = (m_rel.group("note") or "").strip()
        has_rel_syntax = True
    else:
        m_no = _PERSON_DESC_NO_REL_RE.match(desc)
        if m_no is None:
            return None
        name = m_no.group("name").strip()
        relation = ""
        note = (m_no.group("note") or "").strip()
        has_rel_syntax = False

    if not name:
        return None

    if is_intimate:
        if cat_raw in _INTIMATE_PREFERENCE_CATEGORIES:
            return None
        if not (cat_raw == "人物" or name in known_meta_names or bool(inline_peers)):
            return None

    circle = cat_raw or ("人物" if is_intimate else "朋友")
    return {
        "name": name,
        "relation": relation,
        "circle": circle,
        "note": note,
        "triggers": triggers,
        "inline_peers": inline_peers,
    }


def _compute_deterministic_coords(idx: int, total: int, person_id: str) -> tuple[float, float]:
    n = max(total, 1)
    angle = (2.0 * math.pi * idx / n) - (math.pi / 2.0)
    # Slight deterministic radius jitter based on id hash; keep >= 32 so center-to-node
    # relation pills stay well clear of the center node avatar ring on desktop & mobile.
    h = int(hashlib.sha256(person_id.encode("utf-8")).hexdigest()[:4], 16)
    radius = 32.0 + (h % 4)  # 32..35 -> stays comfortably inside [15..85]
    x = round(max(15.0, min(85.0, 50.0 + radius * math.cos(angle))), 1)
    y = round(max(15.0, min(85.0, 50.0 + radius * math.sin(angle))), 1)
    return x, y


def _load_people_records(
    conn: sqlite3.Connection,
    *,
    include_dark: bool,
    dark_only: bool = False,
) -> list[dict[str, Any]]:
    """Load parsed people records along with source entry/segment/line pointers."""
    if not include_dark and dark_only:
        return []

    target_slugs: list[tuple[str, str]] = []
    if not dark_only:
        target_slugs.append(("boot:people", "light"))
    if include_dark:
        target_slugs.append(("boot:intimate", "dark"))

    records: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for slug, sens in target_slugs:
        row = conn.execute(
            """
            SELECT e.id AS entry_id, e.version, e.raw_segments_json, e.meta_json
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'boot'
              AND d.slug = ?
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
            ORDER BY e.seq DESC
            LIMIT 1
            """,
            (slug,),
        ).fetchone()
        if row is None:
            continue

        meta = _parse_json_dict(row["meta_json"])
        people_meta = meta.get("people_meta") if isinstance(meta.get("people_meta"), dict) else {}
        known_meta_names = {
            str(v.get("name")).strip()
            for v in people_meta.values()
            if isinstance(v, dict) and v.get("name")
        }

        segments = _parse_json_list(row["raw_segments_json"])
        for seg_idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                continue
            if not include_dark and seg.get("sensitivity") != "light":
                continue
            content = str(seg.get("content") or "")
            lines = content.splitlines()
            for line_idx, line in enumerate(lines):
                parsed = _parse_person_from_line(
                    line,
                    is_intimate=(slug == "boot:intimate"),
                    known_meta_names=known_meta_names,
                )
                if parsed is None:
                    continue

                # Match existing person_id from people_meta by name if not yet claimed
                pid: str | None = None
                for k, v in people_meta.items():
                    if k not in used_ids and isinstance(v, dict) and str(v.get("name") or "").strip() == parsed["name"]:
                        pid = str(k)
                        break
                if pid is None:
                    pid = _stable_person_id(slug, parsed["name"], used_ids)
                used_ids.add(pid)

                pmeta = people_meta.get(pid) if isinstance(people_meta.get(pid), dict) else {}
                peers = pmeta.get("peers") if isinstance(pmeta.get("peers"), list) else []
                saved_x = pmeta.get("x")
                saved_y = pmeta.get("y")

                records.append(
                    {
                        "id": pid,
                        "name": parsed["name"],
                        "relation": parsed["relation"],
                        "circle": parsed["circle"],
                        "note": parsed["note"],
                        "triggers": parsed["triggers"],
                        "sensitivity": sens,
                        "source_slug": slug,
                        "peers": list(peers),
                        "_inline_peers": list(parsed.get("inline_peers") or []),
                        "x": float(saved_x) if isinstance(saved_x, (int, float)) else None,
                        "y": float(saved_y) if isinstance(saved_y, (int, float)) else None,
                        "_entry_id": str(row["entry_id"]),
                        "_version": int(row["version"]),
                        "_seg_idx": seg_idx,
                        "_line_idx": line_idx,
                    }
                )

    # Resolve inline `[关联: 名字·关系]` specs written directly via MCP ink/mend
    # while preserving strict light/dark isolation (light records only resolve light targets).
    light_name_to_id: dict[str, str] = {}
    all_name_to_id: dict[str, str] = {}
    for rec in records:
        folded_name = str(rec["name"]).strip().casefold()
        if not folded_name:
            continue
        if folded_name not in all_name_to_id:
            all_name_to_id[folded_name] = rec["id"]
        if rec["sensitivity"] == "light" and folded_name not in light_name_to_id:
            light_name_to_id[folded_name] = rec["id"]

    for rec in records:
        inline_specs = rec.get("_inline_peers") or []
        if not inline_specs:
            continue
        name_map = light_name_to_id if rec["sensitivity"] == "light" else all_name_to_id
        merged_peers: list[dict[str, Any]] = list(rec["peers"])
        for spec in inline_specs:
            target_id = name_map.get(str(spec.get("name") or "").strip().casefold())
            if not target_id or target_id == rec["id"]:
                continue
            merged_peers.append({"to": target_id, "label": str(spec.get("label") or "").strip()})
        rec["peers"] = _normalize_person_peers(merged_peers, self_id=rec["id"])

    total = len(records)
    for idx, rec in enumerate(records):
        if rec["x"] is None or rec["y"] is None:
            dx, dy = _compute_deterministic_coords(idx, total, rec["id"])
            if rec["x"] is None:
                rec["x"] = dx
            if rec["y"] is None:
                rec["y"] = dy

    return records


def _public_person(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": rec["id"],
        "name": rec["name"],
        "relation": rec["relation"],
        "circle": rec["circle"],
        "note": rec["note"],
        "triggers": list(rec["triggers"]),
        "sensitivity": rec["sensitivity"],
        "source_slug": rec["source_slug"],
        "peers": list(rec["peers"]),
        "x": rec["x"],
        "y": rec["y"],
    }


def dashboard_list_people(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    with service.db.read_conn() as conn:
        all_visible_records = _load_people_records(conn, include_dark=include_dark, dark_only=False)
        records = (
            [r for r in all_visible_records if r["sensitivity"] == "dark"]
            if dark_only
            else all_visible_records
        )
    allowed_light_ids = {r["id"] for r in all_visible_records if r["sensitivity"] == "light"}
    allowed_all_ids = {r["id"] for r in all_visible_records}
    people: list[dict[str, Any]] = []
    for r in records:
        pub = _public_person(r)
        allowed = allowed_light_ids if pub["sensitivity"] == "light" else allowed_all_ids
        pub["peers"] = _normalize_person_peers(
            pub["peers"],
            self_id=pub["id"],
            allowed_target_ids=allowed,
        )
        people.append(pub)
    circles = sorted({p["circle"] for p in people if p["circle"]})
    return {"people": people, "circles": circles}


def _merge_entry_people_meta(
    service: RosemaryService,
    entry_id: str,
    updater: Callable[[dict[str, Any]], None],
) -> None:
    """Re-read latest meta_json inside write_tx and merge people_meta safely."""
    _, now_str = service._resolve_now(None)
    with service.db.write_tx() as conn:
        row = conn.execute(
            "SELECT meta_json FROM entries WHERE id = ?",
            (entry_id,),
        ).fetchone()
        if row is None:
            return
        meta = _parse_json_dict(row["meta_json"])
        pm = meta.get("people_meta") if isinstance(meta.get("people_meta"), dict) else {}
        pm_copy = dict(pm)
        updater(pm_copy)
        meta["people_meta"] = pm_copy
        conn.execute(
            "UPDATE entries SET meta_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(meta, ensure_ascii=False), now_str, entry_id),
        )


def dashboard_create_person(
    service: RosemaryService,
    *,
    name: str,
    relation: str = "",
    circle: str | None = None,
    note: str = "",
    triggers: list[str] | None = None,
    sensitivity: str = "light",
    peers: list[dict[str, Any]] | None = None,
    include_dark: bool = False,
) -> dict[str, Any]:
    clean_name = name.strip() if isinstance(name, str) else ""
    if not clean_name:
        raise ValidationError("name is required", code="invalid_name")
    if sensitivity not in ("light", "dark"):
        raise ValidationError("sensitivity must be 'light' or 'dark'", code="invalid_sensitivity")
    if sensitivity == "dark" and not include_dark:
        raise PermissionDeniedError(
            "include_dark=True is required to create dark people.",
            code="dark_access_required",
        )

    clean_rel = relation.strip() if isinstance(relation, str) else ""
    clean_note = note.strip() if isinstance(note, str) else ""
    default_circle = "人物" if sensitivity == "dark" else "朋友"
    clean_circle = (circle.strip() if isinstance(circle, str) and circle.strip() else default_circle)
    norm_triggers = _normalize_person_triggers(triggers, clean_name)

    target_slug = "boot:intimate" if sensitivity == "dark" else "boot:people"

    with service.db.read_conn() as conn:
        existing_row = conn.execute(
            """
            SELECT e.id, e.version, e.raw_segments_json, e.meta_json
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'boot'
              AND d.slug = ?
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
            ORDER BY e.seq DESC
            LIMIT 1
            """,
            (target_slug,),
        ).fetchone()
        existing_records = _load_people_records(conn, include_dark=True, dark_only=(sensitivity == "dark"))
        peer_scope_records = _load_people_records(
            conn,
            include_dark=(sensitivity == "dark"),
            dark_only=False,
        )

    used_ids = {r["id"] for r in existing_records}
    person_id = _stable_person_id(target_slug, clean_name, used_ids)
    allowed_peer_ids = {r["id"] for r in peer_scope_records}
    id_to_name = {r["id"]: r["name"] for r in peer_scope_records}
    norm_peers = _normalize_person_peers(
        peers,
        self_id=person_id,
        allowed_target_ids=allowed_peer_ids,
    )
    line = _format_person_line(
        circle=clean_circle,
        name=clean_name,
        relation=clean_rel,
        note=clean_note,
        triggers=norm_triggers,
        peers=norm_peers,
        id_to_name=id_to_name,
    )
    dx, dy = _compute_deterministic_coords(len(existing_records), len(existing_records) + 1, person_id)
    person_meta_entry = {
        "name": clean_name,
        "peers": norm_peers,
        "x": dx,
        "y": dy,
    }

    if existing_row is None:
        ink_kwargs: dict[str, Any] = {
            "target_type": "boot",
            "target_id": target_slug,
            "segments": [{"seg_id": "seg_1", "content": line, "sensitivity": sensitivity}],
            "fixed_sensitivity": sensitivity,
            "meta": {"people_meta": {person_id: person_meta_entry}},
        }
        if target_slug == "boot:people":
            ink_kwargs["boot_profiles"] = []
        service.ink(**ink_kwargs)
    else:
        segments = _parse_json_list(existing_row["raw_segments_json"])
        if not segments:
            segments = [{"seg_id": "seg_1", "content": line, "sensitivity": sensitivity}]
        else:
            existing_content = str(segments[0].get("content") or "").rstrip()
            segments[0] = {
                **segments[0],
                "content": f"{existing_content}\n{line}" if existing_content else line,
            }
        service.mend(
            action="edit_entry",
            entry_id=str(existing_row["id"]),
            expected_version=int(existing_row["version"]),
            segments=segments,
            include_dark=(sensitivity == "dark"),
            reason="dashboard_people_add",
        )
        _merge_entry_people_meta(
            service,
            str(existing_row["id"]),
            lambda pm: pm.__setitem__(person_id, person_meta_entry),
        )

    clear_preference_notes_cache()
    if sensitivity == "light":
        service.sync_light_boot_tokenizer()

    return {
        "id": person_id,
        "name": clean_name,
        "relation": clean_rel,
        "circle": clean_circle,
        "note": clean_note,
        "triggers": norm_triggers,
        "sensitivity": sensitivity,
        "source_slug": target_slug,
        "peers": norm_peers,
        "x": dx,
        "y": dy,
    }


def dashboard_update_person(
    service: RosemaryService,
    *,
    person_id: str,
    name: Any = UNSET,
    relation: Any = UNSET,
    circle: Any = UNSET,
    note: Any = UNSET,
    triggers: Any = UNSET,
    peers: Any = UNSET,
    x: Any = UNSET,
    y: Any = UNSET,
    include_dark: bool = False,
) -> dict[str, Any]:
    with service.db.read_conn() as conn:
        records = _load_people_records(conn, include_dark=include_dark, dark_only=False)
        target = next((r for r in records if r["id"] == person_id), None)
        if target is None:
            raise NotFoundError(f"Person not found: {person_id}", code="person_not_found")

        entry_row = conn.execute(
            "SELECT id, version, raw_segments_json, meta_json FROM entries WHERE id = ?",
            (target["_entry_id"],),
        ).fetchone()
        if entry_row is None:
            raise NotFoundError(f"Person not found: {person_id}", code="person_not_found")

    new_name = target["name"] if name is UNSET else (name.strip() if isinstance(name, str) else "")
    if not new_name:
        raise ValidationError("name must be a non-empty string", code="invalid_name")
    new_rel = target["relation"] if relation is UNSET else (relation.strip() if isinstance(relation, str) else "")
    new_circle = (
        target["circle"]
        if circle is UNSET
        else (circle.strip() if isinstance(circle, str) and circle.strip() else target["circle"])
    )
    new_note = target["note"] if note is UNSET else (note.strip() if isinstance(note, str) else "")
    new_triggers = (
        list(target["triggers"])
        if triggers is UNSET
        else _normalize_person_triggers(triggers, new_name)
    )
    allowed_peer_records = (
        [r for r in records if r["sensitivity"] == "light"]
        if target["sensitivity"] == "light"
        else records
    )
    allowed_peer_ids = {r["id"] for r in allowed_peer_records}
    id_to_name = {r["id"]: r["name"] for r in allowed_peer_records}
    raw_peers = target["peers"] if peers is UNSET else peers
    new_peers = _normalize_person_peers(
        raw_peers if isinstance(raw_peers, list) else [],
        self_id=person_id,
        allowed_target_ids=allowed_peer_ids,
    )
    new_x = target["x"] if x is UNSET or x is None else float(x)
    new_y = target["y"] if y is UNSET or y is None else float(y)

    new_line = _format_person_line(
        circle=new_circle,
        name=new_name,
        relation=new_rel,
        note=new_note,
        triggers=new_triggers,
        peers=new_peers,
        id_to_name=id_to_name,
    )

    segments = _parse_json_list(entry_row["raw_segments_json"])
    seg_idx = target["_seg_idx"]
    line_idx = target["_line_idx"]
    lines = str(segments[seg_idx].get("content") or "").splitlines()
    lines[line_idx] = new_line
    segments[seg_idx] = {**segments[seg_idx], "content": "\n".join(lines)}

    service.mend(
        action="edit_entry",
        entry_id=str(entry_row["id"]),
        expected_version=int(entry_row["version"]),
        segments=segments,
        include_dark=(target["sensitivity"] == "dark"),
        reason="dashboard_people_edit",
    )

    updated_meta_entry = {
        "name": new_name,
        "peers": new_peers,
        "x": new_x,
        "y": new_y,
    }
    _merge_entry_people_meta(
        service,
        str(entry_row["id"]),
        lambda pm: pm.__setitem__(person_id, updated_meta_entry),
    )

    clear_preference_notes_cache()
    if target["sensitivity"] == "light":
        service.sync_light_boot_tokenizer()

    return {
        "id": person_id,
        "name": new_name,
        "relation": new_rel,
        "circle": new_circle,
        "note": new_note,
        "triggers": new_triggers,
        "sensitivity": target["sensitivity"],
        "source_slug": target["source_slug"],
        "peers": new_peers,
        "x": new_x,
        "y": new_y,
    }


def dashboard_delete_person(
    service: RosemaryService,
    *,
    person_id: str,
    include_dark: bool = False,
) -> dict[str, Any]:
    with service.db.read_conn() as conn:
        records = _load_people_records(conn, include_dark=include_dark, dark_only=False)
        target = next((r for r in records if r["id"] == person_id), None)
        if target is None:
            raise NotFoundError(f"Person not found: {person_id}", code="person_not_found")

        entry_row = conn.execute(
            "SELECT id, version, raw_segments_json, meta_json FROM entries WHERE id = ?",
            (target["_entry_id"],),
        ).fetchone()
        if entry_row is None:
            raise NotFoundError(f"Person not found: {person_id}", code="person_not_found")

    segments = _parse_json_list(entry_row["raw_segments_json"])
    seg_idx = target["_seg_idx"]
    line_idx = target["_line_idx"]
    lines = str(segments[seg_idx].get("content") or "").splitlines()
    del lines[line_idx]
    remaining = "\n".join(lines).strip()
    if not remaining:
        remaining = "# 私密与亲密偏好" if target["source_slug"] == "boot:intimate" else "# 重要人物便签"
    segments[seg_idx] = {**segments[seg_idx], "content": remaining}

    service.mend(
        action="edit_entry",
        entry_id=str(entry_row["id"]),
        expected_version=int(entry_row["version"]),
        segments=segments,
        include_dark=(target["sensitivity"] == "dark"),
        reason="dashboard_people_delete",
    )

    _merge_entry_people_meta(
        service,
        str(entry_row["id"]),
        lambda pm: pm.pop(person_id, None),
    )

    # Clean up dangling peer references pointing to the deleted person
    light_touched = target["sensitivity"] == "light"
    with service.db.read_conn() as conn:
        remaining_records = _load_people_records(conn, include_dark=include_dark, dark_only=False)
    affected_by_entry: dict[str, list[dict[str, Any]]] = {}
    for rec in remaining_records:
        if any(isinstance(pr, dict) and str(pr.get("to") or "").strip() == person_id for pr in rec["peers"]):
            affected_by_entry.setdefault(rec["_entry_id"], []).append(rec)

    if affected_by_entry:
        light_id_to_name = {r["id"]: r["name"] for r in remaining_records if r["sensitivity"] == "light"}
        all_id_to_name = {r["id"]: r["name"] for r in remaining_records}
        for aff_entry_id, aff_recs in affected_by_entry.items():
            with service.db.read_conn() as conn:
                aff_row = conn.execute(
                    "SELECT id, version, raw_segments_json, meta_json FROM entries WHERE id = ?",
                    (aff_entry_id,),
                ).fetchone()
            if aff_row is None:
                continue
            aff_segments = _parse_json_list(aff_row["raw_segments_json"])
            aff_pm_updates: dict[str, dict[str, Any]] = {}
            aff_is_dark = any(r["sensitivity"] == "dark" for r in aff_recs)
            if not aff_is_dark:
                light_touched = True

            for rec in aff_recs:
                allowed_map = light_id_to_name if rec["sensitivity"] == "light" else all_id_to_name
                cleaned_peers = _normalize_person_peers(
                    [pr for pr in rec["peers"] if isinstance(pr, dict) and str(pr.get("to") or "").strip() != person_id],
                    self_id=rec["id"],
                    allowed_target_ids=set(allowed_map.keys()),
                )
                s_idx = rec["_seg_idx"]
                l_idx = rec["_line_idx"]
                if 0 <= s_idx < len(aff_segments):
                    s_lines = str(aff_segments[s_idx].get("content") or "").splitlines()
                    if 0 <= l_idx < len(s_lines):
                        s_lines[l_idx] = _format_person_line(
                            circle=rec["circle"],
                            name=rec["name"],
                            relation=rec["relation"],
                            note=rec["note"],
                            triggers=rec["triggers"],
                            peers=cleaned_peers,
                            id_to_name=allowed_map,
                        )
                        aff_segments[s_idx] = {**aff_segments[s_idx], "content": "\n".join(s_lines)}
                aff_pm_updates[rec["id"]] = {
                    "name": rec["name"],
                    "peers": cleaned_peers,
                    "x": rec["x"],
                    "y": rec["y"],
                }

            service.mend(
                action="edit_entry",
                entry_id=str(aff_row["id"]),
                expected_version=int(aff_row["version"]),
                segments=aff_segments,
                include_dark=aff_is_dark,
                reason="dashboard_people_peer_cleanup",
            )

            def _apply_peer_cleanup(pm: dict[str, Any], updates: dict[str, dict[str, Any]] = aff_pm_updates) -> None:
                for rid, uvals in updates.items():
                    prev = pm.get(rid) if isinstance(pm.get(rid), dict) else {}
                    pm[rid] = {**prev, **uvals}

            _merge_entry_people_meta(service, str(aff_row["id"]), _apply_peer_cleanup)

    clear_preference_notes_cache()
    if light_touched:
        service.sync_light_boot_tokenizer()

    return {"ok": True, "deleted_id": person_id}


def dashboard_person_mentions(
    service: RosemaryService,
    *,
    person_id: str,
    include_dark: bool = False,
    dark_only: bool = False,
    limit: int = 30,
) -> dict[str, Any]:
    eff_limit = min(max(int(limit), 1), 100)
    with service.db.read_conn() as conn:
        records = _load_people_records(conn, include_dark=include_dark, dark_only=False)
        target = next((r for r in records if r["id"] == person_id), None)
        if target is None:
            raise NotFoundError(f"Person not found: {person_id}", code="person_not_found")

        if not include_dark and dark_only:
            return {"mentions": []}

        terms: list[str] = []
        seen: set[str] = set()
        for t in [target["name"], *target["triggers"]]:
            cleaned = str(t).strip()
            if cleaned and cleaned.casefold() not in seen:
                seen.add(cleaned.casefold())
                terms.append(cleaned)

        sens_clause = ""
        if not include_dark:
            sens_clause = "AND p.sensitivity = 'light'"
        elif dark_only:
            sens_clause = "AND p.sensitivity = 'dark'"

        rows = conn.execute(
            f"""
            SELECT p.id AS part_id, p.entry_id, p.content, p.sensitivity, d.diary_date
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'diary'
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND p.deleted_at IS NULL
              {sens_clause}
            ORDER BY d.diary_date DESC, e.occurred_start DESC, p.part_index ASC
            """
        ).fetchall()

        mentions: list[dict[str, Any]] = []
        for r in rows:
            folded = str(r["content"]).casefold()
            if any(_trigger_matches(term, folded) for term in terms):
                mentions.append(
                    {
                        "diary_date": r["diary_date"],
                        "entry_id": str(r["entry_id"]),
                        "part_id": str(r["part_id"]),
                        "text": str(r["content"]),
                        "sensitivity": str(r["sensitivity"]),
                    }
                )
                if len(mentions) >= eff_limit:
                    break

    return {"mentions": mentions}


# ---------------------------------------------------------------------------
# 10. Boot Sections & Entry Revisions
# ---------------------------------------------------------------------------


def dashboard_list_boot(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    dark_only: bool = False,
    include_people: bool = False,
) -> dict[str, Any]:
    if not include_dark and dark_only:
        return {
            "sections": [],
            "profile_char_counts": {"day": 0, "code": 0, "night": None},
        }

    clauses = ["doc_type = 'boot'", "deleted_at IS NULL"]
    if not include_people:
        clauses.append("slug != 'boot:people'")
    if not include_dark:
        clauses.append("fixed_sensitivity = 'light'")
    elif dark_only:
        clauses.append("fixed_sensitivity = 'dark'")

    where_sql = " AND ".join(clauses)
    with service.db.read_conn() as conn:
        docs = conn.execute(
            f"SELECT * FROM documents WHERE {where_sql} ORDER BY slug ASC"
        ).fetchall()

        sections: list[dict[str, Any]] = []
        profile_counts: dict[str, int] = {"day": 0, "code": 0, "night": 0}

        for doc in docs:
            slug = str(doc["slug"])
            profiles = [str(p) for p in _parse_json_list(doc["boot_profiles_json"])]
            entry_row = conn.execute(
                """
                SELECT *
                FROM entries
                WHERE doc_id = ? AND deleted_at IS NULL
                ORDER BY seq DESC
                LIMIT 1
                """,
                (doc["id"],),
            ).fetchone()

            content = ""
            entry_id: str | None = None
            version = 0
            revisions_count = 0
            if entry_row is not None:
                entry_id = str(entry_row["id"])
                version = int(entry_row["version"])
                segs = _parse_json_list(entry_row["raw_segments_json"])
                vis_segs = (
                    [s for s in segs if isinstance(s, dict) and s.get("sensitivity") == "light"]
                    if not include_dark
                    else [s for s in segs if isinstance(s, dict)]
                )
                content = "\n\n".join(str(s.get("content") or "") for s in vis_segs)
                revisions_count = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM entry_revisions WHERE entry_id = ?",
                        (entry_id,),
                    ).fetchone()["cnt"]
                )

            char_count = len(content)
            for prof in ("day", "code", "night"):
                if prof in profiles:
                    profile_counts[prof] += char_count

            sections.append(
                {
                    "doc_id": str(doc["id"]),
                    "slug": slug,
                    "title": str(doc["title"]),
                    "core": slug in CORE_BOOT_SLUGS,
                    "deletable": slug not in PROTECTED_BOOT_SLUGS,
                    "profiles": profiles,
                    "sensitivity": str(doc["fixed_sensitivity"] or "light"),
                    "entry_id": entry_id,
                    "version": version,
                    "content": content,
                    "char_count": char_count,
                    "revisions_count": revisions_count,
                }
            )

    sections.sort(key=lambda s: (_BOOT_DISPLAY_ORDER.get(s["slug"], 99), s["slug"]))
    profile_char_counts: dict[str, int | None] = {
        "day": profile_counts["day"],
        "code": profile_counts["code"],
        "night": profile_counts["night"] if include_dark else None,
    }
    return {
        "sections": sections,
        "profile_char_counts": profile_char_counts,
    }


def dashboard_delete_boot(
    service: RosemaryService,
    *,
    doc_id: str,
    include_dark: bool = False,
) -> dict[str, Any]:
    cleaned_id = doc_id.strip() if isinstance(doc_id, str) else ""
    if not cleaned_id:
        raise ValidationError("doc_id is required", code="missing_doc_id")

    now_dt, now_str = service._resolve_now(None)
    purge_after_str = (now_dt + timedelta(days=service.config.trash_retention_days)).isoformat(
        timespec="seconds"
    )

    with service.db.write_tx() as conn:
        doc = service._find_doc(conn, cleaned_id)
        if doc is None or doc["deleted_at"] is not None or doc["doc_type"] != "boot":
            raise NotFoundError(f"Boot document not found: {doc_id}", code="doc_not_found")
        if not include_dark and doc["fixed_sensitivity"] == "dark":
            raise NotFoundError(f"Boot document not found: {doc_id}", code="doc_not_found")
        if str(doc["slug"]) in PROTECTED_BOOT_SLUGS:
            raise PermissionDeniedError(
                f"Protected boot document '{doc['slug']}' cannot be deleted.",
                code="core_boot_protected",
            )

        active_entry_ids = [
            str(r["id"])
            for r in conn.execute(
                "SELECT id FROM entries WHERE doc_id = ? AND deleted_at IS NULL ORDER BY seq ASC",
                (doc["id"],),
            ).fetchall()
        ]
        conn.execute(
            """
            UPDATE documents
            SET deleted_at = ?, purge_after = ?, updated_at = ?
            WHERE id = ?
            """,
            (now_str, purge_after_str, now_str, doc["id"]),
        )
        conn.execute(
            """
            UPDATE entries
            SET deleted_at = ?, purge_after = ?, updated_at = ?
            WHERE doc_id = ? AND deleted_at IS NULL
            """,
            (now_str, purge_after_str, now_str, doc["id"]),
        )
        conn.execute(
            "UPDATE parts SET deleted_at = ? WHERE doc_id = ? AND deleted_at IS NULL",
            (now_str, doc["id"]),
        )
        conn.execute(
            "DELETE FROM parts_fts WHERE part_id IN (SELECT id FROM parts WHERE doc_id = ?)",
            (doc["id"],),
        )
        for eid in active_entry_ids:
            service._delete_pending_job(conn, f"derive_entry:{eid}")

        doc_fixed_sens = str(doc["fixed_sensitivity"] or "light")
        doc_slug = str(doc["slug"])
        target_doc_id = str(doc["id"])

    clear_preference_notes_cache()
    if doc_fixed_sens == "light":
        service.sync_light_boot_tokenizer()

    return {
        "ok": True,
        "soft_deleted": True,
        "doc_id": target_doc_id,
        "doc_slug": doc_slug,
        "entry_ids": active_entry_ids,
        "deleted_at": now_str,
        "purge_after": purge_after_str,
    }


def dashboard_entry_revisions(
    service: RosemaryService,
    *,
    entry_id: str,
    include_dark: bool = False,
    limit: int = 30,
) -> dict[str, Any]:
    cleaned_eid = entry_id.strip() if isinstance(entry_id, str) else ""
    if not cleaned_eid:
        raise ValidationError("entry_id is required", code="missing_entry_id")
    eff_limit = min(max(int(limit), 1), 100)

    with service.db.read_conn() as conn:
        entry, doc = service._find_entry_with_doc(conn, cleaned_eid)
        service._check_entry_dark_visibility(entry, doc, include_dark=include_dark, entry_id=cleaned_eid)

        rows = conn.execute(
            """
            SELECT version, raw_segments_json, reason, created_at
            FROM entry_revisions
            WHERE entry_id = ?
            ORDER BY version DESC, id DESC
            LIMIT ?
            """,
            (cleaned_eid, eff_limit),
        ).fetchall()

    revisions: list[dict[str, Any]] = []
    for r in rows:
        segs = _parse_json_list(r["raw_segments_json"])
        vis_segs = (
            [s for s in segs if isinstance(s, dict) and s.get("sensitivity") == "light"]
            if not include_dark
            else [s for s in segs if isinstance(s, dict)]
        )
        content = "\n\n".join(str(s.get("content") or "") for s in vis_segs)
        revisions.append(
            {
                "version": int(r["version"]),
                "reason": r["reason"],
                "created_at": str(r["created_at"]),
                "content": content,
                "content_preview": _compact(content, 120),
            }
        )

    return {
        "entry_id": cleaned_eid,
        "current_version": int(entry["version"]),
        "revisions": revisions,
    }


# ---------------------------------------------------------------------------
# 11. Recall Logs (Dashboard View)
# ---------------------------------------------------------------------------


def dashboard_recall_logs(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    dark_only: bool = False,
    date_from: str | None = None,
    date_to: str | None = None,
    include_zero: bool = True,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    if limit < 1 or limit > 200 or offset < 0:
        raise ValidationError("Invalid pagination: limit must be 1..200 and offset >= 0", code="invalid_pagination")

    if not include_dark and dark_only:
        return {
            "logs": [],
            "total": 0,
            "log_dates": [],
            "limit": limit,
            "offset": offset,
            "stats": {
                "window_days": 14,
                "top_zero_hit_queries": [],
                "top_surfaced_parts": [],
            },
        }

    base_clauses = ["1 = 1"]
    base_params: list[Any] = []
    if not include_dark:
        base_clauses.append("mode = 'light'")
    elif dark_only:
        base_clauses.append("mode = 'dark'")
    if not include_zero:
        base_clauses.append("selected_count > 0")

    base_where = " AND ".join(base_clauses)

    clauses = list(base_clauses)
    params = list(base_params)
    if date_from and date_from.strip():
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(date_from.strip())
    if date_to and date_to.strip():
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(date_to.strip())
    where_sql = " AND ".join(clauses)

    _, now_str = service._resolve_now(None)
    today_str = compute_diary_date(now_str, service.config.user_tz, service.config.day_cutoff)
    stats_cutoff_14d = (date.fromisoformat(today_str) - timedelta(days=14)).isoformat()

    stats_mode_clause = "1 = 1"
    if not include_dark:
        stats_mode_clause = "rl.mode = 'light'"
    elif dark_only:
        stats_mode_clause = "rl.mode = 'dark'"

    stats_part_sens_clause = ""
    if not include_dark:
        stats_part_sens_clause = (
            "AND p.sensitivity = 'light' "
            "AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
        )
    elif dark_only:
        stats_part_sens_clause = "AND (p.sensitivity = 'dark' OR d.fixed_sensitivity = 'dark')"

    with service.db.read_conn() as conn:
        date_rows = conn.execute(
            f"""
            SELECT DISTINCT substr(created_at, 1, 10) AS d
            FROM recall_logs
            WHERE {base_where}
            ORDER BY d DESC
            """,
            base_params,
        ).fetchall()
        log_dates = [str(r["d"]) for r in date_rows if r["d"]]

        total = int(
            conn.execute(f"SELECT COUNT(*) AS cnt FROM recall_logs WHERE {where_sql}", params).fetchone()["cnt"]
        )
        rows = conn.execute(
            f"""
            SELECT
                id, mode, query_preview, effective_query, candidate_count,
                gate_used, gate_status, pref_hits_count, selected_count,
                selected_part_ids_json, zero_reason, latency_ms, created_at
            FROM recall_logs
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        all_part_ids: list[str] = []
        row_part_ids: list[list[str]] = []
        for r in rows:
            pids = [str(p) for p in _parse_json_list(r["selected_part_ids_json"]) if str(p).strip()]
            row_part_ids.append(pids)
            all_part_ids.extend(pids)

        part_map: dict[str, dict[str, Any]] = {}
        unique_pids = list(dict.fromkeys(all_part_ids))
        if unique_pids:
            ph = ",".join("?" for _ in unique_pids)
            prows = conn.execute(
                f"""
                SELECT p.id, p.entry_id, p.content, p.cues_json, p.allow_resurface, p.sensitivity,
                       d.diary_date, d.slug AS doc_slug
                FROM parts p
                JOIN documents d ON d.id = p.doc_id
                WHERE p.id IN ({ph})
                  {stats_part_sens_clause}
                """,
                unique_pids,
            ).fetchall()
            for pr in prows:
                part_map[str(pr["id"])] = {
                    "part_id": str(pr["id"]),
                    "entry_id": str(pr["entry_id"]),
                    "diary_date": pr["diary_date"],
                    "doc_slug": str(pr["doc_slug"]),
                    "snippet": _compact(pr["content"], 140),
                    "cues": normalize_cues(_parse_json_list(pr["cues_json"])),
                    "allow_resurface": bool(pr["allow_resurface"]),
                    "sensitivity": str(pr["sensitivity"]),
                }

        zero_rows = conn.execute(
            f"""
            SELECT
                MIN(trim(rl.query_preview)) AS query,
                COUNT(*) AS cnt,
                MAX(rl.created_at) AS last_at
            FROM recall_logs rl
            WHERE {stats_mode_clause}
              AND substr(rl.created_at, 1, 10) >= ?
              AND rl.selected_count = 0
              AND trim(rl.query_preview) != ''
              AND (rl.zero_reason IS NULL OR rl.zero_reason != 'empty_query')
            GROUP BY lower(trim(rl.query_preview))
            ORDER BY cnt DESC, last_at DESC
            LIMIT 8
            """,
            (stats_cutoff_14d,),
        ).fetchall()
        top_zero_hit_queries = [
            {
                "query": str(zr["query"]),
                "count": int(zr["cnt"]),
                "last_at": str(zr["last_at"]),
            }
            for zr in zero_rows
        ]

        surfaced_rows = conn.execute(
            f"""
            SELECT
                p.id AS part_id,
                p.entry_id,
                p.doc_id,
                d.doc_type,
                d.diary_date,
                d.title,
                p.content,
                p.sensitivity,
                d.fixed_sensitivity,
                p.allow_resurface,
                COUNT(*) AS cnt,
                MAX(rl.created_at) AS last_at
            FROM recall_logs rl
            JOIN json_each(rl.selected_part_ids_json) je
            JOIN parts p ON p.id = je.value
            JOIN documents d ON d.id = p.doc_id
            WHERE {stats_mode_clause}
              AND substr(rl.created_at, 1, 10) >= ?
              AND rl.selected_count > 0
              AND rl.selected_part_ids_json IS NOT NULL
              AND json_valid(rl.selected_part_ids_json)
              AND p.deleted_at IS NULL
              AND d.deleted_at IS NULL
              {stats_part_sens_clause}
            GROUP BY p.id
            ORDER BY cnt DESC, last_at DESC
            LIMIT 8
            """,
            (stats_cutoff_14d,),
        ).fetchall()
        top_surfaced_parts = [
            {
                "part_id": str(sr["part_id"]),
                "entry_id": str(sr["entry_id"]),
                "doc_id": str(sr["doc_id"]),
                "doc_type": str(sr["doc_type"]),
                "diary_date": sr["diary_date"],
                "title": str(sr["title"] or sr["diary_date"] or ""),
                "text": _compact(sr["content"], 140),
                "sensitivity": (
                    "dark"
                    if (str(sr["sensitivity"]) == "dark" or sr["fixed_sensitivity"] == "dark")
                    else "light"
                ),
                "allow_resurface": bool(sr["allow_resurface"]),
                "count": int(sr["cnt"]),
                "last_at": str(sr["last_at"]),
            }
            for sr in surfaced_rows
        ]

    logs: list[dict[str, Any]] = []
    for r, pids in zip(rows, row_part_ids):
        pushed = [part_map[pid] for pid in pids if pid in part_map]
        logs.append(
            {
                "id": int(r["id"]),
                "mode": str(r["mode"]),
                "query_preview": str(r["query_preview"]),
                "effective_query": r["effective_query"],
                "candidate_count": int(r["candidate_count"]),
                "gate_used": bool(r["gate_used"]),
                "gate_status": str(r["gate_status"]),
                "pref_hits_count": int(r["pref_hits_count"]),
                "selected_count": int(r["selected_count"]),
                "selected_part_ids": [p["part_id"] for p in pushed],
                "pushed": pushed,
                "zero_reason": r["zero_reason"],
                "latency_ms": int(r["latency_ms"]),
                "created_at": str(r["created_at"]),
            }
        )

    return {
        "logs": logs,
        "total": total,
        "log_dates": log_dates,
        "limit": limit,
        "offset": offset,
        "stats": {
            "window_days": 14,
            "top_zero_hit_queries": top_zero_hit_queries,
            "top_surfaced_parts": top_surfaced_parts,
        },
    }


# ---------------------------------------------------------------------------
# 12. Global Search
# ---------------------------------------------------------------------------


def dashboard_search(
    service: RosemaryService,
    *,
    q: str,
    include_dark: bool = False,
    dark_only: bool = False,
    limit: int = 25,
) -> dict[str, Any]:
    cleaned = q.strip() if isinstance(q, str) else ""
    eff_limit = min(max(int(limit), 1), 100)
    if not cleaned or (not include_dark and dark_only):
        return {"query": cleaned, "total": 0, "hits": []}

    folded = cleaned.casefold()
    like_pat = f"%{cleaned}%"
    hits: list[tuple[int, int, dict[str, Any]]] = []
    seen_keys: set[tuple[str, str]] = set()
    seq_order = 0

    def _add_hit(priority_rank: int, dedup_key: tuple[str, str], payload: dict[str, Any]) -> None:
        nonlocal seq_order
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        seq_order += 1
        hits.append((priority_rank, seq_order, payload))

    part_sens_clause = ""
    if not include_dark:
        part_sens_clause = (
            "AND p.sensitivity = 'light' "
            "AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
        )
    elif dark_only:
        part_sens_clause = "AND (p.sensitivity = 'dark' OR d.fixed_sensitivity = 'dark')"

    with service.db.read_conn() as conn:
        # 1a. Exact / substring ID matches on parts
        part_id_rows = conn.execute(
            f"""
            SELECT p.id AS part_id, p.entry_id, p.doc_id, p.content, p.sensitivity,
                   e.occurred_start, d.doc_type, d.slug, d.title, d.diary_date, d.fixed_sensitivity
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.deleted_at IS NULL AND e.deleted_at IS NULL AND d.deleted_at IS NULL
              AND lower(p.id) LIKE lower(?)
              {part_sens_clause}
            LIMIT 10
            """,
            (like_pat,),
        ).fetchall()
        for r in part_id_rows:
            exact = str(r["part_id"]).casefold() == folded
            dtype = str(r["doc_type"])
            kind = "diary" if dtype == "diary" else ("bucket" if dtype == "topic" else "boot")
            eff_part_sens = (
                "dark"
                if (str(r["sensitivity"]) == "dark" or r["fixed_sensitivity"] == "dark")
                else "light"
            )
            _add_hit(
                0 if exact else 1,
                (kind, str(r["part_id"])),
                {
                    "kind": kind,
                    "id_match": True,
                    "matched_id": str(r["part_id"]),
                    "title": str(r["title"]),
                    "date": r["diary_date"] or str(r["occurred_start"])[:10],
                    "text": _compact(r["content"], 160),
                    "sensitivity": eff_part_sens,
                    "diary_date": r["diary_date"],
                    "part_id": str(r["part_id"]),
                    "entry_id": str(r["entry_id"]),
                    "doc_id": str(r["doc_id"]),
                    "bucket_id": str(r["doc_id"]) if dtype == "topic" else None,
                    "boot_slug": str(r["slug"]) if dtype == "boot" else None,
                    "person_id": None,
                },
            )

        # 1b. Exact / substring ID matches on entries
        entry_id_rows = conn.execute(
            """
            SELECT e.id AS entry_id, e.doc_id, e.occurred_start, e.raw_segments_json,
                   d.doc_type, d.slug, d.title, d.diary_date, d.fixed_sensitivity
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.deleted_at IS NULL AND d.deleted_at IS NULL
              AND lower(e.id) LIKE lower(?)
            LIMIT 10
            """,
            (like_pat,),
        ).fetchall()
        for r in entry_id_rows:
            if not include_dark and r["fixed_sensitivity"] == "dark":
                continue
            parsed_raw = _parse_json_list(r["raw_segments_json"])
            if include_dark and r["fixed_sensitivity"] == "dark":
                vis_segs = [s for s in parsed_raw if isinstance(s, dict)]
            else:
                vis_segs = _filter_segments_by_scope(
                    parsed_raw,
                    include_dark=include_dark,
                    dark_only=dark_only,
                )
            if not vis_segs:
                continue
            exact = str(r["entry_id"]).casefold() == folded
            dtype = str(r["doc_type"])
            kind = "diary" if dtype == "diary" else ("bucket" if dtype == "topic" else "boot")
            eff_sens = (
                "dark"
                if (r["fixed_sensitivity"] == "dark" or any(s.get("sensitivity") == "dark" for s in vis_segs))
                else "light"
            )
            _add_hit(
                0 if exact else 1,
                (kind, str(r["entry_id"])),
                {
                    "kind": kind,
                    "id_match": True,
                    "matched_id": str(r["entry_id"]),
                    "title": str(r["title"]),
                    "date": r["diary_date"] or str(r["occurred_start"])[:10],
                    "text": _compact(" ".join(str(s.get("content") or "") for s in vis_segs), 160),
                    "sensitivity": eff_sens,
                    "diary_date": r["diary_date"],
                    "part_id": None,
                    "entry_id": str(r["entry_id"]),
                    "doc_id": str(r["doc_id"]),
                    "bucket_id": str(r["doc_id"]) if dtype == "topic" else None,
                    "boot_slug": str(r["slug"]) if dtype == "boot" else None,
                    "person_id": None,
                },
            )

        # 1c. Exact / substring ID/slug/diary_date matches on documents
        doc_id_rows = conn.execute(
            """
            SELECT *
            FROM documents
            WHERE deleted_at IS NULL
              AND (
                  lower(id) LIKE lower(?)
                  OR lower(slug) LIKE lower(?)
                  OR (diary_date IS NOT NULL AND diary_date LIKE ?)
              )
            LIMIT 15
            """,
            (like_pat, like_pat, like_pat),
        ).fetchall()
        for d in doc_id_rows:
            dtype = str(d["doc_type"])
            if dtype == "boot" and str(d["slug"]) == "boot:people":
                continue
            if not include_dark and d["fixed_sensitivity"] == "dark":
                continue
            if include_dark and dark_only and dtype in ("boot", "topic") and d["fixed_sensitivity"] != "dark":
                continue
            # For diary docs, confirm visible entries exist so dark-only diary docs never leak
            if dtype == "diary":
                p_check = conn.execute(
                    f"""
                    SELECT p.content, p.sensitivity
                    FROM parts p
                    JOIN entries e ON e.id = p.entry_id
                    JOIN documents d ON d.id = e.doc_id
                    WHERE d.id = ? AND p.deleted_at IS NULL AND e.deleted_at IS NULL
                      {part_sens_clause}
                    ORDER BY e.seq ASC, p.part_index ASC
                    LIMIT 1
                    """,
                    (d["id"],),
                ).fetchone()
                if p_check is None:
                    continue
                preview = _compact(p_check["content"], 160)
                eff_sens = str(p_check["sensitivity"])
            else:
                preview = _compact(d["summary_hint"] or d["title"], 160)
                eff_sens = str(d["fixed_sensitivity"] or "light")

            matched_val = str(d["slug"] or d["id"])
            exact = folded in {
                str(d["id"]).casefold(),
                str(d["slug"] or "").casefold(),
                str(d["diary_date"] or "").casefold(),
            }
            kind = "diary" if dtype == "diary" else ("bucket" if dtype == "topic" else "boot")
            _add_hit(
                0 if exact else 1,
                (kind, str(d["id"])),
                {
                    "kind": kind,
                    "id_match": True,
                    "matched_id": matched_val,
                    "title": str(d["title"]),
                    "date": d["diary_date"] or str(d["updated_at"])[:10],
                    "text": preview,
                    "sensitivity": eff_sens,
                    "diary_date": d["diary_date"],
                    "part_id": None,
                    "entry_id": None,
                    "doc_id": str(d["id"]),
                    "bucket_id": str(d["id"]) if dtype == "topic" else None,
                    "boot_slug": str(d["slug"]) if dtype == "boot" else None,
                    "person_id": None,
                },
            )

    # 2. Diary & Topic hybrid recall
    try:
        recall_res = service.recall(
            query=cleaned,
            mode="hybrid",
            include_dark=include_dark,
            include_archived=True,
            context_window=0,
            limit=eff_limit,
            exclude_doc_types=("boot",),
        )
        recall_items = recall_res.get("results") or []
        recall_doc_ids = sorted(
            {str(item["doc_id"]) for item in recall_items if item.get("doc_id")}
        )
        doc_fixed_map: dict[str, str | None] = {}
        if recall_doc_ids:
            with service.db.read_conn() as conn:
                dph = ",".join("?" for _ in recall_doc_ids)
                for drow in conn.execute(
                    f"SELECT id, fixed_sensitivity FROM documents WHERE id IN ({dph})",
                    recall_doc_ids,
                ).fetchall():
                    doc_fixed_map[str(drow["id"])] = drow["fixed_sensitivity"]
        for item in recall_items:
            raw_item_sens = str(item.get("sensitivity") or "light")
            item_doc_id = str(item.get("doc_id") or "")
            item_sens = (
                "dark"
                if (raw_item_sens == "dark" or doc_fixed_map.get(item_doc_id) == "dark")
                else "light"
            )
            if include_dark and dark_only and item_sens != "dark":
                continue
            dtype = str(item.get("doc_type") or "diary")
            kind = "bucket" if dtype == "topic" else "diary"
            _add_hit(
                2,
                (kind, str(item["part_id"])),
                {
                    "kind": kind,
                    "id_match": False,
                    "matched_id": None,
                    "title": str(item.get("doc_title") or item.get("doc_slug") or ""),
                    "date": item.get("diary_date") or str(item.get("occurred_start") or "")[:10],
                    "text": _compact(item.get("content"), 160),
                    "sensitivity": item_sens,
                    "diary_date": item.get("diary_date"),
                    "part_id": str(item["part_id"]),
                    "entry_id": str(item["entry_id"]),
                    "doc_id": item_doc_id,
                    "bucket_id": item_doc_id if dtype == "topic" else None,
                    "boot_slug": None,
                    "person_id": None,
                },
            )
    except Exception:
        logger.warning("Hybrid recall failed during dashboard search; falling back to LIKE", exc_info=True)

    # Substring fallback for diary/topic parts & topic titles
    with service.db.read_conn() as conn:
        sub_rows = conn.execute(
            f"""
            SELECT p.id AS part_id, p.entry_id, p.doc_id, p.content, p.sensitivity,
                   e.occurred_start, d.doc_type, d.slug, d.title, d.diary_date, d.fixed_sensitivity
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE p.deleted_at IS NULL AND e.deleted_at IS NULL AND d.deleted_at IS NULL
              AND d.doc_type IN ('diary', 'topic')
              AND (lower(p.content) LIKE lower(?) OR lower(d.title) LIKE lower(?))
              {part_sens_clause}
            ORDER BY COALESCE(d.diary_date, substr(e.occurred_start, 1, 10)) DESC
            LIMIT ?
            """,
            (like_pat, like_pat, eff_limit),
        ).fetchall()
        for r in sub_rows:
            dtype = str(r["doc_type"])
            kind = "bucket" if dtype == "topic" else "diary"
            eff_sub_sens = (
                "dark"
                if (str(r["sensitivity"]) == "dark" or r["fixed_sensitivity"] == "dark")
                else "light"
            )
            _add_hit(
                3,
                (kind, str(r["part_id"])),
                {
                    "kind": kind,
                    "id_match": False,
                    "matched_id": None,
                    "title": str(r["title"]),
                    "date": r["diary_date"] or str(r["occurred_start"])[:10],
                    "text": _compact(r["content"], 160),
                    "sensitivity": eff_sub_sens,
                    "diary_date": r["diary_date"],
                    "part_id": str(r["part_id"]),
                    "entry_id": str(r["entry_id"]),
                    "doc_id": str(r["doc_id"]),
                    "bucket_id": str(r["doc_id"]) if dtype == "topic" else None,
                    "boot_slug": None,
                    "person_id": None,
                },
            )

    # 3. Boot sections
    boot_data = dashboard_list_boot(
        service,
        include_dark=include_dark,
        dark_only=dark_only,
        include_people=False,
    )
    for sec in boot_data["sections"]:
        haystack = f"{sec['slug']}\n{sec['title']}\n{sec['content']}".casefold()
        if folded in haystack:
            _add_hit(
                3,
                ("boot", sec["doc_id"]),
                {
                    "kind": "boot",
                    "id_match": False,
                    "matched_id": None,
                    "title": sec["title"],
                    "date": None,
                    "text": _compact(sec["content"] or sec["title"], 160),
                    "sensitivity": sec["sensitivity"],
                    "diary_date": None,
                    "part_id": None,
                    "entry_id": sec["entry_id"],
                    "doc_id": sec["doc_id"],
                    "bucket_id": None,
                    "boot_slug": sec["slug"],
                    "person_id": None,
                },
            )

    # 4. People matches
    people_data = dashboard_list_people(
        service,
        include_dark=include_dark,
        dark_only=dark_only,
    )
    for p in people_data["people"]:
        id_hit = folded in p["id"].casefold()
        haystack = " ".join(
            [p["id"], p["name"], p["relation"], p["circle"], p["note"], *p["triggers"]]
        ).casefold()
        if folded in haystack:
            _add_hit(
                0 if p["id"].casefold() == folded else (1 if id_hit else 3),
                ("person", p["id"]),
                {
                    "kind": "person",
                    "id_match": id_hit,
                    "matched_id": p["id"] if id_hit else None,
                    "title": f"{p['name']}（{p['relation']}）" if p["relation"] else p["name"],
                    "date": None,
                    "text": _compact(p["note"] or ", ".join(p["triggers"]), 160),
                    "sensitivity": p["sensitivity"],
                    "diary_date": None,
                    "part_id": None,
                    "entry_id": None,
                    "doc_id": p["source_slug"],
                    "bucket_id": None,
                    "boot_slug": p["source_slug"],
                    "person_id": p["id"],
                },
            )

    hits.sort(key=lambda item: (item[0], item[1]))
    final_hits = [item[2] for item in hits[:eff_limit]]
    return {
        "query": cleaned,
        "total": len(final_hits),
        "hits": final_hits,
    }


# ---------------------------------------------------------------------------
# 13a. Settings — Trash & Physical Purge
# ---------------------------------------------------------------------------


def _days_left(purge_after: str | None, now_dt: datetime, user_tz: str) -> int | None:
    if not purge_after:
        return None
    try:
        pa_dt = parse_iso(purge_after, default_tz=user_tz)
    except (TypeError, ValueError):
        return None
    return max(0, math.ceil((pa_dt - now_dt).total_seconds() / 86400.0))


def dashboard_list_postcards(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    dark_only: bool = False,
    date_str: str | None = None,
    mode: str = "date",
) -> dict[str, Any]:
    """Return postcards for the Dashboard Postcards tab with stable per-channel numbering & calendar index."""
    eff_mode = "active" if mode == "active" else "date"
    _, now_str = service._resolve_now(None)
    today_str = compute_diary_date(now_str, service.config.user_tz, service.config.day_cutoff)

    cleaned_date = date_str.strip() if isinstance(date_str, str) and date_str.strip() else None
    if cleaned_date is not None:
        try:
            date.fromisoformat(cleaned_date)
        except ValueError as exc:
            raise ValidationError(
                f"date must be YYYY-MM-DD, got {cleaned_date!r}",
                code="invalid_date",
            ) from exc

    if not include_dark and dark_only:
        return {
            "mode": eff_mode,
            "active_date": cleaned_date or today_str,
            "today": today_str,
            "channels": ["talk", "code"],
            "unarchived_counts": {"talk": 0, "code": 0, "other": 0, "total": 0},
            "dates_with_postcards": [],
            "postcards": [],
            "total_visible": 0,
        }

    sens_clause = ""
    if not include_dark:
        sens_clause = "WHERE sensitivity = 'light'"
    elif dark_only:
        sens_clause = "WHERE sensitivity = 'dark'"

    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT *
            FROM postcards
            {sens_clause}
            ORDER BY created_at ASC, id ASC
            """
        ).fetchall()

    channel_counters: dict[str, int] = {}
    dates_map: dict[str, dict[str, Any]] = {}
    unarchived_counts = {"talk": 0, "code": 0, "other": 0, "total": 0}
    extra_channels: set[str] = set()
    enriched: list[dict[str, Any]] = []

    for r in rows:
        ch = str(r["channel"] or "talk").strip().lower() or "talk"
        channel_counters[ch] = channel_counters.get(ch, 0) + 1
        seq_no = channel_counters[ch]
        if ch not in ("talk", "code"):
            extra_channels.add(ch)

        created_raw = str(r["created_at"] or "")
        try:
            local_date = compute_diary_date(created_raw, service.config.user_tz, service.config.day_cutoff)
        except Exception:
            local_date = created_raw[:10] if len(created_raw) >= 10 else today_str

        is_archived = r["archived_at"] is not None
        bucket = dates_map.setdefault(
            local_date,
            {"date": local_date, "total": 0, "talk": 0, "code": 0, "other": 0, "unarchived": 0},
        )
        bucket["total"] += 1
        if ch == "talk":
            bucket["talk"] += 1
        elif ch == "code":
            bucket["code"] += 1
        else:
            bucket["other"] += 1
        if not is_archived:
            bucket["unarchived"] += 1
            unarchived_counts["total"] += 1
            if ch == "talk":
                unarchived_counts["talk"] += 1
            elif ch == "code":
                unarchived_counts["code"] += 1
            else:
                unarchived_counts["other"] += 1

        enriched.append(
            {
                "id": str(r["id"]),
                "seq_no": seq_no,
                "channel": ch,
                "content": str(r["content"] or ""),
                "sensitivity": str(r["sensitivity"] or "light"),
                "source_entry_id": r["source_entry_id"],
                "created_at": created_raw,
                "archived_at": r["archived_at"],
                "local_date": local_date,
            }
        )

    dates_list = [dates_map[k] for k in sorted(dates_map.keys())]
    if cleaned_date is not None:
        active_date = cleaned_date
    elif today_str in dates_map:
        active_date = today_str
    elif dates_list:
        active_date = dates_list[-1]["date"]
    else:
        active_date = today_str

    if eff_mode == "active":
        selected = [p for p in enriched if p["archived_at"] is None]
    else:
        selected = [p for p in enriched if p["local_date"] == active_date]

    return {
        "mode": eff_mode,
        "active_date": active_date,
        "today": today_str,
        "channels": ["talk", "code", *sorted(extra_channels)],
        "unarchived_counts": unarchived_counts,
        "dates_with_postcards": dates_list,
        "postcards": selected,
        "total_visible": len(enriched),
    }


def _is_ob_letter_row(idempotency_key: str | None, meta_json: str | None) -> bool:
    key = str(idempotency_key or "")
    if key.startswith("ob_migrate:letter_"):
        return True
    raw_meta = str(meta_json or "")
    return (
        '"ob_letter"' in raw_meta
        or '"ob_source_layer": "letters"' in raw_meta
        or '"ob_source_layer":"letters"' in raw_meta
    )


def _classify_trash_origin(
    *,
    item_type: str,
    doc_type: str | None,
    idempotency_key: str | None = None,
    meta_json: str | None = None,
) -> str:
    if item_type == "doc":
        return "bucket" if doc_type == "topic" else ("diary" if doc_type == "diary" else "doc")
    if doc_type != "topic" and doc_type != "boot" and _is_ob_letter_row(idempotency_key, meta_json):
        return "ob_letter"
    if doc_type == "topic":
        return "bucket"
    return "diary"


def dashboard_list_trash(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    if not include_dark and dark_only:
        return {"items": [], "total": 0}

    now_dt, _ = service._resolve_now(None)
    items: list[dict[str, Any]] = []

    with service.db.read_conn() as conn:
        # 1. Soft-deleted documents
        doc_rows = conn.execute(
            """
            SELECT *
            FROM documents
            WHERE deleted_at IS NOT NULL
            ORDER BY deleted_at DESC, id ASC
            """
        ).fetchall()

        for d in doc_rows:
            doc_entries = conn.execute(
                "SELECT raw_segments_json, has_dark FROM entries WHERE doc_id = ? ORDER BY seq ASC",
                (d["id"],),
            ).fetchall()
            has_dark = d["fixed_sensitivity"] == "dark" or any(int(e["has_dark"]) == 1 for e in doc_entries)
            eff_sens = "dark" if has_dark else "light"

            if not include_dark and eff_sens == "dark":
                continue
            if include_dark and dark_only and eff_sens != "dark":
                continue

            preview = str(d["title"])
            for er in doc_entries:
                segs = _filter_segments_by_scope(
                    _parse_json_list(er["raw_segments_json"]),
                    include_dark=include_dark,
                    dark_only=dark_only,
                )
                if segs:
                    preview = _compact(segs[0].get("content"), 120) or preview
                    break

            items.append(
                {
                    "item_type": "doc",
                    "id": str(d["id"]),
                    "doc_id": str(d["id"]),
                    "slug": str(d["slug"]),
                    "title": str(d["title"]),
                    "doc_type": str(d["doc_type"]),
                    "origin_kind": _classify_trash_origin(
                        item_type="doc",
                        doc_type=str(d["doc_type"]),
                    ),
                    "sensitivity": eff_sens,
                    "deleted_at": str(d["deleted_at"]),
                    "purge_after": d["purge_after"],
                    "days_left": _days_left(d["purge_after"], now_dt, service.config.user_tz),
                    "reason": None,
                    "preview": preview,
                }
            )

        # 2. Individually soft-deleted entries whose parent doc is NOT soft-deleted
        entry_rows = conn.execute(
            """
            SELECT e.*, d.slug AS doc_slug, d.title AS doc_title, d.doc_type AS doc_type, d.fixed_sensitivity
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.deleted_at IS NOT NULL
              AND d.deleted_at IS NULL
            ORDER BY e.deleted_at DESC, e.id ASC
            """
        ).fetchall()

        for e in entry_rows:
            has_dark = int(e["has_dark"]) == 1 or e["fixed_sensitivity"] == "dark"
            eff_sens = "dark" if has_dark else "light"

            if not include_dark and eff_sens == "dark":
                continue
            if include_dark and dark_only and eff_sens != "dark":
                continue

            segs = _filter_segments_by_scope(
                _parse_json_list(e["raw_segments_json"]),
                include_dark=include_dark,
                dark_only=dark_only,
            )
            preview = _compact(segs[0].get("content"), 120) if segs else str(e["doc_title"])
            items.append(
                {
                    "item_type": "entry",
                    "id": str(e["id"]),
                    "doc_id": str(e["doc_id"]),
                    "slug": str(e["doc_slug"]),
                    "title": str(e["doc_title"]),
                    "doc_type": str(e["doc_type"]),
                    "origin_kind": _classify_trash_origin(
                        item_type="entry",
                        doc_type=str(e["doc_type"]),
                        idempotency_key=e["idempotency_key"],
                        meta_json=e["meta_json"],
                    ),
                    "sensitivity": eff_sens,
                    "deleted_at": str(e["deleted_at"]),
                    "purge_after": e["purge_after"],
                    "days_left": _days_left(e["purge_after"], now_dt, service.config.user_tz),
                    "reason": None,
                    "preview": preview,
                }
            )

    items.sort(key=lambda x: x["deleted_at"], reverse=True)
    return {"items": items, "total": len(items)}


def dashboard_get_trash_item(
    service: RosemaryService,
    *,
    item_type: str,
    item_id: str,
    include_dark: bool = False,
    dark_only: bool = False,
) -> dict[str, Any]:
    if item_type not in ("entry", "doc"):
        raise ValidationError(
            f"item_type must be 'entry' or 'doc', got {item_type!r}",
            code="invalid_item_type",
        )
    cleaned_id = item_id.strip() if isinstance(item_id, str) else ""
    if not cleaned_id:
        raise ValidationError("item_id is required", code="missing_item_id")
    if not include_dark and dark_only:
        raise NotFoundError(f"Trash item not found: {cleaned_id}", code="not_found")

    now_dt, _ = service._resolve_now(None)

    with service.db.read_conn() as conn:
        if item_type == "entry":
            entry, doc = service._find_entry_with_doc(conn, cleaned_id)
            is_dark = int(entry["has_dark"]) == 1 or doc["fixed_sensitivity"] == "dark"
            eff_sens = "dark" if is_dark else "light"
            if not include_dark and is_dark:
                raise NotFoundError(f"Trash item not found: {cleaned_id}", code="entry_not_found")
            if include_dark and dark_only and not is_dark:
                raise NotFoundError(f"Trash item not found: {cleaned_id}", code="entry_not_found")
            if entry["deleted_at"] is None:
                raise NotFoundError(f"Trash item not found: {cleaned_id}", code="not_in_trash")

            segs = _filter_segments_by_scope(
                _parse_json_list(entry["raw_segments_json"]),
                include_dark=include_dark,
                dark_only=dark_only,
            )
            return {
                "item_type": "entry",
                "id": str(entry["id"]),
                "doc_id": str(doc["id"]),
                "slug": str(doc["slug"]),
                "title": str(doc["title"]),
                "doc_type": str(doc["doc_type"]),
                "origin_kind": _classify_trash_origin(
                    item_type="entry",
                    doc_type=str(doc["doc_type"]),
                    idempotency_key=entry["idempotency_key"],
                    meta_json=entry["meta_json"],
                ),
                "diary_date": doc["diary_date"],
                "sensitivity": eff_sens,
                "deleted_at": str(entry["deleted_at"]),
                "purge_after": entry["purge_after"],
                "days_left": _days_left(entry["purge_after"], now_dt, service.config.user_tz),
                "entries": [
                    {
                        "entry_id": str(entry["id"]),
                        "occurred_start": entry["occurred_start"],
                        "created_at": entry["created_at"],
                        "segments": [
                            {
                                "seg_id": str(s.get("seg_id") or f"seg_{idx + 1}"),
                                "content": str(s.get("content") or ""),
                                "sensitivity": str(s.get("sensitivity") or "light"),
                            }
                            for idx, s in enumerate(segs)
                        ],
                    }
                ],
            }

        doc = service._find_doc(conn, cleaned_id)
        if doc is None or doc["deleted_at"] is None:
            raise NotFoundError(f"Trash document not found: {cleaned_id}", code="doc_not_found")

        doc_entries = conn.execute(
            "SELECT * FROM entries WHERE doc_id = ? ORDER BY seq ASC, id ASC",
            (doc["id"],),
        ).fetchall()
        has_dark = doc["fixed_sensitivity"] == "dark" or any(int(e["has_dark"]) == 1 for e in doc_entries)
        eff_sens = "dark" if has_dark else "light"
        if not include_dark and has_dark:
            raise NotFoundError(f"Trash document not found: {cleaned_id}", code="doc_not_found")
        if include_dark and dark_only and not has_dark:
            raise NotFoundError(f"Trash document not found: {cleaned_id}", code="doc_not_found")

        serialized_entries: list[dict[str, Any]] = []
        for er in doc_entries:
            segs = _filter_segments_by_scope(
                _parse_json_list(er["raw_segments_json"]),
                include_dark=include_dark,
                dark_only=dark_only,
            )
            if not segs:
                continue
            serialized_entries.append(
                {
                    "entry_id": str(er["id"]),
                    "occurred_start": er["occurred_start"],
                    "created_at": er["created_at"],
                    "segments": [
                        {
                            "seg_id": str(s.get("seg_id") or f"seg_{idx + 1}"),
                            "content": str(s.get("content") or ""),
                            "sensitivity": str(s.get("sensitivity") or "light"),
                        }
                        for idx, s in enumerate(segs)
                    ],
                }
            )

        return {
            "item_type": "doc",
            "id": str(doc["id"]),
            "doc_id": str(doc["id"]),
            "slug": str(doc["slug"]),
            "title": str(doc["title"]),
            "doc_type": str(doc["doc_type"]),
            "origin_kind": _classify_trash_origin(
                item_type="doc",
                doc_type=str(doc["doc_type"]),
            ),
            "diary_date": doc["diary_date"],
            "sensitivity": eff_sens,
            "deleted_at": str(doc["deleted_at"]),
            "purge_after": doc["purge_after"],
            "days_left": _days_left(doc["purge_after"], now_dt, service.config.user_tz),
            "entries": serialized_entries,
        }


def dashboard_transfer_trash_item(
    service: RosemaryService,
    *,
    item_type: str,
    item_id: str,
    destination: str,
    channel: str = "talk",
    archived: bool = True,
    topic_doc_id: str | None = None,
    include_dark: bool = False,
    confirm_upgrade_dark: bool = False,
) -> dict[str, Any]:
    """Transfer a soft-deleted trash item into a postcard or an active topic bucket, then purge the trash copy."""
    if item_type not in ("entry", "doc"):
        raise ValidationError(
            f"item_type must be 'entry' or 'doc', got {item_type!r}",
            code="invalid_item_type",
        )
    if destination not in ("postcard", "topic"):
        raise ValidationError(
            f"destination must be 'postcard' or 'topic', got {destination!r}",
            code="invalid_destination",
        )

    detail = dashboard_get_trash_item(
        service,
        item_type=item_type,
        item_id=item_id,
        include_dark=include_dark,
        dark_only=False,
    )
    entries = detail.get("entries") or []
    eff_sens = str(detail.get("sensitivity") or "light")
    _, now_str = service._resolve_now(None)

    if destination == "postcard":
        eff_channel = (channel.strip().lower() if isinstance(channel, str) and channel.strip() else "talk")
        blocks: list[str] = []
        orig_ts: str | None = None
        for ent in entries:
            if orig_ts is None:
                orig_ts = ent.get("occurred_start") or ent.get("created_at")
            seg_texts = [str(s.get("content") or "").strip() for s in (ent.get("segments") or []) if str(s.get("content") or "").strip()]
            if seg_texts:
                blocks.append("\n\n".join(seg_texts))
        full_content = "\n\n---\n\n".join(blocks).strip() or str(detail.get("title") or "").strip()
        if not full_content:
            raise ValidationError("Trash item has no text content to transfer.", code="empty_content")

        write_res = service.postcard(
            action="write",
            channel=eff_channel,
            content=full_content,
            sensitivity=eff_sens,
            idempotency_key=f"trash_transfer_pc:{item_type}:{detail['id']}",
            now=orig_ts or now_str,
        )
        pc = write_res["postcard"]
        if archived:
            arch_res = service.postcard(
                action="archive",
                postcard_id=pc["id"],
                include_dark=(include_dark or pc["sensitivity"] == "dark"),
                now=now_str,
            )
            pc = arch_res["postcard"]

        dashboard_purge_trash_item(
            service,
            item_type=item_type,
            item_id=detail["id"],
            include_dark=(include_dark or eff_sens == "dark"),
        )

        return {
            "ok": True,
            "destination": "postcard",
            "postcard": pc,
            "purged_id": detail["id"],
        }

    # destination == "topic"
    cleaned_topic = topic_doc_id.strip() if isinstance(topic_doc_id, str) else ""
    if not cleaned_topic:
        raise ValidationError("topic_doc_id is required when destination='topic'", code="missing_topic_doc_id")

    with service.db.read_conn() as conn:
        target_doc = service._find_doc(conn, cleaned_topic)
        if target_doc is None or target_doc["deleted_at"] is not None or target_doc["doc_type"] != "topic":
            raise NotFoundError(f"Topic bucket not found: {cleaned_topic}", code="doc_not_found")
        if not include_dark and target_doc["fixed_sensitivity"] == "dark":
            raise NotFoundError(f"Topic bucket not found: {cleaned_topic}", code="doc_not_found")
        target_slug = str(target_doc["slug"])
        target_id = str(target_doc["id"])
        target_fixed_sens = target_doc["fixed_sensitivity"]
        target_title = str(target_doc["title"])

    source_has_dark = eff_sens == "dark" or any(
        s.get("sensitivity") == "dark"
        for ent in entries
        for s in (ent.get("segments") or [])
        if str(s.get("content") or "").strip()
    )
    if source_has_dark and target_fixed_sens != "dark" and not confirm_upgrade_dark:
        raise PermissionDeniedError(
            (
                f"Target topic bucket '{target_title}' is not dark-locked. "
                "Transferring dark content will permanently lock the entire topic bucket as dark. "
                "Pass confirm_upgrade_dark=True to confirm."
            ),
            code="dark_topic_upgrade_confirmation_required",
        )

    created_entry_ids: list[str] = []
    for ent in entries:
        segs = [
            {
                "content": str(s.get("content") or ""),
                "sensitivity": "dark" if (eff_sens == "dark" or s.get("sensitivity") == "dark") else "light",
            }
            for s in (ent.get("segments") or [])
            if str(s.get("content") or "").strip()
        ]
        if not segs:
            continue
        ink_res = service.ink(
            target_type="topic",
            target_id=target_slug,
            occurred_start=ent.get("occurred_start") or ent.get("created_at"),
            segments=segs,
            allow_duplicate=True,
        )
        created_entry_ids.append(str(ink_res["entry_id"]))

    if not created_entry_ids:
        raise ValidationError("Trash item has no text content to transfer.", code="empty_content")

    dashboard_purge_trash_item(
        service,
        item_type=item_type,
        item_id=detail["id"],
        include_dark=(include_dark or eff_sens == "dark"),
    )

    return {
        "ok": True,
        "destination": "topic",
        "topic_doc_id": target_id,
        "topic_slug": target_slug,
        "created_entry_ids": created_entry_ids,
        "purged_id": detail["id"],
    }


def dashboard_migrate_trash_ob_letters_to_postcards(
    service: RosemaryService,
    *,
    dry_run: bool = True,
    channel: str = "talk",
    archived: bool = True,
    include_dark: bool = False,
) -> dict[str, Any]:
    """Batch-transfer ONLY OB `letters`-layer entries currently in trash into Postcards (never touches buckets or regular diaries)."""
    eff_channel = (channel.strip().lower() if isinstance(channel, str) and channel.strip() else "talk")
    dark_clause = (
        ""
        if include_dark
        else "AND e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
    )
    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT e.id AS entry_id, e.raw_segments_json, e.has_dark, e.occurred_start, e.created_at,
                   d.diary_date, d.fixed_sensitivity, d.title AS doc_title
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.deleted_at IS NOT NULL
              AND d.deleted_at IS NULL
              AND d.doc_type != 'topic'
              AND d.doc_type != 'boot'
              AND (
                  e.idempotency_key LIKE 'ob_migrate:letter\\_%' ESCAPE '\\'
                  OR e.meta_json LIKE '%"ob_letter"%'
                  OR e.meta_json LIKE '%"ob_source_layer": "letters"%'
                  OR e.meta_json LIKE '%"ob_source_layer":"letters"%'
              )
              {dark_clause}
            ORDER BY COALESCE(e.occurred_start, e.created_at) ASC, e.id ASC
            """
        ).fetchall()

    if dry_run:
        samples: list[dict[str, Any]] = []
        for r in rows[:8]:
            segs = _filter_segments_by_scope(
                _parse_json_list(r["raw_segments_json"]),
                include_dark=include_dark,
                dark_only=False,
            )
            first_text = str(segs[0].get("content") or "") if segs else ""
            is_dark = int(r["has_dark"]) == 1 or r["fixed_sensitivity"] == "dark"
            samples.append(
                {
                    "entry_id": str(r["entry_id"]),
                    "title": str(r["doc_title"] or ""),
                    "diary_date": r["diary_date"],
                    "occurred_start": r["occurred_start"] or r["created_at"],
                    "sensitivity": "dark" if is_dark else "light",
                    "preview": _compact(first_text, 100),
                }
            )
        return {
            "ok": True,
            "dry_run": True,
            "count": len(rows),
            "channel": eff_channel,
            "archived": bool(archived),
            "samples": samples,
        }

    _, now_str = service._resolve_now(None)
    migrated_count = 0
    for r in rows:
        eid = str(r["entry_id"])
        is_dark = int(r["has_dark"]) == 1 or r["fixed_sensitivity"] == "dark"
        eff_sens = "dark" if is_dark else "light"
        segs = _filter_segments_by_scope(
            _parse_json_list(r["raw_segments_json"]),
            include_dark=include_dark,
            dark_only=False,
        )
        texts = [str(s.get("content") or "").strip() for s in segs if str(s.get("content") or "").strip()]
        content = "\n\n".join(texts).strip()
        if not content:
            dashboard_purge_trash_item(
                service,
                item_type="entry",
                item_id=eid,
                include_dark=(include_dark or eff_sens == "dark"),
            )
            continue
        orig_ts = r["occurred_start"] or r["created_at"] or now_str
        write_res = service.postcard(
            action="write",
            channel=eff_channel,
            content=content,
            sensitivity=eff_sens,
            idempotency_key=f"trash_ob_letter_pc:{eid}",
            now=orig_ts,
        )
        pc = write_res["postcard"]
        if archived:
            service.postcard(
                action="archive",
                postcard_id=pc["id"],
                include_dark=(include_dark or pc["sensitivity"] == "dark"),
                now=now_str,
            )
        dashboard_purge_trash_item(
            service,
            item_type="entry",
            item_id=eid,
            include_dark=(include_dark or eff_sens == "dark"),
        )
        migrated_count += 1

    return {
        "ok": True,
        "dry_run": False,
        "migrated_count": migrated_count,
        "channel": eff_channel,
        "archived": bool(archived),
    }


def dashboard_purge_trash_item(
    service: RosemaryService,
    *,
    item_type: str,
    item_id: str,
    include_dark: bool = False,
) -> dict[str, Any]:
    if item_type not in ("entry", "doc"):
        raise ValidationError(
            f"item_type must be 'entry' or 'doc', got {item_type!r}",
            code="invalid_item_type",
        )
    cleaned_id = item_id.strip() if isinstance(item_id, str) else ""
    if not cleaned_id:
        raise ValidationError("item_id is required", code="missing_item_id")

    with service.db.read_conn() as conn:
        if item_type == "entry":
            entry, doc = service._find_entry_with_doc(conn, cleaned_id)
            is_dark = int(entry["has_dark"]) == 1 or doc["fixed_sensitivity"] == "dark"
            if not include_dark and is_dark:
                raise NotFoundError(f"Trash item not found: {cleaned_id}", code="entry_not_found")
            if entry["deleted_at"] is None:
                raise ValidationError(
                    f"Entry {cleaned_id} is not in trash; soft-delete it before purging.",
                    code="not_in_trash",
                )
            target_id = str(entry["id"])
        else:
            doc = service._find_doc(conn, cleaned_id)
            if doc is None:
                raise NotFoundError(f"Trash document not found: {cleaned_id}", code="doc_not_found")
            has_dark_entry = conn.execute(
                "SELECT 1 FROM entries WHERE doc_id = ? AND has_dark = 1 LIMIT 1",
                (doc["id"],),
            ).fetchone() is not None
            is_dark = doc["fixed_sensitivity"] == "dark" or has_dark_entry
            if not include_dark and is_dark:
                raise NotFoundError(f"Trash document not found: {cleaned_id}", code="doc_not_found")
            if doc["deleted_at"] is None:
                raise ValidationError(
                    f"Document {doc['slug']} is not in trash; soft-delete it before purging.",
                    code="not_in_trash",
                )
            target_id = str(doc["id"])

    if item_type == "entry":
        return service.purge_entry(target_id)
    return service.purge_doc(target_id)


# ---------------------------------------------------------------------------
# 13b. Settings — Queue Status & Retry
# ---------------------------------------------------------------------------


def _inspect_job_visibility(
    conn: sqlite3.Connection,
    job_row: sqlite3.Row,
    *,
    include_dark: bool,
) -> tuple[bool, dict[str, Any]]:
    """Return `(is_visible, enriched_meta)` enforcing strict dark isolation on jobs."""
    payload = _parse_json_dict(job_row["payload_json"])
    job_type = str(job_row["job_type"])
    entry_id: str | None = None
    doc_id: str | None = None
    title: str = job_type

    if job_type == "refresh_summary":
        track = str(payload.get("track") or "light")
        period_key = str(payload.get("period_key") or "")
        granularity = str(payload.get("granularity") or "day")
        if not include_dark and track == "full":
            return False, {}
        title = f"{granularity}:{period_key} ({track})"
        if granularity == "day" and period_key:
            doc_id = f"diary:{period_key}"
    elif job_type == "derive_entry":
        eid = payload.get("entry_id")
        if isinstance(eid, str) and eid.strip():
            entry_id = eid.strip()
            erow = conn.execute(
                """
                SELECT e.has_dark, e.doc_id, d.title, d.slug, d.fixed_sensitivity
                FROM entries e
                JOIN documents d ON d.id = e.doc_id
                WHERE e.id = ?
                """,
                (entry_id,),
            ).fetchone()
            if erow is not None:
                is_dark = int(erow["has_dark"]) == 1 or erow["fixed_sensitivity"] == "dark"
                if not include_dark and is_dark:
                    return False, {}
                doc_id = str(erow["doc_id"])
                title = str(erow["title"] or erow["slug"] or entry_id)
    elif job_type == "backfill_embeddings":
        title = "补齐缺失向量"

    return True, {"entry_id": entry_id, "doc_id": doc_id, "title": title}


def dashboard_queue_status(
    service: RosemaryService,
    *,
    include_dark: bool = False,
) -> dict[str, Any]:
    counts = {"pending": 0, "running": 0, "done": 0, "failed": 0}
    failed_jobs: list[dict[str, Any]] = []

    with service.db.read_conn() as conn:
        job_rows = conn.execute(
            "SELECT * FROM jobs ORDER BY updated_at DESC, id ASC"
        ).fetchall()

        for jr in job_rows:
            visible, meta = _inspect_job_visibility(conn, jr, include_dark=include_dark)
            if not visible:
                continue
            status = str(jr["status"])
            if status in counts:
                counts[status] += 1
            if status == "failed":
                failed_jobs.append(
                    {
                        "job_id": str(jr["id"]),
                        "job_type": str(jr["job_type"]),
                        "entry_id": meta.get("entry_id"),
                        "doc_id": meta.get("doc_id"),
                        "title": meta.get("title"),
                        "attempts": int(jr["attempts"]),
                        "max_attempts": int(jr["max_attempts"]),
                        "last_error": jr["last_error"],
                        "updated_at": str(jr["updated_at"]),
                    }
                )

        dark_clause = (
            ""
            if include_dark
            else "AND e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
        )
        ready_entries = int(
            conn.execute(
                f"""
                SELECT COUNT(e.id) AS cnt
                FROM entries e
                JOIN documents d ON d.id = e.doc_id
                WHERE e.deleted_at IS NULL
                  AND d.deleted_at IS NULL
                  AND e.derivation_status = 'ready'
                  {dark_clause}
                """
            ).fetchone()["cnt"]
        )

    from rosemary.reindex import count_missing_embeddings

    embedding_status = count_missing_embeddings(service, include_dark=include_dark)

    return {
        "pending": counts["pending"],
        "running": counts["running"],
        "done": counts["done"],
        "failed": counts["failed"],
        "ready_entries": ready_entries,
        "failed_jobs": failed_jobs,
        "embedding_status": embedding_status,
    }


def dashboard_enqueue_embedding_backfill(
    service: RosemaryService,
    *,
    include_dark: bool = False,
) -> dict[str, Any]:
    embed_provider = service.embed_provider
    model_name = getattr(embed_provider, "model_name", None) if embed_provider is not None else None
    if embed_provider is None or not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError(
            "Embedding provider is not configured.",
            code="embed_not_configured",
        )

    from rosemary.reindex import count_missing_embeddings

    status = count_missing_embeddings(service, include_dark=include_dark)
    enqueued = False
    if int(status.get("missing_parts") or 0) > 0:
        _, now_str = service._resolve_now(None)
        with service.db.write_tx() as conn:
            existing = conn.execute(
                "SELECT status FROM jobs WHERE dedup_key = ?",
                ("backfill_embeddings:all",),
            ).fetchone()
            if existing is None or str(existing["status"]) not in ("pending", "running"):
                service._enqueue_job(
                    conn,
                    job_type="backfill_embeddings",
                    dedup_key="backfill_embeddings:all",
                    payload={"batch_size": 32, "max_parts_per_job": 128},
                    priority=0,
                    now_str=now_str,
                )
                enqueued = True
            elif str(existing["status"]) == "pending":
                conn.execute(
                    "UPDATE jobs SET priority = 0, next_run_at = ?, updated_at = ? WHERE dedup_key = ?",
                    (now_str, now_str, "backfill_embeddings:all"),
                )

    return {"ok": True, "enqueued": enqueued, **status}


def dashboard_reslice_recent_entries(
    service: RosemaryService,
    *,
    days: int = 35,
    include_dark: bool = False,
    only_rule_split: bool = True,
) -> dict[str, Any]:
    if not isinstance(days, int) or isinstance(days, bool) or days < 1 or days > 365:
        raise ValidationError(
            "days must be an integer between 1 and 365",
            code="invalid_days",
        )

    _, now_str = service._resolve_now(None)
    today_str = compute_diary_date(now_str, service.config.user_tz, service.config.day_cutoff)
    today_date = date.fromisoformat(today_str)
    cutoff_date = (today_date - timedelta(days=days)).isoformat()

    dark_clause = (
        ""
        if include_dark
        else "AND e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
    )
    if only_rule_split:
        part_filter_clause = (
            "EXISTS (SELECT 1 FROM parts p WHERE p.entry_id = e.id "
            "AND p.deleted_at IS NULL AND p.source IN ('rule_split', 'raw_fallback'))"
        )
    else:
        part_filter_clause = (
            "EXISTS (SELECT 1 FROM parts p WHERE p.entry_id = e.id "
            "AND p.deleted_at IS NULL AND p.source != 'verbatim_bypass')"
        )

    enqueued = 0
    with service.db.write_tx() as conn:
        matched = conn.execute(
            f"""
            SELECT e.id, e.version
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'diary'
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.diary_date IS NOT NULL
              AND d.diary_date >= ?
              AND d.diary_date <= ?
              {dark_clause}
              AND {part_filter_clause}
            ORDER BY d.diary_date DESC, e.seq ASC, e.id ASC
            """,
            (cutoff_date, today_str),
        ).fetchall()

        for row in matched:
            eid = str(row["id"])
            conn.execute(
                """
                UPDATE entries
                SET derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (now_str, eid),
            )
            service._enqueue_job(
                conn,
                job_type="derive_entry",
                dedup_key=f"derive_entry:{eid}",
                payload={
                    "entry_id": eid,
                    "expected_version": int(row["version"]),
                    "skip_conflict_check": True,
                },
                priority=5,
                now_str=now_str,
            )
            enqueued += 1

    return {
        "ok": True,
        "days": days,
        "cutoff_date": cutoff_date,
        "matched_entries": len(matched),
        "enqueued_jobs": enqueued,
    }


def dashboard_cleanup_ob_letters(
    service: RosemaryService,
    *,
    dry_run: bool = True,
    include_dark: bool = False,
) -> dict[str, Any]:
    dark_clause = (
        ""
        if include_dark
        else "AND e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
    )
    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT e.id AS entry_id, e.raw_segments_json, d.diary_date, e.occurred_start
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND d.doc_type != 'boot'
              AND (
                  e.idempotency_key LIKE 'ob_migrate:letter\\_%' ESCAPE '\\'
                  OR e.meta_json LIKE '%"ob_letter"%'
                  OR e.meta_json LIKE '%"ob_source_layer": "letters"%'
                  OR e.meta_json LIKE '%"ob_source_layer":"letters"%'
              )
              {dark_clause}
            ORDER BY COALESCE(d.diary_date, substr(e.occurred_start, 1, 10)) DESC, e.seq ASC, e.id ASC
            """
        ).fetchall()

    if dry_run:
        samples: list[dict[str, Any]] = []
        for r in rows[:10]:
            segs = _filter_segments_by_scope(
                _parse_json_list(r["raw_segments_json"]),
                include_dark=include_dark,
                dark_only=False,
            )
            first_text = str(segs[0].get("content") or "") if segs else ""
            samples.append(
                {
                    "entry_id": str(r["entry_id"]),
                    "diary_date": r["diary_date"],
                    "preview": _compact(first_text, 120),
                }
            )
        return {
            "ok": True,
            "dry_run": True,
            "count": len(rows),
            "samples": samples,
        }

    deleted_count = 0
    for r in rows:
        eid = str(r["entry_id"])
        service.mend(
            action="soft_delete",
            entry_id=eid,
            include_dark=include_dark,
            reason="dashboard_cleanup_duplicate_ob_letters",
        )
        deleted_count += 1

    return {
        "ok": True,
        "dry_run": False,
        "deleted_count": deleted_count,
    }


def dashboard_retry_queue(
    service: RosemaryService,
    *,
    job_id: str | None = None,
    entry_id: str | None = None,
    include_dark: bool = False,
) -> dict[str, Any]:
    cleaned_jid = job_id.strip() if isinstance(job_id, str) and job_id.strip() else None
    cleaned_eid = entry_id.strip() if isinstance(entry_id, str) and entry_id.strip() else None
    _, now_str = service._resolve_now(None)

    retried = 0
    with service.db.write_tx() as conn:
        if cleaned_jid is not None:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND status = 'failed'",
                (cleaned_jid,),
            ).fetchall()
            if not rows:
                raise NotFoundError(f"Failed job not found: {cleaned_jid}", code="job_not_found")
            vis, _ = _inspect_job_visibility(conn, rows[0], include_dark=include_dark)
            if not vis:
                raise NotFoundError(f"Failed job not found: {cleaned_jid}", code="job_not_found")
            target_jobs = rows
        elif cleaned_eid is not None:
            entry, doc = service._find_entry_with_doc(conn, cleaned_eid)
            if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Entry not found: {cleaned_eid}", code="entry_not_found")
            is_dark = int(entry["has_dark"]) == 1 or doc["fixed_sensitivity"] == "dark"
            if not include_dark and is_dark:
                raise NotFoundError(f"Entry not found: {cleaned_eid}", code="entry_not_found")

            rows = conn.execute(
                "SELECT * FROM jobs WHERE dedup_key = ? AND status = 'failed'",
                (f"derive_entry:{cleaned_eid}",),
            ).fetchall()
            target_jobs = rows
            if not target_jobs and entry["derivation_status"] == "failed":
                conn.execute(
                    """
                    UPDATE entries
                    SET derivation_status = 'pending',
                        derivation_attempts = 0,
                        derivation_error = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (now_str, cleaned_eid),
                )
                service._enqueue_job(
                    conn,
                    job_type="derive_entry",
                    dedup_key=f"derive_entry:{cleaned_eid}",
                    payload={
                        "entry_id": cleaned_eid,
                        "expected_version": int(entry["version"]),
                        "skip_conflict_check": False,
                    },
                    priority=1,
                    now_str=now_str,
                )
                retried += 1
        else:
            all_failed = conn.execute(
                "SELECT * FROM jobs WHERE status = 'failed' ORDER BY updated_at DESC"
            ).fetchall()
            target_jobs = []
            for jr in all_failed:
                vis, _ = _inspect_job_visibility(conn, jr, include_dark=include_dark)
                if vis:
                    target_jobs.append(jr)

        for jr in target_jobs:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'pending',
                    attempts = 0,
                    last_error = NULL,
                    next_run_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (now_str, now_str, jr["id"]),
            )
            if jr["job_type"] == "derive_entry":
                payload = _parse_json_dict(jr["payload_json"])
                eid = payload.get("entry_id")
                if isinstance(eid, str) and eid.strip():
                    conn.execute(
                        """
                        UPDATE entries
                        SET derivation_status = 'pending',
                            derivation_attempts = 0,
                            derivation_error = NULL,
                            updated_at = ?
                        WHERE id = ? AND deleted_at IS NULL
                        """,
                        (now_str, eid.strip()),
                    )
            retried += 1

    return {"ok": True, "retried_count": retried}


def dashboard_rebuild_recent_summaries(
    service: RosemaryService,
    *,
    days: int = 35,
    include_dark: bool = False,
) -> dict[str, Any]:
    if not isinstance(days, int) or isinstance(days, bool) or days < 1 or days > 365:
        raise ValidationError(
            "days must be an integer between 1 and 365",
            code="invalid_days",
        )
    from rosemary.summaries import mark_recent_summaries_for_rebuild

    tracks: tuple[str, ...] = ("light", "full") if include_dark else ("light",)
    res = mark_recent_summaries_for_rebuild(
        service.db,
        config=service.config,
        days=days,
        tracks=tracks,
    )
    return {"ok": True, **res}


# ---------------------------------------------------------------------------
# 13c. Settings — Markdown Export ZIP & OB Preview/Commit
# ---------------------------------------------------------------------------


def dashboard_export_markdown_zip(
    service: RosemaryService,
    *,
    include_dark: bool = False,
    include_archived: bool = True,
) -> bytes:
    with tempfile.TemporaryDirectory(prefix="rosemary_md_export_") as tmpdir:
        export_markdown(
            service,
            tmpdir,
            include_dark=include_dark,
            include_archived=include_archived,
            include_deleted=False,
        )
        root = Path(tmpdir)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(root).as_posix()
                    if not include_dark and rel.startswith("dark/"):
                        continue
                    zf.write(path, arcname=rel)
        return buf.getvalue()


def dashboard_ob_preview(
    service: RosemaryService,
    source_path: str | Path,
    *,
    split_mode: str = "rule",
    include_letters: bool = False,
) -> dict[str, Any]:
    return dry_run_ob_migration(
        source_path,
        service.config,
        split_mode=split_mode,
        include_letters=include_letters,
    )


def dashboard_ob_commit(
    service: RosemaryService,
    source_path: str | Path,
    *,
    split_mode: str = "rule",
    force_dark_ids: Iterable[str] | None = None,
    force_light_ids: Iterable[str] | None = None,
    skip_superseded: bool = False,
    archive_topics: bool | None = None,
    include_letters: bool = False,
) -> dict[str, Any]:
    return run_ob_migration(
        service,
        source_path,
        split_mode=split_mode,
        skip_superseded=skip_superseded,
        archive_topics=archive_topics,
        force_dark_ids=force_dark_ids,
        force_light_ids=force_light_ids,
        embed_provider=service.embed_provider,
        include_letters=include_letters,
    )
