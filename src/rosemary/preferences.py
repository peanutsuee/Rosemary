"""Zero-vector deterministic preference / taboo notes parsing, caching, and matching (v1.1)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from typing import Any

from rosemary.db import Database

# Matches lines such as:
#   - [忌口] 不吃香菜和折耳根 | 触发词: 香菜, 折耳根
#   - [雷区] 不要提某件事 | 触发词：某件事、旧事
#   不吃香菜 | 触发词: 香菜
_PREF_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:(?:\[([^\]]+)\]|【([^】]+)】)\s*)?(.+?)\s*(?:[|｜]\s*)?触发词\s*[:：]\s*(.+?)\s*$"
)
_TRIGGER_SPLIT_RE = re.compile(r"[,，、;；/／|｜]+")
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")


def _trigger_matches(trigger: str, folded_query: str) -> bool:
    """Match a trigger against casefolded query, enforcing ASCII alnum boundaries on ASCII edges.

    Uses ASCII lookarounds (`(?<![A-Za-z0-9_])` / `(?![A-Za-z0-9_])`) instead of `\\b` so
    short ASCII triggers like "ai" or "go" do not false-match inside "said"/"email"/"good",
    while still matching seamlessly next to CJK text like "聊聊ai" or "找Tom吃饭".
    """
    trigger_folded = trigger.casefold()
    if not trigger_folded:
        return False
    need_left = _ASCII_WORD_CHAR_RE.fullmatch(trigger_folded[0]) is not None
    need_right = _ASCII_WORD_CHAR_RE.fullmatch(trigger_folded[-1]) is not None
    if not need_left and not need_right:
        return trigger_folded in folded_query
    prefix = "(?<![A-Za-z0-9_])" if need_left else ""
    suffix = "(?![A-Za-z0-9_])" if need_right else ""
    return re.search(f"{prefix}{re.escape(trigger_folded)}{suffix}", folded_query) is not None


@dataclass(frozen=True)
class PreferenceNote:
    """A deterministic preference/taboo reminder note matched by literal trigger substring."""

    category: str
    description: str
    triggers: tuple[str, ...]
    sensitivity: str
    source_type: str
    source_id: str
    raw_line: str


# In-memory cache keyed by (db_cache_key, include_dark) -> (watermark_tuple, notes_tuple)
_PREF_CACHE_LOCK = threading.RLock()
_PREF_CACHE: dict[tuple[str, bool], tuple[tuple[Any, ...], tuple[PreferenceNote, ...]]] = {}


def clear_preference_notes_cache() -> None:
    """Clear the in-memory preference notes cache (useful for diagnostics/tests)."""
    with _PREF_CACHE_LOCK:
        _PREF_CACHE.clear()


def parse_preference_lines(
    text: str,
    *,
    sensitivity: str,
    source_type: str,
    source_id: str,
    default_category: str = "偏好",
) -> list[PreferenceNote]:
    """Parse `- [类别] 说明 | 触发词: 词1, 词2` lines from text into PreferenceNote items.

    Lines without an explicit `触发词:` marker are ignored so ordinary boot/bookmark prose
    never triggers false positives.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    notes: list[PreferenceNote] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "触发词" not in line:
            continue
        match = _PREF_LINE_RE.match(line)
        if match is None:
            continue

        cat_raw = match.group(1) or match.group(2) or default_category
        category = cat_raw.strip() or default_category
        description = match.group(3).strip().rstrip("|｜").strip()
        triggers_raw = match.group(4).strip()
        if not description or not triggers_raw:
            continue

        triggers: list[str] = []
        seen: set[str] = set()
        for piece in _TRIGGER_SPLIT_RE.split(triggers_raw):
            cleaned = piece.strip()
            if not cleaned:
                continue
            folded = cleaned.casefold()
            if folded not in seen:
                seen.add(folded)
                triggers.append(cleaned)

        if not triggers:
            continue

        notes.append(
            PreferenceNote(
                category=category,
                description=description,
                triggers=tuple(triggers),
                sensitivity=sensitivity,
                source_type=source_type,
                source_id=source_id,
                raw_line=line,
            )
        )
    return notes


def _db_cache_key(db: Database) -> str:
    if db.db_path == ":memory:":
        return f"memory:{id(db)}"
    return str(db.db_path)


def _compute_watermark(conn: sqlite3.Connection, *, include_dark: bool) -> tuple[Any, ...]:
    """Compute an updated_at watermark strictly honoring light/dark isolation."""
    boot_light = conn.execute(
        """
        SELECT
            COUNT(e.id) AS cnt,
            COALESCE(SUM(e.version), 0) AS ver_sum,
            COALESCE(MAX(e.updated_at), '') AS max_e,
            COALESCE(MAX(d.updated_at), '') AS max_d
        FROM entries e
        JOIN documents d ON d.id = e.doc_id
        WHERE d.doc_type = 'boot'
          AND d.slug IN ('boot:preferences', 'boot:people')
          AND d.fixed_sensitivity = 'light'
          AND d.deleted_at IS NULL
          AND e.deleted_at IS NULL
        """
    ).fetchone()

    bm_light = conn.execute(
        """
        SELECT
            COUNT(id) AS cnt,
            COALESCE(MAX(updated_at), '') AS max_u
        FROM bookmarks
        WHERE closed_at IS NULL
          AND sensitivity = 'light'
        """
    ).fetchone()

    bml_light = conn.execute(
        """
        SELECT
            COUNT(bl.id) AS cnt,
            COALESCE(MAX(bl.created_at), '') AS max_c
        FROM bookmark_logs bl
        JOIN bookmarks b ON b.id = bl.bookmark_id
        WHERE b.closed_at IS NULL
          AND b.sensitivity = 'light'
          AND bl.sensitivity = 'light'
        """
    ).fetchone()

    wm: list[Any] = [
        int(boot_light["cnt"]),
        int(boot_light["ver_sum"]),
        str(boot_light["max_e"]),
        str(boot_light["max_d"]),
        int(bm_light["cnt"]),
        str(bm_light["max_u"]),
        int(bml_light["cnt"]),
        str(bml_light["max_c"]),
    ]

    if include_dark:
        boot_dark = conn.execute(
            """
            SELECT
                COUNT(e.id) AS cnt,
                COALESCE(SUM(e.version), 0) AS ver_sum,
                COALESCE(MAX(e.updated_at), '') AS max_e,
                COALESCE(MAX(d.updated_at), '') AS max_d
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'boot'
              AND d.slug = 'boot:intimate'
              AND d.fixed_sensitivity = 'dark'
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
            """
        ).fetchone()

        bm_dark = conn.execute(
            """
            SELECT
                COUNT(id) AS cnt,
                COALESCE(MAX(updated_at), '') AS max_u
            FROM bookmarks
            WHERE closed_at IS NULL
              AND sensitivity = 'dark'
            """
        ).fetchone()

        bml_dark = conn.execute(
            """
            SELECT
                COUNT(bl.id) AS cnt,
                COALESCE(MAX(bl.created_at), '') AS max_c
            FROM bookmark_logs bl
            JOIN bookmarks b ON b.id = bl.bookmark_id
            WHERE b.closed_at IS NULL
              AND (b.sensitivity = 'dark' OR bl.sensitivity = 'dark')
            """
        ).fetchone()

        wm.extend(
            [
                int(boot_dark["cnt"]),
                int(boot_dark["ver_sum"]),
                str(boot_dark["max_e"]),
                str(boot_dark["max_d"]),
                int(bm_dark["cnt"]),
                str(bm_dark["max_u"]),
                int(bml_dark["cnt"]),
                str(bml_dark["max_c"]),
            ]
        )

    return tuple(wm)


def _load_notes_from_conn(conn: sqlite3.Connection, *, include_dark: bool) -> tuple[PreferenceNote, ...]:
    notes: list[PreferenceNote] = []

    # 1. Light boot:preferences & boot:people (always eligible)
    light_boot_rows = conn.execute(
        """
        SELECT d.slug, e.raw_segments_json
        FROM entries e
        JOIN documents d ON d.id = e.doc_id
        WHERE d.doc_type = 'boot'
          AND d.slug IN ('boot:preferences', 'boot:people')
          AND d.fixed_sensitivity = 'light'
          AND d.deleted_at IS NULL
          AND e.deleted_at IS NULL
        ORDER BY d.slug ASC, e.seq ASC
        """
    ).fetchall()
    for row in light_boot_rows:
        slug = str(row["slug"])
        default_category = "人物" if slug == "boot:people" else "偏好"
        try:
            segs = json.loads(row["raw_segments_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        for seg in segs:
            if isinstance(seg, dict) and seg.get("sensitivity") == "light":
                notes.extend(
                    parse_preference_lines(
                        str(seg.get("content") or ""),
                        sensitivity="light",
                        source_type="boot",
                        source_id=slug,
                        default_category=default_category,
                    )
                )

    # 2. Dark boot:intimate (STRICTLY only when include_dark=True)
    if include_dark:
        dark_boot_rows = conn.execute(
            """
            SELECT d.slug, e.raw_segments_json
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.doc_type = 'boot'
              AND d.slug = 'boot:intimate'
              AND d.fixed_sensitivity = 'dark'
              AND d.deleted_at IS NULL
              AND e.deleted_at IS NULL
            ORDER BY e.seq ASC
            """
        ).fetchall()
        for row in dark_boot_rows:
            try:
                segs = json.loads(row["raw_segments_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            for seg in segs:
                if isinstance(seg, dict):
                    notes.extend(
                        parse_preference_lines(
                            str(seg.get("content") or ""),
                            sensitivity="dark",
                            source_type="boot",
                            source_id="boot:intimate",
                        )
                    )

    # 3. Active bookmarks (and their logs) carrying explicit `触发词:` markers
    bm_sens_clause = "" if include_dark else "AND sensitivity = 'light'"
    bm_rows = conn.execute(
        f"""
        SELECT id, title, sensitivity
        FROM bookmarks
        WHERE closed_at IS NULL
          {bm_sens_clause}
        ORDER BY updated_at DESC, id ASC
        """
    ).fetchall()

    for bm in bm_rows:
        bm_id = str(bm["id"])
        bm_sens = str(bm["sensitivity"])
        notes.extend(
            parse_preference_lines(
                str(bm["title"] or ""),
                sensitivity=bm_sens,
                source_type="bookmark",
                source_id=bm_id,
            )
        )
        log_sens_clause = "" if include_dark else "AND sensitivity = 'light'"
        log_rows = conn.execute(
            f"""
            SELECT content, sensitivity
            FROM bookmark_logs
            WHERE bookmark_id = ?
              {log_sens_clause}
            ORDER BY created_at ASC, id ASC
            """,
            (bm_id,),
        ).fetchall()
        for lrow in log_rows:
            eff_sens = "dark" if (bm_sens == "dark" or lrow["sensitivity"] == "dark") else "light"
            if not include_dark and eff_sens == "dark":
                continue
            notes.extend(
                parse_preference_lines(
                    str(lrow["content"] or ""),
                    sensitivity=eff_sens,
                    source_type="bookmark",
                    source_id=bm_id,
                )
            )

    return tuple(notes)


def get_cached_preference_notes(
    db: Database,
    *,
    include_dark: bool = False,
) -> tuple[PreferenceNote, ...]:
    """Load preference/taboo notes with in-memory `updated_at` watermark caching."""
    cache_key = (_db_cache_key(db), bool(include_dark))
    with db.read_conn() as conn:
        watermark = _compute_watermark(conn, include_dark=bool(include_dark))
        with _PREF_CACHE_LOCK:
            cached = _PREF_CACHE.get(cache_key)
            if cached is not None and cached[0] == watermark:
                return cached[1]
        notes = _load_notes_from_conn(conn, include_dark=bool(include_dark))
    with _PREF_CACHE_LOCK:
        _PREF_CACHE[cache_key] = (watermark, notes)
    return notes


def match_preference_notes(
    db: Database,
    query: str,
    *,
    include_dark: bool = False,
) -> list[dict[str, Any]]:
    """Zero-vector, zero-LLM case-insensitive literal trigger match over cached preference notes.

    When `include_dark=False`, dark notes (`boot:intimate` and dark bookmarks) are NEVER read.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    folded_query = query.casefold()
    notes = get_cached_preference_notes(db, include_dark=bool(include_dark))
    if not notes:
        return []

    hits: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for note in notes:
        if not include_dark and note.sensitivity == "dark":
            continue
        matched_triggers = [t for t in note.triggers if _trigger_matches(t, folded_query)]
        if not matched_triggers:
            continue
        dedup_key = (note.category, note.description, note.sensitivity)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        hits.append(
            {
                "category": note.category,
                "description": note.description,
                "matched_triggers": matched_triggers,
                "triggers": list(note.triggers),
                "sensitivity": note.sensitivity,
                "source_type": note.source_type,
                "source_id": note.source_id,
            }
        )
    return hits
