"""Core domain service layer for Rosemary (ink, leaf, mend, trash & purge)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
import uuid
from collections import deque
from datetime import datetime, timedelta
from typing import Any

from rosemary.config import RosemaryConfig
from rosemary.db import Database
from rosemary.errors import (
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    ValidationError,
)
from rosemary.sensitivity import SensitivityScanner
from rosemary.time_utils import (
    compute_diary_date,
    get_zoneinfo,
    iso_week_key,
    monday_of,
    parse_iso,
    to_user_tz,
)
from rosemary.tokenizer import ChineseTokenizer

_VALID_DOC_TYPES = frozenset({"diary", "topic", "boot"})
_VALID_AUTHORS = frozenset({"user_quote", "assistant", "human_edit", "mixed"})
_VALID_SENSITIVITIES = frozenset({"light", "dark"})
_VALID_DOC_STATUSES = frozenset({"active", "archived"})
_VALID_LEAF_ACTIONS = frozenset({"get_doc", "list_docs", "get_entry", "derivation_status"})
_VALID_MEND_ACTIONS = frozenset(
    {
        "patch_entry",
        "edit_entry",
        "undo_entry",
        "set_sensitivity",
        "soft_delete",
        "restore",
        "set_doc_status",
        "retry_derivation",
    }
)

_NORMAL_REVISION_LIMIT = 5
_BOOT_MIN_REVISIONS = 30
_BOOT_MIN_RETENTION_DAYS = 90
_DEDUP_WINDOW_SECONDS = 300


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class RosemaryService:
    """Unified transactional domain service for Rosemary MCP tools, HTTP API, and CLI."""

    def __init__(
        self,
        config: RosemaryConfig,
        db: Database | None = None,
        scanner: SensitivityScanner | None = None,
        tokenizer: ChineseTokenizer | None = None,
    ) -> None:
        self.config = config
        self.db = db if db is not None else Database(config.db_path, user_tz=config.user_tz)
        self.db.init_db()
        self.scanner = (
            scanner
            if scanner is not None
            else SensitivityScanner(wordlist_path=config.sensitive_wordlist_path)
        )
        self.tokenizer = tokenizer if tokenizer is not None else ChineseTokenizer()

    # ------------------------------------------------------------------
    # Time, normalization, and hashing helpers
    # ------------------------------------------------------------------

    def _resolve_now(self, now: str | datetime | None = None) -> tuple[datetime, str]:
        if now is None or now == "":
            dt = datetime.now(get_zoneinfo(self.config.user_tz))
        else:
            try:
                dt = to_user_tz(now, self.config.user_tz)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"Invalid timestamp: {now!r}", code="invalid_timestamp") from exc
        return dt, dt.isoformat(timespec="seconds")

    def _normalize_timestamp_preserve_offset(self, ts: str | datetime) -> str:
        try:
            dt = parse_iso(ts, default_tz=self.config.user_tz)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"Invalid ISO8601 timestamp: {ts!r}", code="invalid_timestamp") from exc
        return dt.isoformat(timespec="seconds")

    @staticmethod
    def _normalize_slug(doc_type: str, target_id: str | None) -> str:
        if not target_id or not isinstance(target_id, str) or not target_id.strip():
            raise ValidationError(
                f"target_id is required for target_type={doc_type!r}",
                code="missing_target_id",
            )
        cleaned = target_id.strip()
        prefix = f"{doc_type}:"
        if cleaned.startswith(prefix):
            suffix = cleaned[len(prefix) :].strip()
            if not suffix:
                raise ValidationError(
                    f"target_id must have a non-empty name after {prefix!r}",
                    code="invalid_target_id",
                )
            return f"{prefix}{suffix}"
        if ":" in cleaned:
            raise ValidationError(
                f"target_id {cleaned!r} has unexpected prefix for target_type={doc_type!r}",
                code="invalid_target_id",
            )
        return f"{prefix}{cleaned}"

    @staticmethod
    def _normalize_segments(segments: Any) -> list[dict[str, Any]]:
        if not isinstance(segments, list) or len(segments) == 0:
            raise ValidationError("segments must be a non-empty list", code="invalid_segments")

        normalized: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, raw in enumerate(segments):
            if not isinstance(raw, dict):
                raise ValidationError(
                    f"segment at index {idx} must be a dict",
                    code="invalid_segments",
                )
            content = raw.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValidationError(
                    f"segment at index {idx} must have non-empty string 'content'",
                    code="invalid_segment_content",
                )
            sensitivity = raw.get("sensitivity")
            if sensitivity not in _VALID_SENSITIVITIES:
                raise ValidationError(
                    f"segment at index {idx} sensitivity must be 'light' or 'dark', got {sensitivity!r}",
                    code="invalid_sensitivity",
                )
            raw_seg_id = raw.get("seg_id")
            if raw_seg_id is None or (isinstance(raw_seg_id, str) and not raw_seg_id.strip()):
                seg_id = f"seg_{idx + 1}"
            elif isinstance(raw_seg_id, str):
                seg_id = raw_seg_id.strip()
            else:
                raise ValidationError(
                    f"segment at index {idx} seg_id must be a string",
                    code="invalid_seg_id",
                )
            if seg_id in seen_ids:
                raise ValidationError(
                    f"Duplicate seg_id {seg_id!r} in segments",
                    code="duplicate_seg_id",
                )
            seen_ids.add(seg_id)

            normalized.append(
                {
                    "seg_id": seg_id,
                    "content": content,
                    "sensitivity": sensitivity,
                    "verbatim": bool(raw.get("verbatim", False)),
                    "playful": bool(raw.get("playful", False)),
                    "keep_longer": bool(raw.get("keep_longer", False)),
                }
            )
        return normalized

    @staticmethod
    def _compute_content_sha256(
        *,
        target_type: str,
        slug: str,
        author: str,
        segments: list[dict[str, Any]],
    ) -> str:
        canonical = {
            "target_type": target_type,
            "slug": slug,
            "author": author,
            "segments": [
                {
                    "content": seg["content"],
                    "sensitivity": seg["sensitivity"],
                    "verbatim": bool(seg.get("verbatim", False)),
                    "playful": bool(seg.get("playful", False)),
                    "keep_longer": bool(seg.get("keep_longer", False)),
                }
                for seg in segments
            ],
        }
        encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _apply_sensitivity_guard(
        self,
        *,
        doc_type: str,
        doc_slug: str,
        fixed_sensitivity: str | None,
        segments: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Enforce boot fixed single-sensitivity and explicit-wordlist hard floor."""
        checked = copy.deepcopy(segments)
        auto_upgraded: list[dict[str, Any]] = []

        if doc_type == "boot":
            assert fixed_sensitivity in _VALID_SENSITIVITIES
            for seg in checked:
                if seg["sensitivity"] != fixed_sensitivity:
                    raise ValidationError(
                        f"Boot document '{doc_slug}' enforces fixed_sensitivity='{fixed_sensitivity}', "
                        f"but segment '{seg['seg_id']}' has sensitivity='{seg['sensitivity']}'.",
                        code="boot_sensitivity_mismatch",
                        details={
                            "doc_slug": doc_slug,
                            "seg_id": seg["seg_id"],
                            "fixed_sensitivity": fixed_sensitivity,
                            "actual_sensitivity": seg["sensitivity"],
                        },
                    )
                if fixed_sensitivity == "light":
                    matched = self.scanner.scan(seg["content"])
                    if matched:
                        raise ValidationError(
                            f"Explicit/intimate terms {matched} detected in light boot document "
                            f"'{doc_slug}'. Store intimate preferences in 'boot:intimate' instead.",
                            code="boot_explicit_content_rejected",
                            details={
                                "doc_slug": doc_slug,
                                "seg_id": seg["seg_id"],
                                "matched_terms": matched,
                                "suggested_target": "boot:intimate",
                            },
                        )
            return checked, auto_upgraded

        # diary / topic: hard floor upgrades matching light segments to dark in the same tx.
        for seg in checked:
            if seg["sensitivity"] == "light":
                matched = self.scanner.scan(seg["content"])
                if matched:
                    seg["sensitivity"] = "dark"
                    auto_upgraded.append(
                        {
                            "seg_id": seg["seg_id"],
                            "matched_terms": matched,
                        }
                    )
        return checked, auto_upgraded

    # ------------------------------------------------------------------
    # Low-level SQL helpers (run inside caller's write_tx / read_conn)
    # ------------------------------------------------------------------

    @staticmethod
    def _find_doc(conn: sqlite3.Connection, doc_ref: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM documents WHERE id = ? OR slug = ? LIMIT 1",
            (doc_ref, doc_ref),
        ).fetchone()

    @staticmethod
    def _find_entry_with_doc(
        conn: sqlite3.Connection,
        entry_id: str,
    ) -> tuple[sqlite3.Row, sqlite3.Row]:
        entry = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
        if entry is None:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (entry["doc_id"],)).fetchone()
        if doc is None:
            raise NotFoundError(f"Parent document not found for entry: {entry_id}", code="doc_not_found")
        return entry, doc

    @staticmethod
    def _enqueue_job(
        conn: sqlite3.Connection,
        *,
        job_type: str,
        dedup_key: str,
        payload: dict[str, Any],
        priority: int,
        now_str: str,
        max_attempts: int = 3,
    ) -> None:
        job_id = _new_id("job")
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        conn.execute(
            """
            INSERT INTO jobs (
                id, job_type, dedup_key, payload_json, priority,
                status, attempts, max_attempts, next_run_at, last_error,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?, NULL, ?, ?)
            ON CONFLICT(dedup_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                priority     = MIN(jobs.priority, excluded.priority),
                status       = 'pending',
                attempts     = 0,
                last_error   = NULL,
                next_run_at  = excluded.next_run_at,
                updated_at   = excluded.updated_at
            """,
            (job_id, job_type, dedup_key, payload_json, priority, max_attempts, now_str, now_str, now_str),
        )

    @staticmethod
    def _delete_pending_job(conn: sqlite3.Connection, dedup_key: str) -> None:
        conn.execute(
            "DELETE FROM jobs WHERE dedup_key = ? AND status IN ('pending', 'failed')",
            (dedup_key,),
        )

    def _insert_immediate_parts(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str,
        doc_id: str,
        segments: list[dict[str, Any]],
        now_str: str,
    ) -> list[str]:
        part_ids: list[str] = []
        for idx, seg in enumerate(segments):
            part_id = _new_id("prt")
            source = "verbatim_bypass" if seg["verbatim"] else "raw_fallback"
            conn.execute(
                """
                INSERT INTO parts (
                    id, entry_id, doc_id, seg_id, part_index, source, content,
                    sensitivity, is_verbatim, is_playful, keep_longer,
                    superseded_at, superseded_by_part_id, supersede_reason,
                    deleted_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?)
                """,
                (
                    part_id,
                    entry_id,
                    doc_id,
                    seg["seg_id"],
                    idx,
                    source,
                    seg["content"],
                    seg["sensitivity"],
                    int(bool(seg["verbatim"])),
                    int(bool(seg["playful"])),
                    int(bool(seg["keep_longer"])),
                    now_str,
                ),
            )
            tokens = self.tokenizer.tokenize_for_fts(seg["content"])
            conn.execute(
                "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
                (part_id, tokens),
            )
            part_ids.append(part_id)
        return part_ids

    def _rebuild_entry_parts(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str,
        doc_id: str,
        segments: list[dict[str, Any]],
        now_str: str,
    ) -> list[str]:
        old_part_rows = conn.execute("SELECT id FROM parts WHERE entry_id = ?", (entry_id,)).fetchall()
        old_part_ids = [row["id"] for row in old_part_rows]
        if old_part_ids:
            placeholders = ",".join("?" for _ in old_part_ids)
            conn.execute(f"DELETE FROM parts_fts WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(f"DELETE FROM part_embeddings WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(
                f"DELETE FROM conflicts WHERE new_part_id IN ({placeholders}) OR existing_part_id IN ({placeholders})",
                old_part_ids + old_part_ids,
            )
            conn.execute("DELETE FROM parts WHERE entry_id = ?", (entry_id,))
        return self._insert_immediate_parts(
            conn,
            entry_id=entry_id,
            doc_id=doc_id,
            segments=segments,
            now_str=now_str,
        )

    def _record_and_prune_revisions(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str,
        doc_type: str,
        version: int,
        raw_segments_json: str,
        reason: str | None,
        now_dt: datetime,
        now_str: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO entry_revisions (entry_id, version, raw_segments_json, reason, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (entry_id, version, raw_segments_json, reason, now_str),
        )
        rows = conn.execute(
            """
            SELECT id, created_at
            FROM entry_revisions
            WHERE entry_id = ?
            ORDER BY version DESC, id DESC
            """,
            (entry_id,),
        ).fetchall()

        to_delete: list[int] = []
        if doc_type == "boot":
            cutoff_dt = now_dt - timedelta(days=_BOOT_MIN_RETENTION_DAYS)
            for idx, row in enumerate(rows):
                if idx < _BOOT_MIN_REVISIONS:
                    continue
                rev_dt = parse_iso(row["created_at"], default_tz=self.config.user_tz)
                if rev_dt < cutoff_dt:
                    to_delete.append(int(row["id"]))
        else:
            for row in rows[_NORMAL_REVISION_LIMIT:]:
                to_delete.append(int(row["id"]))

        if to_delete:
            placeholders = ",".join("?" for _ in to_delete)
            conn.execute(f"DELETE FROM entry_revisions WHERE id IN ({placeholders})", to_delete)

    @staticmethod
    def _count_active_diary_parts(
        conn: sqlite3.Connection,
        *,
        granularity: str,
        period_key: str,
        track: str,
        diary_date: str,
    ) -> tuple[int, int]:
        """Return (distinct_entry_count, part_count) of active non-deleted parts for a day/week & track."""
        sens_clause = "AND p.sensitivity = 'light'" if track == "light" else ""
        if granularity == "day":
            row = conn.execute(
                f"""
                SELECT COUNT(DISTINCT p.entry_id) AS entry_cnt, COUNT(p.id) AS part_cnt
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = e.doc_id
                WHERE d.doc_type = 'diary'
                  AND d.diary_date = ?
                  AND d.deleted_at IS NULL
                  AND e.deleted_at IS NULL
                  AND p.deleted_at IS NULL
                  {sens_clause}
                """,
                (period_key,),
            ).fetchone()
        else:
            week_mon = monday_of(diary_date)
            week_sun = week_mon + timedelta(days=6)
            row = conn.execute(
                f"""
                SELECT COUNT(DISTINCT p.entry_id) AS entry_cnt, COUNT(p.id) AS part_cnt
                FROM parts p
                JOIN entries e ON e.id = p.entry_id
                JOIN documents d ON d.id = e.doc_id
                WHERE d.doc_type = 'diary'
                  AND d.diary_date >= ? AND d.diary_date <= ?
                  AND d.deleted_at IS NULL
                  AND e.deleted_at IS NULL
                  AND p.deleted_at IS NULL
                  {sens_clause}
                """,
                (week_mon.isoformat(), week_sun.isoformat()),
            ).fetchone()
        return int(row["entry_cnt"]), int(row["part_cnt"])

    def _mark_summary_dirty_on_write(
        self,
        conn: sqlite3.Connection,
        *,
        diary_date: str,
        tracks: tuple[str, ...],
        now_str: str,
        priority: int = 1,
    ) -> None:
        week_key = iso_week_key(diary_date)
        for granularity, period_key in (("day", diary_date), ("week", week_key)):
            for track in tracks:
                entry_cnt, _ = self._count_active_diary_parts(
                    conn,
                    granularity=granularity,
                    period_key=period_key,
                    track=track,
                    diary_date=diary_date,
                )
                conn.execute(
                    """
                    INSERT INTO summaries (
                        granularity, period_key, track, status, entry_count, updated_at
                    )
                    VALUES (?, ?, ?, 'dirty', ?, ?)
                    ON CONFLICT(granularity, period_key, track) DO UPDATE SET
                        status      = 'dirty',
                        entry_count = excluded.entry_count,
                        updated_at  = excluded.updated_at
                    """,
                    (granularity, period_key, track, entry_cnt, now_str),
                )
                self._enqueue_job(
                    conn,
                    job_type="refresh_summary",
                    dedup_key=f"refresh_summary:{granularity}:{period_key}:{track}",
                    payload={
                        "granularity": granularity,
                        "period_key": period_key,
                        "track": track,
                    },
                    priority=priority,
                    now_str=now_str,
                )

    def _reconcile_summary_zero_window(
        self,
        conn: sqlite3.Connection,
        *,
        diary_date: str,
        track: str,
        now_str: str,
        priority: int = 1,
        only_if_exists: bool = False,
    ) -> None:
        """Atomically seal zero-trace or clear+dirty affected day & week summaries for a track."""
        week_key = iso_week_key(diary_date)
        for granularity, period_key in (("day", diary_date), ("week", week_key)):
            existing = conn.execute(
                "SELECT id FROM summaries WHERE granularity = ? AND period_key = ? AND track = ?",
                (granularity, period_key, track),
            ).fetchone()
            if only_if_exists and existing is None:
                continue

            entry_cnt, part_cnt = self._count_active_diary_parts(
                conn,
                granularity=granularity,
                period_key=period_key,
                track=track,
                diary_date=diary_date,
            )
            dedup_key = f"refresh_summary:{granularity}:{period_key}:{track}"

            if part_cnt == 0:
                # Zero remaining content on this track: zero-trace atomic seal, no refresh job.
                conn.execute(
                    """
                    INSERT INTO summaries (
                        granularity, period_key, track, fine_text, coarse_text,
                        key_points_json, status, source_hash, entry_count, updated_at
                    )
                    VALUES (?, ?, ?, NULL, NULL, '[]', 'sealed', NULL, 0, ?)
                    ON CONFLICT(granularity, period_key, track) DO UPDATE SET
                        fine_text       = NULL,
                        coarse_text     = NULL,
                        key_points_json = '[]',
                        status          = 'sealed',
                        source_hash     = NULL,
                        entry_count     = 0,
                        updated_at      = excluded.updated_at
                    """,
                    (granularity, period_key, track, now_str),
                )
                self._delete_pending_job(conn, dedup_key)
            else:
                # Remaining content exists: immediately wipe stale text & mark dirty + enqueue recompute.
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
                    (granularity, period_key, track, entry_cnt, now_str),
                )
                self._enqueue_job(
                    conn,
                    job_type="refresh_summary",
                    dedup_key=dedup_key,
                    payload={
                        "granularity": granularity,
                        "period_key": period_key,
                        "track": track,
                    },
                    priority=priority,
                    now_str=now_str,
                )

    def _mark_existing_full_summaries_dirty(
        self,
        conn: sqlite3.Connection,
        *,
        diary_date: str,
        now_str: str,
        priority: int = 1,
    ) -> None:
        week_key = iso_week_key(diary_date)
        for granularity, period_key in (("day", diary_date), ("week", week_key)):
            cur = conn.execute(
                """
                UPDATE summaries
                SET status = 'dirty', updated_at = ?
                WHERE granularity = ? AND period_key = ? AND track = 'full'
                """,
                (now_str, granularity, period_key),
            )
            if cur.rowcount > 0:
                self._enqueue_job(
                    conn,
                    job_type="refresh_summary",
                    dedup_key=f"refresh_summary:{granularity}:{period_key}:full",
                    payload={
                        "granularity": granularity,
                        "period_key": period_key,
                        "track": "full",
                    },
                    priority=priority,
                    now_str=now_str,
                )

    def _ratchet_sensitivity_dark(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str,
        affected_part_ids: list[str],
        now_str: str,
    ) -> dict[str, list[str]]:
        """One-way sensitivity ratchet in the same write_tx.

        Forces sensitivity='dark' on:
        - Direct source_entry_id links on bookmarks, reminders, postcards
        - Direct conflicts referencing any affected part_id
        - Transitive closure across sensitivity_links (BFS)
        """
        ratcheted: dict[str, list[str]] = {
            "bookmarks": [],
            "reminders": [],
            "postcards": [],
            "conflicts": [],
            "parts": [],
        }

        queue: deque[tuple[str, str]] = deque()
        visited: set[tuple[str, str]] = set()

        def _push(node_type: str, node_id: str) -> None:
            key = (node_type, node_id)
            if key not in visited:
                visited.add(key)
                queue.append(key)

        def _upgrade_target(target_type: str, target_id: str) -> None:
            if target_type == "bookmark":
                cur = conn.execute(
                    "UPDATE bookmarks SET sensitivity = 'dark', updated_at = ? WHERE id = ? AND sensitivity != 'dark'",
                    (now_str, target_id),
                )
                if cur.rowcount > 0 and target_id not in ratcheted["bookmarks"]:
                    ratcheted["bookmarks"].append(target_id)
            elif target_type == "reminder":
                cur = conn.execute(
                    "UPDATE reminders SET sensitivity = 'dark', updated_at = ? WHERE id = ? AND sensitivity != 'dark'",
                    (now_str, target_id),
                )
                if cur.rowcount > 0 and target_id not in ratcheted["reminders"]:
                    ratcheted["reminders"].append(target_id)
            elif target_type == "postcard":
                cur = conn.execute(
                    "UPDATE postcards SET sensitivity = 'dark' WHERE id = ? AND sensitivity != 'dark'",
                    (target_id,),
                )
                if cur.rowcount > 0 and target_id not in ratcheted["postcards"]:
                    ratcheted["postcards"].append(target_id)
            elif target_type == "conflict":
                cur = conn.execute(
                    "UPDATE conflicts SET sensitivity = 'dark' WHERE id = ? AND sensitivity != 'dark'",
                    (target_id,),
                )
                if cur.rowcount > 0 and target_id not in ratcheted["conflicts"]:
                    ratcheted["conflicts"].append(target_id)
            elif target_type == "part":
                cur = conn.execute(
                    "UPDATE parts SET sensitivity = 'dark' WHERE id = ? AND sensitivity != 'dark'",
                    (target_id,),
                )
                if cur.rowcount > 0 and target_id not in ratcheted["parts"]:
                    ratcheted["parts"].append(target_id)
                for crow in conn.execute(
                    "SELECT id FROM conflicts WHERE new_part_id = ? OR existing_part_id = ?",
                    (target_id, target_id),
                ).fetchall():
                    _upgrade_target("conflict", crow["id"])
                    _push("conflict", crow["id"])

        # Seed entry & affected parts
        _push("entry", entry_id)
        for pid in affected_part_ids:
            _push("part", pid)
            for crow in conn.execute(
                "SELECT id FROM conflicts WHERE new_part_id = ? OR existing_part_id = ?",
                (pid, pid),
            ).fetchall():
                _upgrade_target("conflict", crow["id"])
                _push("conflict", crow["id"])

        # Direct source_entry_id references
        for table, t_type in (
            ("bookmarks", "bookmark"),
            ("reminders", "reminder"),
            ("postcards", "postcard"),
        ):
            for row in conn.execute(
                f"SELECT id FROM {table} WHERE source_entry_id = ?",
                (entry_id,),
            ).fetchall():
                _upgrade_target(t_type, row["id"])
                _push(t_type, row["id"])

        # BFS across sensitivity_links
        while queue:
            src_type, src_id = queue.popleft()
            links = conn.execute(
                """
                SELECT target_type, target_id
                FROM sensitivity_links
                WHERE source_type = ? AND source_id = ?
                """,
                (src_type, src_id),
            ).fetchall()
            for link in links:
                t_type = link["target_type"]
                t_id = link["target_id"]
                _upgrade_target(t_type, t_id)
                _push(t_type, t_id)

        return ratcheted

    # ------------------------------------------------------------------
    # Serialization helpers (Leaf & Responses)
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_doc(doc: sqlite3.Row, *, entry_count: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": doc["id"],
            "doc_type": doc["doc_type"],
            "slug": doc["slug"],
            "title": doc["title"],
            "summary_hint": doc["summary_hint"],
            "diary_date": doc["diary_date"],
            "status": doc["status"],
            "created_at": doc["created_at"],
            "updated_at": doc["updated_at"],
        }
        if doc["doc_type"] == "boot":
            payload["boot_profiles"] = (
                json.loads(doc["boot_profiles_json"]) if doc["boot_profiles_json"] else []
            )
            payload["fixed_sensitivity"] = doc["fixed_sensitivity"]
        if doc["deleted_at"] is not None:
            payload["deleted_at"] = doc["deleted_at"]
            payload["purge_after"] = doc["purge_after"]
        if entry_count is not None:
            payload["entry_count"] = entry_count
        return payload

    @staticmethod
    def _serialize_entry(
        entry: sqlite3.Row,
        doc: sqlite3.Row,
        *,
        include_dark: bool,
    ) -> dict[str, Any] | None:
        raw_segments = json.loads(entry["raw_segments_json"])
        if include_dark:
            visible_segments = raw_segments
        else:
            visible_segments = [seg for seg in raw_segments if seg.get("sensitivity") == "light"]
            if not visible_segments:
                return None

        payload: dict[str, Any] = {
            "id": entry["id"],
            "doc_id": entry["doc_id"],
            "doc_slug": doc["slug"],
            "doc_type": doc["doc_type"],
            "diary_date": doc["diary_date"],
            "seq": entry["seq"],
            "version": entry["version"],
            # Primary timestamp presentation: occurred_start + recorded_tz
            "occurred_start": entry["occurred_start"],
            "occurred_end": entry["occurred_end"],
            "recorded_tz": entry["recorded_tz"],
            "occurred_display": f"{entry['occurred_start']} ({entry['recorded_tz']})",
            # Secondary archival timestamps
            "created_at": entry["created_at"],
            "updated_at": entry["updated_at"],
            "window_id": entry["window_id"],
            "author": entry["author"],
            "segments": visible_segments,
            "derivation_status": entry["derivation_status"],
        }
        if include_dark:
            payload["has_dark"] = bool(entry["has_dark"])
        if entry["meta_json"]:
            payload["meta"] = json.loads(entry["meta_json"])
        if entry["deleted_at"] is not None:
            payload["deleted_at"] = entry["deleted_at"]
            payload["purge_after"] = entry["purge_after"]
        return payload

    # ------------------------------------------------------------------
    # Public Tool A: ink
    # ------------------------------------------------------------------

    def ink(
        self,
        target_type: str,
        segments: list[dict[str, Any]],
        *,
        target_id: str | None = None,
        title: str | None = None,
        summary_hint: str | None = None,
        idempotency_key: str | None = None,
        window_id: str | None = None,
        occurred_start: str | datetime | None = None,
        occurred_end: str | datetime | None = None,
        author: str = "mixed",
        meta: dict[str, Any] | None = None,
        boot_profiles: list[str] | None = None,
        fixed_sensitivity: str | None = None,
        job_priority: int = 1,
        skip_conflict_check: bool = False,
        server_received_at: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Persist a new entry immediately with FTS indexing, sensitivity floor, and async jobs."""
        if target_type not in _VALID_DOC_TYPES:
            raise ValidationError(
                f"Invalid target_type {target_type!r}; must be one of {sorted(_VALID_DOC_TYPES)}",
                code="invalid_target_type",
            )
        if author not in _VALID_AUTHORS:
            raise ValidationError(
                f"Invalid author {author!r}; must be one of {sorted(_VALID_AUTHORS)}",
                code="invalid_author",
            )

        submitted_segments = self._normalize_segments(segments)
        idem_key = idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None

        server_now_dt, server_now = self._resolve_now(server_received_at)
        recorded_tz = self.config.user_tz

        if occurred_start in (None, ""):
            occurred_start_str = server_now
        else:
            occurred_start_str = self._normalize_timestamp_preserve_offset(occurred_start)

        if occurred_end in (None, ""):
            occurred_end_str = None
        else:
            occurred_end_str = self._normalize_timestamp_preserve_offset(occurred_end)

        diary_date: str | None = None
        if target_type == "diary":
            diary_date = compute_diary_date(
                occurred_start_str,
                self.config.user_tz,
                self.config.day_cutoff,
                server_received_at=server_now,
            )
            slug = f"diary:{diary_date}"
            doc_title = title.strip() if isinstance(title, str) and title.strip() else diary_date
        elif target_type == "topic":
            slug = self._normalize_slug("topic", target_id)
            doc_title = title.strip() if isinstance(title, str) and title.strip() else slug.removeprefix("topic:")
        else:  # boot
            slug = self._normalize_slug("boot", target_id)
            doc_title = title.strip() if isinstance(title, str) and title.strip() else slug.removeprefix("boot:")

        content_sha256 = self._compute_content_sha256(
            target_type=target_type,
            slug=slug,
            author=author,
            segments=submitted_segments,
        )

        with self.db.write_tx() as conn:
            # 1. Layer-1 dedup: idempotency_key check (never silently swallow different content)
            if idem_key is not None:
                existing_idem = conn.execute(
                    "SELECT * FROM entries WHERE idempotency_key = ?",
                    (idem_key,),
                ).fetchone()
                if existing_idem is not None:
                    if existing_idem["content_sha256"] != content_sha256:
                        raise ConflictError(
                            f"idempotency_key {idem_key!r} already exists with different content.",
                            code="idempotency_conflict",
                            details={
                                "idempotency_key": idem_key,
                                "existing_entry_id": existing_idem["id"],
                            },
                        )
                    existing_doc = conn.execute(
                        "SELECT * FROM documents WHERE id = ?",
                        (existing_idem["doc_id"],),
                    ).fetchone()
                    return {
                        "entry_id": existing_idem["id"],
                        "doc_id": existing_idem["doc_id"],
                        "doc_slug": existing_doc["slug"] if existing_doc else slug,
                        "doc_type": existing_doc["doc_type"] if existing_doc else target_type,
                        "diary_date": existing_doc["diary_date"] if existing_doc else diary_date,
                        "seq": existing_idem["seq"],
                        "version": existing_idem["version"],
                        "occurred_start": existing_idem["occurred_start"],
                        "occurred_end": existing_idem["occurred_end"],
                        "recorded_tz": existing_idem["recorded_tz"],
                        "occurred_display": f"{existing_idem['occurred_start']} ({existing_idem['recorded_tz']})",
                        "created_at": existing_idem["created_at"],
                        "has_dark": bool(existing_idem["has_dark"]),
                        "deduplicated": True,
                        "auto_upgraded_segments": [],
                        "reactivated": False,
                    }

            # 2. Look up or create target document
            doc = self._find_doc(conn, slug)
            reactivated = False
            notice: str | None = None

            if doc is not None:
                if doc["doc_type"] != target_type:
                    raise ConflictError(
                        f"Document '{slug}' already exists with doc_type={doc['doc_type']!r}, "
                        f"cannot ink as {target_type!r}.",
                        code="doc_type_mismatch",
                    )
                if doc["deleted_at"] is not None:
                    raise ConflictError(
                        f"Document '{slug}' is in trash; restore it before writing.",
                        code="document_deleted",
                    )

                # Layer-2 dedup: 5-minute window fingerprint match on non-deleted entry
                recent = conn.execute(
                    """
                    SELECT * FROM entries
                    WHERE doc_id = ? AND content_sha256 = ? AND deleted_at IS NULL
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (doc["id"], content_sha256),
                ).fetchone()
                if recent is not None:
                    recent_dt = parse_iso(recent["created_at"], default_tz=self.config.user_tz)
                    delta_sec = (server_now_dt - recent_dt).total_seconds()
                    if 0 <= delta_sec <= _DEDUP_WINDOW_SECONDS:
                        return {
                            "entry_id": recent["id"],
                            "doc_id": recent["doc_id"],
                            "doc_slug": doc["slug"],
                            "doc_type": doc["doc_type"],
                            "diary_date": doc["diary_date"],
                            "seq": recent["seq"],
                            "version": recent["version"],
                            "occurred_start": recent["occurred_start"],
                            "occurred_end": recent["occurred_end"],
                            "recorded_tz": recent["recorded_tz"],
                            "occurred_display": f"{recent['occurred_start']} ({recent['recorded_tz']})",
                            "created_at": recent["created_at"],
                            "has_dark": bool(recent["has_dark"]),
                            "deduplicated": True,
                            "auto_upgraded_segments": [],
                            "reactivated": False,
                        }

                # Topic auto-reactivation
                if target_type == "topic" and doc["status"] == "archived":
                    conn.execute(
                        "UPDATE documents SET status = 'active', updated_at = ? WHERE id = ?",
                        (server_now, doc["id"]),
                    )
                    reactivated = True
                    notice = f"Archived topic '{doc['slug']}' has been automatically reactivated."

                if target_type == "topic" and summary_hint is not None:
                    conn.execute(
                        "UPDATE documents SET summary_hint = ?, updated_at = ? WHERE id = ?",
                        (summary_hint, server_now, doc["id"]),
                    )

                # Boot single active entry guard
                if target_type == "boot":
                    active_boot_entry = conn.execute(
                        "SELECT id, version FROM entries WHERE doc_id = ? AND deleted_at IS NULL LIMIT 1",
                        (doc["id"],),
                    ).fetchone()
                    if active_boot_entry is not None:
                        raise ConflictError(
                            f"Boot document '{doc['slug']}' already has an active entry "
                            f"({active_boot_entry['id']}, v{active_boot_entry['version']}). "
                            "Use mend(action='patch_entry') or mend(action='edit_entry') to update it.",
                            code="boot_entry_exists",
                            details={
                                "doc_id": doc["id"],
                                "doc_slug": doc["slug"],
                                "entry_id": active_boot_entry["id"],
                                "version": active_boot_entry["version"],
                            },
                        )

                doc_id = doc["id"]
                doc_fixed_sens = doc["fixed_sensitivity"]
            else:
                doc_id = slug
                doc_fixed_sens = None
                boot_profiles_json: str | None = None

                if target_type == "boot":
                    if fixed_sensitivity is not None:
                        if fixed_sensitivity not in _VALID_SENSITIVITIES:
                            raise ValidationError(
                                f"fixed_sensitivity must be 'light' or 'dark', got {fixed_sensitivity!r}",
                                code="invalid_sensitivity",
                            )
                        doc_fixed_sens = fixed_sensitivity
                    else:
                        sens_set = {seg["sensitivity"] for seg in submitted_segments}
                        if len(sens_set) != 1:
                            raise ValidationError(
                                "Custom boot document requires a single fixed_sensitivity ('light' or 'dark').",
                                code="boot_sensitivity_mismatch",
                            )
                        doc_fixed_sens = next(iter(sens_set))

                    if boot_profiles is not None:
                        if not isinstance(boot_profiles, list) or not all(
                            isinstance(p, str) and p.strip() for p in boot_profiles
                        ):
                            raise ValidationError(
                                "boot_profiles must be a list of non-empty strings",
                                code="invalid_boot_profiles",
                            )
                        profiles_list = [p.strip() for p in boot_profiles]
                    else:
                        profiles_list = ["talk_dark"] if doc_fixed_sens == "dark" else ["talk_light", "talk_dark"]
                    boot_profiles_json = json.dumps(profiles_list, ensure_ascii=False)

                conn.execute(
                    """
                    INSERT INTO documents (
                        id, doc_type, slug, title, summary_hint,
                        boot_profiles_json, fixed_sensitivity, diary_date,
                        status, deleted_at, purge_after, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, NULL, ?, ?)
                    """,
                    (
                        doc_id,
                        target_type,
                        slug,
                        doc_title,
                        summary_hint if target_type == "topic" else None,
                        boot_profiles_json,
                        doc_fixed_sens,
                        diary_date,
                        server_now,
                        server_now,
                    ),
                )

            # 3. Hard explicit-wordlist floor & boot single-sensitivity enforcement
            final_segments, auto_upgraded_segments = self._apply_sensitivity_guard(
                doc_type=target_type,
                doc_slug=slug,
                fixed_sensitivity=doc_fixed_sens,
                segments=submitted_segments,
            )

            has_dark = 1 if any(seg["sensitivity"] == "dark" for seg in final_segments) else 0
            has_light = any(seg["sensitivity"] == "light" for seg in final_segments)

            # 4. Allocate seq atomically inside BEGIN IMMEDIATE & persist entry + initial revision
            seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM entries WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            seq = int(seq_row["next_seq"])
            entry_id = _new_id("ent")
            raw_segments_json = json.dumps(final_segments, ensure_ascii=False)
            meta_json = json.dumps(meta, ensure_ascii=False) if meta is not None else None

            conn.execute(
                """
                INSERT INTO entries (
                    id, doc_id, seq, idempotency_key, content_sha256, window_id,
                    occurred_start, occurred_end, recorded_tz, author,
                    raw_segments_json, has_dark, version,
                    derivation_status, derivation_attempts, derivation_error,
                    meta_json, deleted_at, purge_after, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'pending', 0, NULL, ?, NULL, NULL, ?, ?)
                """,
                (
                    entry_id,
                    doc_id,
                    seq,
                    idem_key,
                    content_sha256,
                    window_id,
                    occurred_start_str,
                    occurred_end_str,
                    recorded_tz,
                    author,
                    raw_segments_json,
                    has_dark,
                    meta_json,
                    server_now,
                    server_now,
                ),
            )

            self._record_and_prune_revisions(
                conn,
                entry_id=entry_id,
                doc_type=target_type,
                version=1,
                raw_segments_json=raw_segments_json,
                reason="initial_ink",
                now_dt=server_now_dt,
                now_str=server_now,
            )

            # 5. Immediate fallback/verbatim parts + FTS5 indexing
            part_ids = self._insert_immediate_parts(
                conn,
                entry_id=entry_id,
                doc_id=doc_id,
                segments=final_segments,
                now_str=server_now,
            )

            conn.execute(
                "UPDATE documents SET updated_at = ? WHERE id = ?",
                (server_now, doc_id),
            )

            # 6. Mark affected diary summaries dirty & enqueue async jobs
            if target_type == "diary" and diary_date is not None:
                affected_tracks: tuple[str, ...] = ("light", "full") if has_light else ("full",)
                self._mark_summary_dirty_on_write(
                    conn,
                    diary_date=diary_date,
                    tracks=affected_tracks,
                    now_str=server_now,
                    priority=job_priority,
                )

            self._enqueue_job(
                conn,
                job_type="derive_entry",
                dedup_key=f"derive_entry:{entry_id}",
                payload={
                    "entry_id": entry_id,
                    "expected_version": 1,
                    "skip_conflict_check": bool(skip_conflict_check),
                },
                priority=job_priority,
                now_str=server_now,
            )

        result: dict[str, Any] = {
            "entry_id": entry_id,
            "doc_id": doc_id,
            "doc_slug": slug,
            "doc_type": target_type,
            "diary_date": diary_date,
            "seq": seq,
            "version": 1,
            "occurred_start": occurred_start_str,
            "occurred_end": occurred_end_str,
            "recorded_tz": recorded_tz,
            "occurred_display": f"{occurred_start_str} ({recorded_tz})",
            "created_at": server_now,
            "has_dark": bool(has_dark),
            "deduplicated": False,
            "auto_upgraded_segments": auto_upgraded_segments,
            "reactivated": reactivated,
            "part_ids": part_ids,
        }
        if notice:
            result["notice"] = notice
        return result

    # ------------------------------------------------------------------
    # Public Tool B: mend
    # ------------------------------------------------------------------

    def mend(
        self,
        action: str,
        *,
        entry_id: str | None = None,
        doc_id: str | None = None,
        expected_version: int | None = None,
        patches: list[dict[str, str]] | None = None,
        segments: list[dict[str, Any]] | None = None,
        target_version: int | None = None,
        sensitivity: str | None = None,
        seg_ids: list[str] | None = None,
        confirm_remove_dark: bool = False,
        confirm_declassify: bool = False,
        status: str | None = None,
        reason: str | None = None,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Modify, undo, reclassify, soft-delete, restore, archive, or retry entries/docs."""
        if action == "purge":
            raise PermissionDeniedError(
                "Irreversible purge is restricted to human/CLI operations and is never exposed via mend.",
                code="purge_not_allowed",
            )
        if action not in _VALID_MEND_ACTIONS:
            raise ValidationError(
                f"Unsupported mend action {action!r}; expected one of {sorted(_VALID_MEND_ACTIONS)}",
                code="invalid_action",
            )

        now_dt, now_str = self._resolve_now(now)

        if action == "patch_entry":
            return self._mend_patch_entry(
                entry_id=entry_id,
                expected_version=expected_version,
                patches=patches,
                reason=reason,
                now_dt=now_dt,
                now_str=now_str,
            )
        if action == "edit_entry":
            return self._mend_edit_entry(
                entry_id=entry_id,
                expected_version=expected_version,
                segments=segments,
                reason=reason,
                confirm_remove_dark=confirm_remove_dark,
                now_dt=now_dt,
                now_str=now_str,
            )
        if action == "undo_entry":
            return self._mend_undo_entry(
                entry_id=entry_id,
                expected_version=expected_version,
                target_version=target_version,
                reason=reason,
                now_dt=now_dt,
                now_str=now_str,
            )
        if action == "set_sensitivity":
            return self._mend_set_sensitivity(
                entry_id=entry_id,
                sensitivity=sensitivity,
                seg_ids=seg_ids,
                confirm_declassify=confirm_declassify,
                reason=reason,
                now_dt=now_dt,
                now_str=now_str,
            )
        if action == "soft_delete":
            return self._mend_soft_delete(
                entry_id=entry_id,
                doc_id=doc_id,
                reason=reason,
                now_dt=now_dt,
                now_str=now_str,
            )
        if action == "restore":
            return self._mend_restore(
                entry_id=entry_id,
                doc_id=doc_id,
                now_str=now_str,
            )
        if action == "set_doc_status":
            return self._mend_set_doc_status(
                doc_id=doc_id,
                status=status,
                now_str=now_str,
            )
        # retry_derivation
        return self._mend_retry_derivation(
            entry_id=entry_id,
            now_str=now_str,
        )

    def _mend_patch_entry(
        self,
        *,
        entry_id: str | None,
        expected_version: int | None,
        patches: list[dict[str, str]] | None,
        reason: str | None,
        now_dt: datetime,
        now_str: str,
    ) -> dict[str, Any]:
        if not entry_id:
            raise ValidationError("entry_id is required for patch_entry", code="missing_entry_id")
        if expected_version is None or not _is_strict_int(expected_version):
            raise ValidationError("expected_version (int) is required for patch_entry", code="missing_expected_version")
        if not isinstance(patches, list) or len(patches) == 0:
            raise ValidationError("patches must be a non-empty list of {old_text, new_text}", code="invalid_patches")

        with self.db.write_tx() as conn:
            entry, doc = self._find_entry_with_doc(conn, entry_id)
            if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Entry is in trash: {entry_id}", code="entry_deleted")
            if int(entry["version"]) != expected_version:
                raise ConflictError(
                    f"Version conflict on entry {entry_id}: expected {expected_version}, actual {entry['version']}.",
                    code="version_conflict",
                    details={"expected_version": expected_version, "actual_version": int(entry["version"])},
                )

            old_segments = json.loads(entry["raw_segments_json"])
            working_segments = copy.deepcopy(old_segments)

            # Strict sequential matching: every old_text must match EXACTLY ONCE across all segments.
            for patch_idx, patch in enumerate(patches):
                if not isinstance(patch, dict):
                    raise ValidationError(f"Patch #{patch_idx} must be a dict", code="invalid_patches")
                old_text = patch.get("old_text")
                new_text = patch.get("new_text")
                if not isinstance(old_text, str) or old_text == "":
                    raise ValidationError(
                        f"Patch #{patch_idx} 'old_text' must be a non-empty string",
                        code="invalid_patch_old_text",
                    )
                if not isinstance(new_text, str):
                    raise ValidationError(
                        f"Patch #{patch_idx} 'new_text' must be a string",
                        code="invalid_patch_new_text",
                    )

                match_seg_index: int | None = None
                total_matches = 0
                for seg_idx, seg in enumerate(working_segments):
                    cnt = seg["content"].count(old_text)
                    if cnt > 0:
                        total_matches += cnt
                        match_seg_index = seg_idx

                if total_matches == 0:
                    raise ConflictError(
                        f"Patch #{patch_idx} old_text not found in entry {entry_id}. No changes applied.",
                        code="patch_no_match",
                        details={"patch_index": patch_idx, "old_text": old_text},
                    )
                if total_matches > 1:
                    raise ConflictError(
                        f"Patch #{patch_idx} old_text matched {total_matches} times in entry {entry_id}; "
                        "must match exactly once. No changes applied.",
                        code="patch_ambiguous_match",
                        details={
                            "patch_index": patch_idx,
                            "old_text": old_text,
                            "match_count": total_matches,
                        },
                    )

                assert match_seg_index is not None
                updated_content = working_segments[match_seg_index]["content"].replace(old_text, new_text, 1)
                if not updated_content.strip():
                    raise ValidationError(
                        f"Patch #{patch_idx} resulted in empty content for segment "
                        f"'{working_segments[match_seg_index]['seg_id']}'",
                        code="empty_segment_after_patch",
                    )
                working_segments[match_seg_index]["content"] = updated_content

            final_segments, auto_upgraded_segments = self._apply_sensitivity_guard(
                doc_type=doc["doc_type"],
                doc_slug=doc["slug"],
                fixed_sensitivity=doc["fixed_sensitivity"],
                segments=working_segments,
            )

            upgraded_to_dark = bool(auto_upgraded_segments)
            ratcheted: dict[str, list[str]] = {
                "bookmarks": [],
                "reminders": [],
                "postcards": [],
                "conflicts": [],
                "parts": [],
            }
            if upgraded_to_dark:
                upgraded_seg_ids = {item["seg_id"] for item in auto_upgraded_segments}
                affected_part_ids = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id, seg_id FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
                        (entry_id,),
                    ).fetchall()
                    if r["seg_id"] in upgraded_seg_ids
                ]
                ratcheted = self._ratchet_sensitivity_dark(
                    conn,
                    entry_id=entry_id,
                    affected_part_ids=affected_part_ids,
                    now_str=now_str,
                )

            new_version = int(entry["version"]) + 1
            new_has_dark = 1 if any(seg["sensitivity"] == "dark" for seg in final_segments) else 0
            new_has_light = any(seg["sensitivity"] == "light" for seg in final_segments)
            new_raw_json = json.dumps(final_segments, ensure_ascii=False)
            new_sha = self._compute_content_sha256(
                target_type=doc["doc_type"],
                slug=doc["slug"],
                author=entry["author"],
                segments=final_segments,
            )

            conn.execute(
                """
                UPDATE entries
                SET raw_segments_json   = ?,
                    content_sha256      = ?,
                    has_dark            = ?,
                    version             = ?,
                    derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (new_raw_json, new_sha, new_has_dark, new_version, now_str, entry_id),
            )
            self._record_and_prune_revisions(
                conn,
                entry_id=entry_id,
                doc_type=doc["doc_type"],
                version=new_version,
                raw_segments_json=new_raw_json,
                reason=reason or "patch_entry",
                now_dt=now_dt,
                now_str=now_str,
            )
            part_ids = self._rebuild_entry_parts(
                conn,
                entry_id=entry_id,
                doc_id=doc["id"],
                segments=final_segments,
                now_str=now_str,
            )
            conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (now_str, doc["id"]))

            if doc["doc_type"] == "diary" and doc["diary_date"]:
                if upgraded_to_dark:
                    self._reconcile_summary_zero_window(
                        conn,
                        diary_date=doc["diary_date"],
                        track="light",
                        now_str=now_str,
                    )
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=("full",),
                        now_str=now_str,
                    )
                else:
                    tracks: tuple[str, ...] = ("light", "full") if new_has_light else ("full",)
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=tracks,
                        now_str=now_str,
                    )

            self._enqueue_job(
                conn,
                job_type="derive_entry",
                dedup_key=f"derive_entry:{entry_id}",
                payload={
                    "entry_id": entry_id,
                    "expected_version": new_version,
                    "skip_conflict_check": False,
                },
                priority=1,
                now_str=now_str,
            )

        return {
            "entry_id": entry_id,
            "doc_id": doc["id"],
            "version": new_version,
            "has_dark": bool(new_has_dark),
            "auto_upgraded_segments": auto_upgraded_segments,
            "ratcheted": ratcheted,
            "part_ids": part_ids,
        }

    def _mend_edit_entry(
        self,
        *,
        entry_id: str | None,
        expected_version: int | None,
        segments: list[dict[str, Any]] | None,
        reason: str | None,
        confirm_remove_dark: bool,
        now_dt: datetime,
        now_str: str,
    ) -> dict[str, Any]:
        if not entry_id:
            raise ValidationError("entry_id is required for edit_entry", code="missing_entry_id")
        if expected_version is None or not _is_strict_int(expected_version):
            raise ValidationError("expected_version (int) is required for edit_entry", code="missing_expected_version")
        submitted_segments = self._normalize_segments(segments)

        with self.db.write_tx() as conn:
            entry, doc = self._find_entry_with_doc(conn, entry_id)
            if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Entry is in trash: {entry_id}", code="entry_deleted")
            if int(entry["version"]) != expected_version:
                raise ConflictError(
                    f"Version conflict on entry {entry_id}: expected {expected_version}, actual {entry['version']}.",
                    code="version_conflict",
                    details={"expected_version": expected_version, "actual_version": int(entry["version"])},
                )

            old_segments = json.loads(entry["raw_segments_json"])
            old_dark = [seg for seg in old_segments if seg["sensitivity"] == "dark"]
            old_had_light = any(seg["sensitivity"] == "light" for seg in old_segments)

            # Dark removal guard
            if old_dark:
                new_dark = [seg for seg in submitted_segments if seg["sensitivity"] == "dark"]
                old_dark_ids = {seg["seg_id"] for seg in old_dark}
                new_by_id = {seg["seg_id"]: seg for seg in submitted_segments}
                downgraded_or_removed = len(new_dark) < len(old_dark) or any(
                    sid not in new_by_id or new_by_id[sid]["sensitivity"] != "dark" for sid in old_dark_ids
                )
                if downgraded_or_removed and not confirm_remove_dark:
                    raise PermissionDeniedError(
                        "Editing an entry to remove or downgrade existing dark segments requires "
                        "confirm_remove_dark=True.",
                        code="confirm_remove_dark_required",
                    )

            final_segments, auto_upgraded_segments = self._apply_sensitivity_guard(
                doc_type=doc["doc_type"],
                doc_slug=doc["slug"],
                fixed_sensitivity=doc["fixed_sensitivity"],
                segments=submitted_segments,
            )

            old_light_ids = {seg["seg_id"] for seg in old_segments if seg["sensitivity"] == "light"}
            new_dark_segs = [seg for seg in final_segments if seg["sensitivity"] == "dark"]
            light_became_dark = (
                bool(auto_upgraded_segments)
                or (not bool(entry["has_dark"]) and bool(new_dark_segs))
                or any(seg["seg_id"] in old_light_ids for seg in new_dark_segs)
                or len(new_dark_segs) > len(old_dark)
            )

            ratcheted: dict[str, list[str]] = {
                "bookmarks": [],
                "reminders": [],
                "postcards": [],
                "conflicts": [],
                "parts": [],
            }
            if light_became_dark:
                old_part_ids = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
                        (entry_id,),
                    ).fetchall()
                ]
                ratcheted = self._ratchet_sensitivity_dark(
                    conn,
                    entry_id=entry_id,
                    affected_part_ids=old_part_ids,
                    now_str=now_str,
                )

            new_version = int(entry["version"]) + 1
            new_has_dark = 1 if new_dark_segs else 0
            new_has_light = any(seg["sensitivity"] == "light" for seg in final_segments)
            new_raw_json = json.dumps(final_segments, ensure_ascii=False)
            new_sha = self._compute_content_sha256(
                target_type=doc["doc_type"],
                slug=doc["slug"],
                author=entry["author"],
                segments=final_segments,
            )

            conn.execute(
                """
                UPDATE entries
                SET raw_segments_json   = ?,
                    content_sha256      = ?,
                    has_dark            = ?,
                    version             = ?,
                    derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (new_raw_json, new_sha, new_has_dark, new_version, now_str, entry_id),
            )
            self._record_and_prune_revisions(
                conn,
                entry_id=entry_id,
                doc_type=doc["doc_type"],
                version=new_version,
                raw_segments_json=new_raw_json,
                reason=reason or "edit_entry",
                now_dt=now_dt,
                now_str=now_str,
            )
            part_ids = self._rebuild_entry_parts(
                conn,
                entry_id=entry_id,
                doc_id=doc["id"],
                segments=final_segments,
                now_str=now_str,
            )
            conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (now_str, doc["id"]))

            if doc["doc_type"] == "diary" and doc["diary_date"]:
                if old_had_light and (light_became_dark or not new_has_light):
                    self._reconcile_summary_zero_window(
                        conn,
                        diary_date=doc["diary_date"],
                        track="light",
                        now_str=now_str,
                    )
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=("full",),
                        now_str=now_str,
                    )
                else:
                    tracks: tuple[str, ...] = ("light", "full") if (new_has_light or old_had_light) else ("full",)
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=tracks,
                        now_str=now_str,
                    )

            self._enqueue_job(
                conn,
                job_type="derive_entry",
                dedup_key=f"derive_entry:{entry_id}",
                payload={
                    "entry_id": entry_id,
                    "expected_version": new_version,
                    "skip_conflict_check": False,
                },
                priority=1,
                now_str=now_str,
            )

        return {
            "entry_id": entry_id,
            "doc_id": doc["id"],
            "version": new_version,
            "has_dark": bool(new_has_dark),
            "auto_upgraded_segments": auto_upgraded_segments,
            "ratcheted": ratcheted,
            "part_ids": part_ids,
        }

    def _mend_undo_entry(
        self,
        *,
        entry_id: str | None,
        expected_version: int | None,
        target_version: int | None,
        reason: str | None,
        now_dt: datetime,
        now_str: str,
    ) -> dict[str, Any]:
        if not entry_id:
            raise ValidationError("entry_id is required for undo_entry", code="missing_entry_id")
        if expected_version is None or not _is_strict_int(expected_version):
            raise ValidationError("expected_version (int) is required for undo_entry", code="missing_expected_version")

        with self.db.write_tx() as conn:
            entry, doc = self._find_entry_with_doc(conn, entry_id)
            if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Entry is in trash: {entry_id}", code="entry_deleted")
            current_version = int(entry["version"])
            if current_version != expected_version:
                raise ConflictError(
                    f"Version conflict on entry {entry_id}: expected {expected_version}, actual {current_version}.",
                    code="version_conflict",
                    details={"expected_version": expected_version, "actual_version": current_version},
                )

            if target_version is not None:
                if not _is_strict_int(target_version) or target_version < 1 or target_version >= current_version:
                    raise ValidationError(
                        f"target_version must be an int between 1 and {current_version - 1}",
                        code="invalid_target_version",
                    )
                rev = conn.execute(
                    """
                    SELECT * FROM entry_revisions
                    WHERE entry_id = ? AND version = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (entry_id, target_version),
                ).fetchone()
            else:
                rev = conn.execute(
                    """
                    SELECT * FROM entry_revisions
                    WHERE entry_id = ? AND version < ?
                    ORDER BY version DESC, id DESC LIMIT 1
                    """,
                    (entry_id, current_version),
                ).fetchone()

            if rev is None:
                raise NotFoundError(
                    f"No prior revision found to undo entry {entry_id}.",
                    code="revision_not_found",
                )

            old_segments = json.loads(entry["raw_segments_json"])
            old_had_light = any(seg["sensitivity"] == "light" for seg in old_segments)
            old_dark_count = sum(1 for seg in old_segments if seg["sensitivity"] == "dark")

            restored_segments = json.loads(rev["raw_segments_json"])
            restored_has_dark = any(seg["sensitivity"] == "dark" for seg in restored_segments)
            restored_has_light = any(seg["sensitivity"] == "light" for seg in restored_segments)
            restored_dark_count = sum(1 for seg in restored_segments if seg["sensitivity"] == "dark")

            light_to_dark = (not bool(entry["has_dark"]) and restored_has_dark) or (
                restored_dark_count > old_dark_count
            )

            ratcheted: dict[str, list[str]] = {
                "bookmarks": [],
                "reminders": [],
                "postcards": [],
                "conflicts": [],
                "parts": [],
            }
            if light_to_dark:
                old_part_ids = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
                        (entry_id,),
                    ).fetchall()
                ]
                ratcheted = self._ratchet_sensitivity_dark(
                    conn,
                    entry_id=entry_id,
                    affected_part_ids=old_part_ids,
                    now_str=now_str,
                )

            new_version = current_version + 1
            new_raw_json = rev["raw_segments_json"]
            new_sha = self._compute_content_sha256(
                target_type=doc["doc_type"],
                slug=doc["slug"],
                author=entry["author"],
                segments=restored_segments,
            )

            conn.execute(
                """
                UPDATE entries
                SET raw_segments_json   = ?,
                    content_sha256      = ?,
                    has_dark            = ?,
                    version             = ?,
                    derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (new_raw_json, new_sha, int(restored_has_dark), new_version, now_str, entry_id),
            )
            self._record_and_prune_revisions(
                conn,
                entry_id=entry_id,
                doc_type=doc["doc_type"],
                version=new_version,
                raw_segments_json=new_raw_json,
                reason=reason or f"undo_to_v{rev['version']}",
                now_dt=now_dt,
                now_str=now_str,
            )
            part_ids = self._rebuild_entry_parts(
                conn,
                entry_id=entry_id,
                doc_id=doc["id"],
                segments=restored_segments,
                now_str=now_str,
            )
            conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (now_str, doc["id"]))

            if doc["doc_type"] == "diary" and doc["diary_date"]:
                if old_had_light and (light_to_dark or not restored_has_light):
                    self._reconcile_summary_zero_window(
                        conn,
                        diary_date=doc["diary_date"],
                        track="light",
                        now_str=now_str,
                    )
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=("full",),
                        now_str=now_str,
                    )
                else:
                    tracks: tuple[str, ...] = ("light", "full") if (restored_has_light or old_had_light) else ("full",)
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=tracks,
                        now_str=now_str,
                    )

            self._enqueue_job(
                conn,
                job_type="derive_entry",
                dedup_key=f"derive_entry:{entry_id}",
                payload={
                    "entry_id": entry_id,
                    "expected_version": new_version,
                    "skip_conflict_check": False,
                },
                priority=1,
                now_str=now_str,
            )

        return {
            "entry_id": entry_id,
            "doc_id": doc["id"],
            "version": new_version,
            "restored_from_version": int(rev["version"]),
            "has_dark": bool(restored_has_dark),
            "ratcheted": ratcheted,
            "part_ids": part_ids,
        }

    def _mend_set_sensitivity(
        self,
        *,
        entry_id: str | None,
        sensitivity: str | None,
        seg_ids: list[str] | None,
        confirm_declassify: bool,
        reason: str | None,
        now_dt: datetime,
        now_str: str,
    ) -> dict[str, Any]:
        if not entry_id:
            raise ValidationError("entry_id is required for set_sensitivity", code="missing_entry_id")
        if sensitivity not in _VALID_SENSITIVITIES:
            raise ValidationError(
                f"sensitivity must be 'light' or 'dark', got {sensitivity!r}",
                code="invalid_sensitivity",
            )

        with self.db.write_tx() as conn:
            entry, doc = self._find_entry_with_doc(conn, entry_id)
            if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Entry is in trash: {entry_id}", code="entry_deleted")
            if doc["doc_type"] == "boot":
                raise PermissionDeniedError(
                    f"Cannot change sensitivity on boot document '{doc['slug']}'; "
                    "boot documents enforce a fixed single sensitivity.",
                    code="boot_fixed_sensitivity",
                )

            segments = json.loads(entry["raw_segments_json"])
            by_id = {seg["seg_id"]: seg for seg in segments}
            if seg_ids is None:
                target_seg_ids = [seg["seg_id"] for seg in segments]
            else:
                if not isinstance(seg_ids, list) or len(seg_ids) == 0:
                    raise ValidationError("seg_ids must be a non-empty list when provided", code="invalid_seg_ids")
                missing = [sid for sid in seg_ids if sid not in by_id]
                if missing:
                    raise NotFoundError(
                        f"Segments not found in entry {entry_id}: {missing}",
                        code="segment_not_found",
                    )
                target_seg_ids = list(dict.fromkeys(seg_ids))

            if sensitivity == "light":
                if not confirm_declassify:
                    raise PermissionDeniedError(
                        "Declassifying dark -> light requires confirm_declassify=True.",
                        code="confirm_declassify_required",
                    )
                if not isinstance(reason, str) or not reason.strip():
                    raise ValidationError(
                        "Declassifying dark -> light requires a non-empty reason.",
                        code="reason_required",
                    )

            changed_to_dark_seg_ids: list[str] = []
            changed_to_light_seg_ids: list[str] = []
            for sid in target_seg_ids:
                seg = by_id[sid]
                prev = seg["sensitivity"]
                if prev != sensitivity:
                    seg["sensitivity"] = sensitivity
                    if sensitivity == "dark":
                        changed_to_dark_seg_ids.append(sid)
                    else:
                        changed_to_light_seg_ids.append(sid)

            new_version = int(entry["version"]) + 1
            new_has_dark = 1 if any(seg["sensitivity"] == "dark" for seg in segments) else 0
            new_raw_json = json.dumps(segments, ensure_ascii=False)
            new_sha = self._compute_content_sha256(
                target_type=doc["doc_type"],
                slug=doc["slug"],
                author=entry["author"],
                segments=segments,
            )

            conn.execute(
                """
                UPDATE entries
                SET raw_segments_json = ?,
                    content_sha256    = ?,
                    has_dark          = ?,
                    version           = ?,
                    updated_at        = ?
                WHERE id = ?
                """,
                (new_raw_json, new_sha, new_has_dark, new_version, now_str, entry_id),
            )
            self._record_and_prune_revisions(
                conn,
                entry_id=entry_id,
                doc_type=doc["doc_type"],
                version=new_version,
                raw_segments_json=new_raw_json,
                reason=reason or f"set_sensitivity:{sensitivity}",
                now_dt=now_dt,
                now_str=now_str,
            )

            placeholders = ",".join("?" for _ in target_seg_ids)
            affected_part_ids = [
                row["id"]
                for row in conn.execute(
                    f"SELECT id FROM parts WHERE entry_id = ? AND seg_id IN ({placeholders}) AND deleted_at IS NULL",
                    [entry_id, *target_seg_ids],
                ).fetchall()
            ]
            conn.execute(
                f"UPDATE parts SET sensitivity = ? WHERE entry_id = ? AND seg_id IN ({placeholders})",
                [sensitivity, entry_id, *target_seg_ids],
            )
            conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (now_str, doc["id"]))

            ratcheted: dict[str, list[str]] = {
                "bookmarks": [],
                "reminders": [],
                "postcards": [],
                "conflicts": [],
                "parts": [],
            }

            if sensitivity == "dark":
                # ZERO-WINDOW ATOMIC SEAL + ONE-WAY RATCHET in ONE BEGIN IMMEDIATE transaction.
                if doc["doc_type"] == "diary" and doc["diary_date"]:
                    self._reconcile_summary_zero_window(
                        conn,
                        diary_date=doc["diary_date"],
                        track="light",
                        now_str=now_str,
                    )
                    self._mark_existing_full_summaries_dirty(
                        conn,
                        diary_date=doc["diary_date"],
                        now_str=now_str,
                    )

                ratcheted = self._ratchet_sensitivity_dark(
                    conn,
                    entry_id=entry_id,
                    affected_part_ids=affected_part_ids,
                    now_str=now_str,
                )
            else:
                # Declassification (dark -> light): NEVER auto-declassify linked items!
                if doc["doc_type"] == "diary" and doc["diary_date"] and changed_to_light_seg_ids:
                    self._mark_summary_dirty_on_write(
                        conn,
                        diary_date=doc["diary_date"],
                        tracks=("light",),
                        now_str=now_str,
                    )
                    self._mark_existing_full_summaries_dirty(
                        conn,
                        diary_date=doc["diary_date"],
                        now_str=now_str,
                    )

        return {
            "entry_id": entry_id,
            "doc_id": doc["id"],
            "version": new_version,
            "sensitivity": sensitivity,
            "affected_seg_ids": target_seg_ids,
            "changed_to_dark_seg_ids": changed_to_dark_seg_ids,
            "changed_to_light_seg_ids": changed_to_light_seg_ids,
            "has_dark": bool(new_has_dark),
            "ratcheted": ratcheted,
        }

    def _mend_soft_delete(
        self,
        *,
        entry_id: str | None,
        doc_id: str | None,
        reason: str | None,
        now_dt: datetime,
        now_str: str,
    ) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValidationError("soft_delete requires a non-empty reason.", code="reason_required")
        if not entry_id and not doc_id:
            raise ValidationError(
                "soft_delete requires at least one of entry_id or doc_id.",
                code="missing_target",
            )

        purge_after_str = (now_dt + timedelta(days=self.config.trash_retention_days)).isoformat(timespec="seconds")

        with self.db.write_tx() as conn:
            affected_entry_ids: list[str] = []
            had_light_parts = False

            if entry_id and not doc_id:
                entry, doc = self._find_entry_with_doc(conn, entry_id)
                if entry["deleted_at"] is not None:
                    raise ConflictError(f"Entry {entry_id} is already in trash.", code="already_deleted")
                target_doc = doc
                affected_entry_ids = [entry_id]

                light_cnt = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM parts WHERE entry_id = ? AND sensitivity = 'light' AND deleted_at IS NULL",
                    (entry_id,),
                ).fetchone()["cnt"]
                had_light_parts = int(light_cnt) > 0

                conn.execute(
                    """
                    UPDATE entries
                    SET deleted_at = ?, purge_after = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (now_str, purge_after_str, now_str, entry_id),
                )
                conn.execute(
                    "UPDATE parts SET deleted_at = ? WHERE entry_id = ? AND deleted_at IS NULL",
                    (now_str, entry_id),
                )
                # Physically remove from FTS5 while keeping part_embeddings intact for zero-cost restore.
                conn.execute(
                    "DELETE FROM parts_fts WHERE part_id IN (SELECT id FROM parts WHERE entry_id = ?)",
                    (entry_id,),
                )
                self._delete_pending_job(conn, f"derive_entry:{entry_id}")
            else:
                assert doc_id is not None
                target_doc = self._find_doc(conn, doc_id)
                if target_doc is None:
                    raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")
                if target_doc["deleted_at"] is not None:
                    raise ConflictError(f"Document {target_doc['slug']} is already in trash.", code="already_deleted")

                entry_rows = conn.execute(
                    "SELECT id FROM entries WHERE doc_id = ? AND deleted_at IS NULL",
                    (target_doc["id"],),
                ).fetchall()
                affected_entry_ids = [row["id"] for row in entry_rows]

                light_cnt = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM parts WHERE doc_id = ? AND sensitivity = 'light' AND deleted_at IS NULL",
                    (target_doc["id"],),
                ).fetchone()["cnt"]
                had_light_parts = int(light_cnt) > 0

                conn.execute(
                    """
                    UPDATE documents
                    SET deleted_at = ?, purge_after = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (now_str, purge_after_str, now_str, target_doc["id"]),
                )
                conn.execute(
                    """
                    UPDATE entries
                    SET deleted_at = ?, purge_after = ?, updated_at = ?
                    WHERE doc_id = ? AND deleted_at IS NULL
                    """,
                    (now_str, purge_after_str, now_str, target_doc["id"]),
                )
                conn.execute(
                    "UPDATE parts SET deleted_at = ? WHERE doc_id = ? AND deleted_at IS NULL",
                    (now_str, target_doc["id"]),
                )
                conn.execute(
                    "DELETE FROM parts_fts WHERE part_id IN (SELECT id FROM parts WHERE doc_id = ?)",
                    (target_doc["id"],),
                )
                for eid in affected_entry_ids:
                    self._delete_pending_job(conn, f"derive_entry:{eid}")

            if target_doc["doc_type"] == "diary" and target_doc["diary_date"]:
                self._reconcile_summary_zero_window(
                    conn,
                    diary_date=target_doc["diary_date"],
                    track="light",
                    now_str=now_str,
                    only_if_exists=not had_light_parts,
                )
                self._reconcile_summary_zero_window(
                    conn,
                    diary_date=target_doc["diary_date"],
                    track="full",
                    now_str=now_str,
                )

        return {
            "soft_deleted": True,
            "doc_id": target_doc["id"],
            "doc_slug": target_doc["slug"],
            "entry_ids": affected_entry_ids,
            "deleted_at": now_str,
            "purge_after": purge_after_str,
            "reason": reason.strip(),
        }

    def _mend_restore(
        self,
        *,
        entry_id: str | None,
        doc_id: str | None,
        now_str: str,
    ) -> dict[str, Any]:
        if not entry_id and not doc_id:
            raise ValidationError(
                "restore requires at least one of entry_id or doc_id.",
                code="missing_target",
            )

        with self.db.write_tx() as conn:
            restored_entry_ids: list[str] = []
            restored_parts: list[sqlite3.Row] = []

            if entry_id and not doc_id:
                entry, target_doc = self._find_entry_with_doc(conn, entry_id)
                if entry["deleted_at"] is None:
                    raise ConflictError(f"Entry {entry_id} is not in trash.", code="not_deleted")

                if target_doc["doc_type"] == "boot":
                    other_active = conn.execute(
                        "SELECT id FROM entries WHERE doc_id = ? AND deleted_at IS NULL AND id != ? LIMIT 1",
                        (target_doc["id"], entry_id),
                    ).fetchone()
                    if other_active is not None:
                        raise ConflictError(
                            f"Boot document '{target_doc['slug']}' already has another active entry ({other_active['id']}).",
                            code="boot_entry_exists",
                        )

                if target_doc["deleted_at"] is not None:
                    conn.execute(
                        "UPDATE documents SET deleted_at = NULL, purge_after = NULL, updated_at = ? WHERE id = ?",
                        (now_str, target_doc["id"]),
                    )

                conn.execute(
                    "UPDATE entries SET deleted_at = NULL, purge_after = NULL, updated_at = ? WHERE id = ?",
                    (now_str, entry_id),
                )
                restored_entry_ids = [entry_id]
                restored_parts = conn.execute(
                    "SELECT id, content, sensitivity FROM parts WHERE entry_id = ?",
                    (entry_id,),
                ).fetchall()
                conn.execute("UPDATE parts SET deleted_at = NULL WHERE entry_id = ?", (entry_id,))
            else:
                assert doc_id is not None
                target_doc = self._find_doc(conn, doc_id)
                if target_doc is None:
                    raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")
                if target_doc["deleted_at"] is None:
                    raise ConflictError(f"Document {target_doc['slug']} is not in trash.", code="not_deleted")

                conn.execute(
                    "UPDATE documents SET deleted_at = NULL, purge_after = NULL, updated_at = ? WHERE id = ?",
                    (now_str, target_doc["id"]),
                )
                entry_rows = conn.execute(
                    "SELECT id FROM entries WHERE doc_id = ? AND deleted_at IS NOT NULL",
                    (target_doc["id"],),
                ).fetchall()
                restored_entry_ids = [row["id"] for row in entry_rows]
                conn.execute(
                    "UPDATE entries SET deleted_at = NULL, purge_after = NULL, updated_at = ? WHERE doc_id = ? AND deleted_at IS NOT NULL",
                    (now_str, target_doc["id"]),
                )
                restored_parts = conn.execute(
                    "SELECT id, content, sensitivity FROM parts WHERE doc_id = ? AND deleted_at IS NOT NULL",
                    (target_doc["id"],),
                ).fetchall()
                conn.execute(
                    "UPDATE parts SET deleted_at = NULL WHERE doc_id = ? AND deleted_at IS NOT NULL",
                    (target_doc["id"],),
                )

            # Re-insert FTS5 rows from parts.content while reusing existing part_embeddings untouched!
            has_restored_light = False
            for part in restored_parts:
                if part["sensitivity"] == "light":
                    has_restored_light = True
                conn.execute("DELETE FROM parts_fts WHERE part_id = ?", (part["id"],))
                tokens = self.tokenizer.tokenize_for_fts(part["content"])
                conn.execute(
                    "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
                    (part["id"], tokens),
                )

            if target_doc["doc_type"] == "diary" and target_doc["diary_date"]:
                tracks: tuple[str, ...] = ("light", "full") if has_restored_light else ("full",)
                self._mark_summary_dirty_on_write(
                    conn,
                    diary_date=target_doc["diary_date"],
                    tracks=tracks,
                    now_str=now_str,
                )

        return {
            "restored": True,
            "doc_id": target_doc["id"],
            "doc_slug": target_doc["slug"],
            "entry_ids": restored_entry_ids,
            "restored_part_count": len(restored_parts),
        }

    def _mend_set_doc_status(
        self,
        *,
        doc_id: str | None,
        status: str | None,
        now_str: str,
    ) -> dict[str, Any]:
        if not doc_id:
            raise ValidationError("doc_id is required for set_doc_status", code="missing_doc_id")
        if status not in _VALID_DOC_STATUSES:
            raise ValidationError(
                f"status must be 'active' or 'archived', got {status!r}",
                code="invalid_status",
            )

        with self.db.write_tx() as conn:
            doc = self._find_doc(conn, doc_id)
            if doc is None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")
            if doc["doc_type"] != "topic":
                raise ValidationError(
                    f"Only topic documents support status transitions; '{doc['slug']}' is {doc['doc_type']!r}.",
                    code="invalid_doc_type",
                )
            conn.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE id = ?",
                (status, now_str, doc["id"]),
            )

        return {
            "doc_id": doc["id"],
            "doc_slug": doc["slug"],
            "status": status,
            "updated_at": now_str,
        }

    def _mend_retry_derivation(
        self,
        *,
        entry_id: str | None,
        now_str: str,
    ) -> dict[str, Any]:
        if not entry_id:
            raise ValidationError("entry_id is required for retry_derivation", code="missing_entry_id")

        with self.db.write_tx() as conn:
            entry, doc = self._find_entry_with_doc(conn, entry_id)
            if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                raise NotFoundError(f"Entry is in trash: {entry_id}", code="entry_deleted")
            conn.execute(
                """
                UPDATE entries
                SET derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (now_str, entry_id),
            )
            self._enqueue_job(
                conn,
                job_type="derive_entry",
                dedup_key=f"derive_entry:{entry_id}",
                payload={
                    "entry_id": entry_id,
                    "expected_version": int(entry["version"]),
                    "skip_conflict_check": False,
                },
                priority=1,
                now_str=now_str,
            )

        return {
            "entry_id": entry_id,
            "version": int(entry["version"]),
            "derivation_status": "pending",
        }

    # ------------------------------------------------------------------
    # Public Tool C: leaf (read-only, zero dark existence leakage)
    # ------------------------------------------------------------------

    def leaf(
        self,
        action: str,
        *,
        doc_id: str | None = None,
        entry_id: str | None = None,
        doc_type: str | None = None,
        include_dark: bool = False,
        include_archived: bool = False,
        include_deleted: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Inspect documents, entries, and derivation status with strict light/dark isolation."""
        if action not in _VALID_LEAF_ACTIONS:
            raise ValidationError(
                f"Unsupported leaf action {action!r}; expected one of {sorted(_VALID_LEAF_ACTIONS)}",
                code="invalid_action",
            )
        if not _is_strict_int(limit) or limit < 1:
            raise ValidationError("limit must be an integer >= 1", code="invalid_pagination")
        if not _is_strict_int(offset) or offset < 0:
            raise ValidationError("offset must be an integer >= 0", code="invalid_pagination")
        if doc_type is not None and doc_type not in _VALID_DOC_TYPES:
            raise ValidationError(f"Invalid doc_type filter: {doc_type!r}", code="invalid_doc_type")

        with self.db.read_conn() as conn:
            if action == "get_doc":
                return self._leaf_get_doc(
                    conn,
                    doc_id=doc_id,
                    include_dark=include_dark,
                    include_deleted=include_deleted,
                    limit=limit,
                    offset=offset,
                )
            if action == "list_docs":
                return self._leaf_list_docs(
                    conn,
                    doc_type=doc_type,
                    include_dark=include_dark,
                    include_archived=include_archived,
                    include_deleted=include_deleted,
                    limit=limit,
                    offset=offset,
                )
            if action == "get_entry":
                return self._leaf_get_entry(
                    conn,
                    entry_id=entry_id,
                    include_dark=include_dark,
                    include_deleted=include_deleted,
                )
            return self._leaf_derivation_status(
                conn,
                entry_id=entry_id,
                doc_id=doc_id,
                include_dark=include_dark,
                include_deleted=include_deleted,
                limit=limit,
                offset=offset,
            )

    def _leaf_get_doc(
        self,
        conn: sqlite3.Connection,
        *,
        doc_id: str | None,
        include_dark: bool,
        include_deleted: bool,
        limit: int,
        offset: int,
    ) -> dict[str, Any]:
        if not doc_id:
            raise ValidationError("doc_id is required for leaf(get_doc)", code="missing_doc_id")

        doc = self._find_doc(conn, doc_id)
        if doc is None:
            raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")
        if doc["deleted_at"] is not None and not include_deleted:
            raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")
        if not include_dark and doc["doc_type"] == "boot" and doc["fixed_sensitivity"] == "dark":
            raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")

        del_clause = "" if include_deleted else "AND deleted_at IS NULL"
        rows = conn.execute(
            f"SELECT * FROM entries WHERE doc_id = ? {del_clause} ORDER BY seq ASC",
            (doc["id"],),
        ).fetchall()

        visible_entries: list[dict[str, Any]] = []
        for row in rows:
            serialized = self._serialize_entry(row, doc, include_dark=include_dark)
            if serialized is not None:
                visible_entries.append(serialized)

        # Zero existence leakage: dark-only diary/topic docs are indistinguishable from nonexistent in light mode.
        if not include_dark and doc["doc_type"] in ("diary", "topic") and len(visible_entries) == 0:
            if doc["doc_type"] == "diary" or len(rows) > 0:
                raise NotFoundError(f"Document not found: {doc_id}", code="doc_not_found")

        paged = visible_entries[offset : offset + limit]
        return {
            "document": self._serialize_doc(doc, entry_count=len(visible_entries)),
            "entries": paged,
            "total": len(visible_entries),
            "limit": limit,
            "offset": offset,
        }

    def _leaf_list_docs(
        self,
        conn: sqlite3.Connection,
        *,
        doc_type: str | None,
        include_dark: bool,
        include_archived: bool,
        include_deleted: bool,
        limit: int,
        offset: int,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if doc_type is not None:
            clauses.append("doc_type = ?")
            params.append(doc_type)
        if not include_deleted:
            clauses.append("deleted_at IS NULL")
        if not include_archived:
            clauses.append("(doc_type != 'topic' OR status = 'active')")
        if not include_dark:
            clauses.append("(doc_type != 'boot' OR fixed_sensitivity = 'light')")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        doc_rows = conn.execute(
            f"""
            SELECT * FROM documents
            {where_sql}
            ORDER BY
                CASE doc_type WHEN 'boot' THEN 0 WHEN 'topic' THEN 1 ELSE 2 END ASC,
                diary_date DESC,
                slug ASC
            """,
            params,
        ).fetchall()

        entry_del_clause = "" if include_deleted else "AND deleted_at IS NULL"
        visible_docs: list[dict[str, Any]] = []
        for doc in doc_rows:
            entry_rows = conn.execute(
                f"SELECT raw_segments_json FROM entries WHERE doc_id = ? {entry_del_clause}",
                (doc["id"],),
            ).fetchall()

            if include_dark:
                visible_count = len(entry_rows)
            else:
                visible_count = 0
                for erow in entry_rows:
                    segs = json.loads(erow["raw_segments_json"])
                    if any(s.get("sensitivity") == "light" for s in segs):
                        visible_count += 1
                # Omit dark-only diary docs (and dark-only topics) so dark date stamps/existence never leak.
                if doc["doc_type"] == "diary" and visible_count == 0:
                    continue
                if doc["doc_type"] == "topic" and len(entry_rows) > 0 and visible_count == 0:
                    continue

            visible_docs.append(self._serialize_doc(doc, entry_count=visible_count))

        paged = visible_docs[offset : offset + limit]
        return {
            "documents": paged,
            "total": len(visible_docs),
            "limit": limit,
            "offset": offset,
        }

    def _leaf_get_entry(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str | None,
        include_dark: bool,
        include_deleted: bool,
    ) -> dict[str, Any]:
        if not entry_id:
            raise ValidationError("entry_id is required for leaf(get_entry)", code="missing_entry_id")

        entry = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
        if entry is None:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (entry["doc_id"],)).fetchone()
        if doc is None:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")
        if not include_deleted and (entry["deleted_at"] is not None or doc["deleted_at"] is not None):
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")
        if not include_dark and doc["doc_type"] == "boot" and doc["fixed_sensitivity"] == "dark":
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")

        serialized = self._serialize_entry(entry, doc, include_dark=include_dark)
        if serialized is None:
            raise NotFoundError(f"Entry not found: {entry_id}", code="entry_not_found")

        return {
            "entry": serialized,
            "document": self._serialize_doc(doc),
        }

    def _leaf_derivation_status(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str | None,
        doc_id: str | None,
        include_dark: bool,
        include_deleted: bool,
        limit: int,
        offset: int,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if entry_id:
            clauses.append("e.id = ?")
            params.append(entry_id)
        if doc_id:
            clauses.append("(d.id = ? OR d.slug = ?)")
            params.extend([doc_id, doc_id])
        if not include_deleted:
            clauses.append("e.deleted_at IS NULL AND d.deleted_at IS NULL")
        if not include_dark:
            # Strict zero leakage: never reveal dark entries or their derivation errors in light mode.
            clauses.append("e.has_dark = 0 AND (d.doc_type != 'boot' OR d.fixed_sensitivity = 'light')")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT e.*, d.slug AS doc_slug, d.doc_type AS doc_type, d.diary_date AS diary_date
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            {where_sql}
            ORDER BY e.updated_at DESC, e.id ASC
            """,
            params,
        ).fetchall()

        counts: dict[str, int] = {
            "pending": 0,
            "running": 0,
            "ready": 0,
            "failed": 0,
            "skipped": 0,
        }
        items: list[dict[str, Any]] = []
        for row in rows:
            status_val = row["derivation_status"]
            counts[status_val] = counts.get(status_val, 0) + 1
            items.append(
                {
                    "entry_id": row["id"],
                    "doc_id": row["doc_id"],
                    "doc_slug": row["doc_slug"],
                    "doc_type": row["doc_type"],
                    "diary_date": row["diary_date"],
                    "version": int(row["version"]),
                    "derivation_status": status_val,
                    "derivation_attempts": int(row["derivation_attempts"]),
                    "derivation_error": row["derivation_error"],
                    "occurred_start": row["occurred_start"],
                    "recorded_tz": row["recorded_tz"],
                    "occurred_display": f"{row['occurred_start']} ({row['recorded_tz']})",
                    "created_at": row["created_at"],
                }
            )

        paged = items[offset : offset + limit]
        return {
            "counts": counts,
            "total": len(items),
            "entries": paged,
            "limit": limit,
            "offset": offset,
        }

    # ------------------------------------------------------------------
    # Internal Trash Summary & Human/CLI-Only Irreversible Purge
    # ------------------------------------------------------------------

    def get_trash_summary(
        self,
        *,
        include_dark: bool = False,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Return trash count & earliest days remaining. Light mode counts strictly has_dark=0 entries."""
        now_dt, _ = self._resolve_now(now)
        with self.db.read_conn() as conn:
            dark_clause = (
                ""
                if include_dark
                else "AND e.has_dark = 0 AND (d.doc_type != 'boot' OR d.fixed_sensitivity = 'light')"
            )
            rows = conn.execute(
                f"""
                SELECT e.id, e.purge_after
                FROM entries e
                JOIN documents d ON d.id = e.doc_id
                WHERE e.deleted_at IS NOT NULL
                  {dark_clause}
                """
            ).fetchall()

        count = len(rows)
        if count == 0:
            return {
                "count": 0,
                "earliest_purge_after": None,
                "earliest_days_remaining": None,
                "notice": None,
            }

        earliest_dt: datetime | None = None
        earliest_str: str | None = None
        for row in rows:
            pa = row["purge_after"]
            if not pa:
                continue
            dt = parse_iso(pa, default_tz=self.config.user_tz)
            if earliest_dt is None or dt < earliest_dt:
                earliest_dt = dt
                earliest_str = pa

        days_remaining: int | None = None
        if earliest_dt is not None:
            remaining_sec = (earliest_dt - now_dt).total_seconds()
            days_remaining = max(0, math.ceil(remaining_sec / 86400.0))

        notice = (
            f"回收站现有 {count} 条，最早 {days_remaining} 天后清理"
            if days_remaining is not None
            else f"回收站现有 {count} 条"
        )
        return {
            "count": count,
            "earliest_purge_after": earliest_str,
            "earliest_days_remaining": days_remaining,
            "notice": notice,
        }

    def _purge_entry_in_tx(
        self,
        conn: sqlite3.Connection,
        entry_id: str,
        *,
        now_str: str,
    ) -> dict[str, Any]:
        entry, doc = self._find_entry_with_doc(conn, entry_id)
        part_rows = conn.execute(
            "SELECT id, sensitivity FROM parts WHERE entry_id = ?",
            (entry_id,),
        ).fetchall()
        part_ids = [row["id"] for row in part_rows]
        had_light_parts = any(row["sensitivity"] == "light" for row in part_rows)

        if part_ids:
            placeholders = ",".join("?" for _ in part_ids)
            conn.execute(f"DELETE FROM part_embeddings WHERE part_id IN ({placeholders})", part_ids)
            conn.execute(f"DELETE FROM parts_fts WHERE part_id IN ({placeholders})", part_ids)
            conn.execute(
                f"DELETE FROM conflicts WHERE new_part_id IN ({placeholders}) OR existing_part_id IN ({placeholders})",
                part_ids + part_ids,
            )
            conn.execute(
                f"""
                DELETE FROM sensitivity_links
                WHERE (source_type = 'part' AND source_id IN ({placeholders}))
                   OR (target_type = 'part' AND target_id IN ({placeholders}))
                """,
                part_ids + part_ids,
            )

        conn.execute(
            """
            DELETE FROM sensitivity_links
            WHERE (source_type = 'entry' AND source_id = ?)
               OR (target_type = 'entry' AND target_id = ?)
            """,
            (entry_id, entry_id),
        )

        # Detach FK references on independent 1.5-phase tables without downgrading their sensitivity
        conn.execute("UPDATE bookmarks SET source_entry_id = NULL WHERE source_entry_id = ?", (entry_id,))
        conn.execute("UPDATE reminders SET source_entry_id = NULL WHERE source_entry_id = ?", (entry_id,))
        conn.execute("UPDATE postcards SET source_entry_id = NULL WHERE source_entry_id = ?", (entry_id,))

        conn.execute("DELETE FROM parts WHERE entry_id = ?", (entry_id,))
        conn.execute("DELETE FROM entry_revisions WHERE entry_id = ?", (entry_id,))
        conn.execute("DELETE FROM jobs WHERE dedup_key = ?", (f"derive_entry:{entry_id}",))
        conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))

        if doc["doc_type"] == "diary" and doc["diary_date"]:
            self._reconcile_summary_zero_window(
                conn,
                diary_date=doc["diary_date"],
                track="light",
                now_str=now_str,
                only_if_exists=not had_light_parts,
            )
            self._reconcile_summary_zero_window(
                conn,
                diary_date=doc["diary_date"],
                track="full",
                now_str=now_str,
            )

        return {
            "purged": True,
            "entry_id": entry_id,
            "doc_id": doc["id"],
            "purged_parts": len(part_ids),
        }

    def purge_entry(
        self,
        entry_id: str,
        *,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Irreversible human/CLI-only physical purge of an entry and all derived traces."""
        _, now_str = self._resolve_now(now)
        with self.db.write_tx() as conn:
            return self._purge_entry_in_tx(conn, entry_id, now_str=now_str)

    def purge_expired_trash(
        self,
        *,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Background GC / CLI physical purge for trash entries past purge_after."""
        now_dt, now_str = self._resolve_now(now)
        purged_entry_ids: list[str] = []
        purged_doc_ids: list[str] = []

        with self.db.write_tx() as conn:
            entry_rows = conn.execute(
                """
                SELECT id, purge_after
                FROM entries
                WHERE deleted_at IS NOT NULL AND purge_after IS NOT NULL
                """
            ).fetchall()

            for row in entry_rows:
                pa_dt = parse_iso(row["purge_after"], default_tz=self.config.user_tz)
                if pa_dt <= now_dt:
                    self._purge_entry_in_tx(conn, row["id"], now_str=now_str)
                    purged_entry_ids.append(row["id"])

            doc_rows = conn.execute(
                """
                SELECT id, purge_after
                FROM documents
                WHERE deleted_at IS NOT NULL AND purge_after IS NOT NULL
                """
            ).fetchall()

            for drow in doc_rows:
                pa_dt = parse_iso(drow["purge_after"], default_tz=self.config.user_tz)
                if pa_dt <= now_dt:
                    remaining = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM entries WHERE doc_id = ?",
                        (drow["id"],),
                    ).fetchone()["cnt"]
                    if int(remaining) == 0:
                        conn.execute("DELETE FROM documents WHERE id = ?", (drow["id"],))
                        purged_doc_ids.append(drow["id"])

        return {
            "purged_entry_ids": purged_entry_ids,
            "purged_doc_ids": purged_doc_ids,
            "purged_count": len(purged_entry_ids),
        }
