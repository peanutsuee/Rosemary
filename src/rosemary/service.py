"""Core domain service layer for Rosemary (wake, ink, leaf, recall, mend, bookmark, remind, postcard, backup, trash & purge)."""

from __future__ import annotations

import calendar
import copy
import hashlib
import json
import math
import random
import re
import sqlite3
import uuid
from collections import deque
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from typing import Any

from rosemary.config import RosemaryConfig
from rosemary.conflicts import resolve_preserved_supersession, snapshot_part_supersessions
from rosemary.db import Database
from rosemary.errors import (
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    ValidationError,
)
from rosemary.preferences import match_preference_notes as _match_preference_notes
from rosemary.providers import EmbeddingProvider, LLMProvider, normalize_cues
from rosemary.retrieval import load_light_boot_custom_terms, recall_parts
from rosemary.sensitivity import SensitivityScanner
from rosemary.summaries import compute_wake_windows, seal_overdue_summaries
from rosemary.time_utils import (
    compute_diary_date,
    format_absolute_date,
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
_VALID_WAKE_MODES = frozenset({"day", "night", "code"})
_VALID_LEAF_ACTIONS = frozenset({"get_doc", "list_docs", "get_entry", "derivation_status"})
_VALID_MEND_ACTIONS = frozenset(
    {
        "patch_entry",
        "edit_entry",
        "undo_entry",
        "set_sensitivity",
        "set_resurface",
        "soft_delete",
        "restore",
        "set_doc_status",
        "retry_derivation",
        "supersede_part",
        "dismiss_conflict",
    }
)
_VALID_CONFLICT_STATUSES = frozenset({"pending", "superseded", "dismissed"})
_VALID_BOOKMARK_ACTIONS = frozenset({"list", "upsert", "append_log", "close"})
_VALID_BOOKMARK_KINDS = frozenset({"since", "countdown", "ongoing"})
_VALID_BOOKMARK_SCOPES = frozenset({"global", "talk", "code"})
_VALID_REMIND_ACTIONS = frozenset({"list", "upsert", "complete", "snooze", "delete"})
_VALID_RECURRENCES = frozenset({"daily", "weekly", "monthly", "yearly", "every_n_days"})
_VALID_POSTCARD_ACTIONS = frozenset({"write", "list", "archive"})
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_NORMAL_REVISION_LIMIT = 5
_BOOT_MIN_REVISIONS = 30
_BOOT_MIN_RETENTION_DAYS = 90
_DEDUP_WINDOW_SECONDS = 300
_WAKE_TODAY_FALLBACK_LIMIT = 10


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _estimate_tokens(text: str) -> int:
    """Deterministic monotonic token estimator for token_budget pruning."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf")
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def _compact_snippet(text: str, max_chars: int = 160) -> str:
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


class RosemaryService:
    """Unified transactional domain service for Rosemary MCP tools, HTTP API, and CLI."""

    def __init__(
        self,
        config: RosemaryConfig,
        db: Database | None = None,
        scanner: SensitivityScanner | None = None,
        tokenizer: ChineseTokenizer | None = None,
        llm_provider: LLMProvider | None = None,
        embed_provider: EmbeddingProvider | None = None,
        *,
        gate_llm_provider: LLMProvider | None = None,
        summary_llm_provider: LLMProvider | None = None,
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
        self.llm_provider: LLMProvider | None = llm_provider
        self._gate_llm_provider: LLMProvider | None = gate_llm_provider
        self._summary_llm_provider: LLMProvider | None = summary_llm_provider
        self.embed_provider: EmbeddingProvider | None = embed_provider
        self.sync_light_boot_tokenizer()

    @property
    def gate_llm_provider(self) -> LLMProvider | None:
        """Gate/classification LLM slot (falls back to `llm_provider` when not separately configured)."""
        return self._gate_llm_provider if self._gate_llm_provider is not None else self.llm_provider

    @gate_llm_provider.setter
    def gate_llm_provider(self, provider: LLMProvider | None) -> None:
        self._gate_llm_provider = provider

    @property
    def summary_llm_provider(self) -> LLMProvider | None:
        """Summary/writing LLM slot (falls back to `llm_provider` when not separately configured)."""
        return self._summary_llm_provider if self._summary_llm_provider is not None else self.llm_provider

    @summary_llm_provider.setter
    def summary_llm_provider(self, provider: LLMProvider | None) -> None:
        self._summary_llm_provider = provider

    def match_preference_notes(
        self,
        query: str,
        *,
        include_dark: bool = False,
    ) -> list[dict[str, Any]]:
        """Match deterministic zero-vector preference/taboo notes against `query`.

        When `include_dark=False`, dark notes (`boot:intimate` and dark bookmarks) are NEVER read.
        """
        return _match_preference_notes(self.db, query, include_dark=include_dark)

    def sync_light_boot_tokenizer(self) -> list[str]:
        """Load custom terms from light boot documents into the tokenizer (never dark boot docs)."""
        with self.db.read_conn() as conn:
            return load_light_boot_custom_terms(conn, self.tokenizer)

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
    def _normalize_category(category: str | None) -> str | None:
        if category is None:
            return None
        if not isinstance(category, str):
            raise ValidationError("category must be a string", code="invalid_category")
        cleaned = category.strip().lower()
        if not cleaned:
            raise ValidationError("category must be a non-empty string", code="invalid_category")
        return cleaned

    @staticmethod
    def _empty_ratcheted() -> dict[str, list[str]]:
        return {
            "bookmarks": [],
            "bookmark_logs": [],
            "reminders": [],
            "postcards": [],
            "conflicts": [],
            "parts": [],
        }

    @staticmethod
    def _merge_ratcheted(target: dict[str, list[str]], addition: dict[str, list[str]]) -> None:
        for key in ("bookmarks", "bookmark_logs", "reminders", "postcards", "conflicts", "parts"):
            bucket = target.setdefault(key, [])
            for item_id in addition.get(key, ()):
                if item_id not in bucket:
                    bucket.append(item_id)

    def _ratchet_topic_entries_dark(
        self,
        conn: sqlite3.Connection,
        *,
        doc_id: str,
        now_str: str,
    ) -> dict[str, list[str]]:
        """Ratchet all auxiliary items linked to any entry of a topic transitioning to dark."""
        combined = self._empty_ratcheted()
        entry_rows = conn.execute("SELECT id FROM entries WHERE doc_id = ?", (doc_id,)).fetchall()
        for entry_row in entry_rows:
            eid = entry_row["id"]
            part_ids = [
                r["id"]
                for r in conn.execute("SELECT id FROM parts WHERE entry_id = ?", (eid,)).fetchall()
            ]
            sub = self._ratchet_sensitivity_dark(
                conn,
                entry_id=eid,
                affected_part_ids=part_ids,
                now_str=now_str,
            )
            self._merge_ratcheted(combined, sub)
        return combined

    def _upgrade_topic_dark_if_needed(
        self,
        conn: sqlite3.Connection,
        *,
        doc: sqlite3.Row | None = None,
        doc_id: str | None = None,
        now_str: str,
    ) -> dict[str, list[str]] | None:
        """One-way ratchet: atomically upgrade a topic document to fixed_sensitivity='dark'
        and ratchet all existing entries of that topic via _ratchet_sensitivity_dark.
        """
        if doc is not None:
            if doc["doc_type"] != "topic":
                return None
            if doc["fixed_sensitivity"] == "dark":
                return None
            target_doc_id = doc["id"]
        elif doc_id is not None:
            target_doc_id = doc_id
        else:
            return None

        cur = conn.execute(
            """
            UPDATE documents
            SET fixed_sensitivity = 'dark', updated_at = ?
            WHERE id = ? AND doc_type = 'topic' AND COALESCE(fixed_sensitivity, 'light') != 'dark'
            """,
            (now_str, target_doc_id),
        )
        if cur.rowcount <= 0:
            return None
        return self._ratchet_topic_entries_dark(conn, doc_id=target_doc_id, now_str=now_str)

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

            raw_allow_resurface = raw.get("allow_resurface", True)
            if not isinstance(raw_allow_resurface, bool):
                raise ValidationError(
                    f"segment at index {idx} allow_resurface must be a boolean",
                    code="invalid_allow_resurface",
                )

            normalized.append(
                {
                    "seg_id": seg_id,
                    "content": content,
                    "sensitivity": sensitivity,
                    "verbatim": bool(raw.get("verbatim", False)),
                    "playful": bool(raw.get("playful", False)),
                    "keep_longer": bool(raw.get("keep_longer", False)),
                    "allow_resurface": raw_allow_resurface,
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
        seg_payloads: list[dict[str, Any]] = []
        for seg in segments:
            item: dict[str, Any] = {
                "content": seg["content"],
                "sensitivity": seg["sensitivity"],
                "verbatim": bool(seg.get("verbatim", False)),
                "playful": bool(seg.get("playful", False)),
                "keep_longer": bool(seg.get("keep_longer", False)),
            }
            if not bool(seg.get("allow_resurface", True)):
                item["allow_resurface"] = False
            seg_payloads.append(item)
        canonical = {
            "target_type": target_type,
            "slug": slug,
            "author": author,
            "segments": seg_payloads,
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
        supersession_by_seg_content: dict[tuple[str, str], tuple[str, str | None, str | None]] | None = None,
        uniform_supersession_by_seg: dict[str, tuple[str, str | None, str | None]] | None = None,
    ) -> list[str]:
        part_ids: list[str] = []
        by_sc = supersession_by_seg_content or {}
        by_seg = uniform_supersession_by_seg or {}
        for idx, seg in enumerate(segments):
            part_id = _new_id("prt")
            source = "verbatim_bypass" if seg["verbatim"] else "raw_fallback"
            sup_at, sup_by, sup_reason = resolve_preserved_supersession(
                seg_id=seg["seg_id"],
                content=seg["content"],
                by_seg_content=by_sc,
                uniform_by_seg=by_seg,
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
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, ?)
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
                    int(bool(seg.get("allow_resurface", True))),
                    sup_at,
                    sup_by,
                    sup_reason,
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
        by_seg_content, uniform_by_seg = snapshot_part_supersessions(conn, entry_id)
        old_part_rows = conn.execute("SELECT id FROM parts WHERE entry_id = ?", (entry_id,)).fetchall()
        old_part_ids = [row["id"] for row in old_part_rows]
        if old_part_ids:
            placeholders = ",".join("?" for _ in old_part_ids)
            conn.execute(f"DELETE FROM parts_fts WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(f"DELETE FROM part_cue_embeddings WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(f"DELETE FROM part_embeddings WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(
                f"DELETE FROM conflicts WHERE new_part_id IN ({placeholders}) OR existing_part_id IN ({placeholders})",
                old_part_ids + old_part_ids,
            )
            conn.execute(
                f"""
                DELETE FROM sensitivity_links
                WHERE (source_type = 'part' AND source_id IN ({placeholders}))
                   OR (target_type = 'part' AND target_id IN ({placeholders}))
                """,
                old_part_ids + old_part_ids,
            )
            conn.execute("DELETE FROM parts WHERE entry_id = ?", (entry_id,))
        return self._insert_immediate_parts(
            conn,
            entry_id=entry_id,
            doc_id=doc_id,
            segments=segments,
            now_str=now_str,
            supersession_by_seg_content=by_seg_content,
            uniform_supersession_by_seg=uniform_by_seg,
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
        skip_conflict_check: bool = False,
    ) -> None:
        today_str = compute_diary_date(now_str, self.config.user_tz, self.config.day_cutoff)
        today_date = date.fromisoformat(today_str)
        week_key = iso_week_key(diary_date)
        week_end = monday_of(diary_date) + timedelta(days=6)

        targets: list[tuple[str, str]] = [("day", diary_date)]
        # Hard ironclad rule: NEVER create/seal or trigger weekly summary LLM for an unfinished natural week.
        if week_end < today_date:
            targets.append(("week", week_key))
        else:
            # If a legacy/pre-existing week row exists for an unfinished week, break its lock to dirty without enqueuing LLM.
            for track in tracks:
                entry_cnt, _ = self._count_active_diary_parts(
                    conn,
                    granularity="week",
                    period_key=week_key,
                    track=track,
                    diary_date=diary_date,
                )
                conn.execute(
                    """
                    UPDATE summaries
                    SET status = 'dirty', entry_count = ?, updated_at = ?
                    WHERE granularity = 'week' AND period_key = ? AND track = ?
                    """,
                    (entry_cnt, now_str, week_key, track),
                )

        for granularity, period_key in targets:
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
                payload: dict[str, Any] = {
                    "granularity": granularity,
                    "period_key": period_key,
                    "track": track,
                }
                if skip_conflict_check:
                    payload["skip_conflict_check"] = True
                self._enqueue_job(
                    conn,
                    job_type="refresh_summary",
                    dedup_key=f"refresh_summary:{granularity}:{period_key}:{track}",
                    payload=payload,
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
        today_str = compute_diary_date(now_str, self.config.user_tz, self.config.day_cutoff)
        today_date = date.fromisoformat(today_str)
        week_key = iso_week_key(diary_date)
        week_end = monday_of(diary_date) + timedelta(days=6)
        week_is_unfinished = week_end >= today_date

        for granularity, period_key in (("day", diary_date), ("week", week_key)):
            dedup_key = f"refresh_summary:{granularity}:{period_key}:{track}"
            if granularity == "week" and week_is_unfinished:
                # Never seal or enqueue LLM weekly summary for an unfinished natural week;
                # wipe any legacy stale week row/job if present so zero leakage occurs.
                conn.execute(
                    "DELETE FROM summaries WHERE granularity = 'week' AND period_key = ? AND track = ?",
                    (period_key, track),
                )
                self._delete_pending_job(conn, dedup_key)
                continue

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
        today_str = compute_diary_date(now_str, self.config.user_tz, self.config.day_cutoff)
        today_date = date.fromisoformat(today_str)
        week_key = iso_week_key(diary_date)
        week_end = monday_of(diary_date) + timedelta(days=6)
        targets: list[tuple[str, str]] = [("day", diary_date)]
        if week_end < today_date:
            targets.append(("week", week_key))
        for granularity, period_key in targets:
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
        ratcheted = self._empty_ratcheted()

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
                for log_row in conn.execute(
                    "SELECT id FROM bookmark_logs WHERE bookmark_id = ?",
                    (target_id,),
                ).fetchall():
                    lcur = conn.execute(
                        "UPDATE bookmark_logs SET sensitivity = 'dark' WHERE id = ? AND sensitivity != 'dark'",
                        (log_row["id"],),
                    )
                    if lcur.rowcount > 0 and log_row["id"] not in ratcheted["bookmark_logs"]:
                        ratcheted["bookmark_logs"].append(log_row["id"])
                    _push("bookmark_log", log_row["id"])
            elif target_type == "bookmark_log":
                cur = conn.execute(
                    "UPDATE bookmark_logs SET sensitivity = 'dark' WHERE id = ? AND sensitivity != 'dark'",
                    (target_id,),
                )
                if cur.rowcount > 0 and target_id not in ratcheted["bookmark_logs"]:
                    ratcheted["bookmark_logs"].append(target_id)
                parent_row = conn.execute(
                    "SELECT bookmark_id FROM bookmark_logs WHERE id = ?",
                    (target_id,),
                ).fetchone()
                if parent_row is not None:
                    parent_bm_id = parent_row["bookmark_id"]
                    _upgrade_target("bookmark", parent_bm_id)
                    _push("bookmark", parent_bm_id)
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
            ("bookmark_logs", "bookmark_log"),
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
        elif doc["doc_type"] == "topic":
            payload["category"] = doc["category"] or "code"
            payload["fixed_sensitivity"] = doc["fixed_sensitivity"] or "light"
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
            "allow_resurface": bool(entry["allow_resurface"]),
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
        category: str | None = None,
        idempotency_key: str | None = None,
        allow_duplicate: bool = False,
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
        enqueue_summary: bool = True,
        enqueue_derive: bool = True,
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
        if fixed_sensitivity is not None and fixed_sensitivity not in _VALID_SENSITIVITIES:
            raise ValidationError(
                f"fixed_sensitivity must be 'light' or 'dark', got {fixed_sensitivity!r}",
                code="invalid_sensitivity",
            )
        normalized_category = self._normalize_category(category) if target_type == "topic" else None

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
            if isinstance(title, str) and title.strip():
                doc_title = title.strip()
            elif slug == "boot:preferences":
                doc_title = "喜好与雷区便签"
            else:
                doc_title = slug.removeprefix("boot:")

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
                        "allow_resurface": bool(existing_idem["allow_resurface"]),
                        "deduplicated": True,
                        "dedup_reason": "idempotency_key",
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
                if not allow_duplicate:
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
                                "allow_resurface": bool(recent["allow_resurface"]),
                                "deduplicated": True,
                                "dedup_reason": "recent_window",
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

                doc_category: str | None = None
                if target_type == "topic":
                    if normalized_category is not None:
                        conn.execute(
                            "UPDATE documents SET category = ?, updated_at = ? WHERE id = ?",
                            (normalized_category, server_now, doc["id"]),
                        )
                        doc_category = normalized_category
                    else:
                        doc_category = doc["category"] or "code"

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
                if target_type == "topic":
                    if doc_fixed_sens != "dark" and fixed_sensitivity == "dark":
                        self._upgrade_topic_dark_if_needed(conn, doc=doc, now_str=server_now)
                        doc_fixed_sens = "dark"
                    elif doc_fixed_sens is None:
                        conn.execute(
                            "UPDATE documents SET fixed_sensitivity = 'light', updated_at = ? WHERE id = ?",
                            (server_now, doc_id),
                        )
                        doc_fixed_sens = "light"
            else:
                doc_id = slug
                doc_fixed_sens = None
                doc_category = None
                boot_profiles_json: str | None = None

                if target_type == "boot":
                    if slug == "boot:preferences":
                        if fixed_sensitivity == "dark":
                            raise ValidationError(
                                "Boot document 'boot:preferences' is strictly light-only; "
                                "store dark preferences in 'boot:intimate' instead.",
                                code="boot_sensitivity_mismatch",
                            )
                        doc_fixed_sens = "light"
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
                            profiles_list = []
                    else:
                        if fixed_sensitivity is not None:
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
                            profiles_list = ["night"] if doc_fixed_sens == "dark" else ["day", "night"]
                    boot_profiles_json = json.dumps(profiles_list, ensure_ascii=False)
                elif target_type == "topic":
                    doc_category = normalized_category or "code"
                    doc_fixed_sens = "dark" if fixed_sensitivity == "dark" else "light"

                conn.execute(
                    """
                    INSERT INTO documents (
                        id, doc_type, slug, title, summary_hint, category,
                        boot_profiles_json, fixed_sensitivity, diary_date,
                        status, deleted_at, purge_after, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, NULL, ?, ?)
                    """,
                    (
                        doc_id,
                        target_type,
                        slug,
                        doc_title,
                        summary_hint if target_type == "topic" else None,
                        doc_category if target_type == "topic" else None,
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
            entry_allow_resurface = 1 if any(bool(seg.get("allow_resurface", True)) for seg in final_segments) else 0

            # One-way topic sensitivity ratchet: any dark/auto-upgraded segment upgrades topic to dark atomically.
            if target_type == "topic" and has_dark and doc_fixed_sens != "dark":
                self._upgrade_topic_dark_if_needed(conn, doc_id=doc_id, now_str=server_now)
                doc_fixed_sens = "dark"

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
                    raw_segments_json, has_dark, allow_resurface, version,
                    derivation_status, derivation_attempts, derivation_error,
                    meta_json, deleted_at, purge_after, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'pending', 0, NULL, ?, NULL, NULL, ?, ?)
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
                    entry_allow_resurface,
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
            if enqueue_summary and target_type == "diary" and diary_date is not None:
                affected_tracks: tuple[str, ...] = ("light", "full") if has_light else ("full",)
                self._mark_summary_dirty_on_write(
                    conn,
                    diary_date=diary_date,
                    tracks=affected_tracks,
                    now_str=server_now,
                    priority=job_priority,
                    skip_conflict_check=skip_conflict_check,
                )

            if enqueue_derive:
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

        if target_type == "boot" and doc_fixed_sens == "light":
            self.sync_light_boot_tokenizer()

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
            "allow_resurface": bool(entry_allow_resurface),
            "deduplicated": False,
            "dedup_reason": None,
            "auto_upgraded_segments": auto_upgraded_segments,
            "reactivated": reactivated,
            "part_ids": part_ids,
        }
        if target_type == "topic":
            result["category"] = doc_category or "code"
            result["fixed_sensitivity"] = doc_fixed_sens or "light"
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
        part_id: str | None = None,
        conflict_id: str | None = None,
        superseded_by_part_id: str | None = None,
        expected_version: int | None = None,
        patches: list[dict[str, str]] | None = None,
        segments: list[dict[str, Any]] | None = None,
        target_version: int | None = None,
        sensitivity: str | None = None,
        seg_ids: list[str] | None = None,
        confirm_remove_dark: bool = False,
        confirm_declassify: bool = False,
        allow_resurface: bool | None = None,
        status: str | None = None,
        reason: str | None = None,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Modify, undo, reclassify, soft-delete, restore, archive, supersede, dismiss conflicts, or retry."""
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
                confirm_remove_dark=confirm_remove_dark,
                confirm_declassify=confirm_declassify,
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
        if action == "set_resurface":
            return self._mend_set_resurface(
                entry_id=entry_id,
                part_id=part_id,
                allow_resurface=allow_resurface,
                reason=reason,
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
        if action == "supersede_part":
            return self._mend_supersede_part(
                part_id=part_id,
                conflict_id=conflict_id,
                superseded_by_part_id=superseded_by_part_id,
                reason=reason,
                now_str=now_str,
            )
        if action == "dismiss_conflict":
            return self._mend_dismiss_conflict(
                conflict_id=conflict_id,
                reason=reason,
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
            ratcheted = self._empty_ratcheted()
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
            if doc["doc_type"] == "topic" and new_has_dark:
                topic_ratcheted = self._upgrade_topic_dark_if_needed(conn, doc=doc, now_str=now_str)
                if topic_ratcheted:
                    self._merge_ratcheted(ratcheted, topic_ratcheted)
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

        if doc["doc_type"] == "boot" and doc["fixed_sensitivity"] == "light":
            self.sync_light_boot_tokenizer()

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

            ratcheted = self._empty_ratcheted()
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
            new_allow_resurface = 1 if any(bool(seg.get("allow_resurface", True)) for seg in final_segments) else 0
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
                    allow_resurface     = ?,
                    version             = ?,
                    derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (new_raw_json, new_sha, new_has_dark, new_allow_resurface, new_version, now_str, entry_id),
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
            if doc["doc_type"] == "topic" and new_has_dark:
                topic_ratcheted = self._upgrade_topic_dark_if_needed(conn, doc=doc, now_str=now_str)
                if topic_ratcheted:
                    self._merge_ratcheted(ratcheted, topic_ratcheted)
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

        if doc["doc_type"] == "boot" and doc["fixed_sensitivity"] == "light":
            self.sync_light_boot_tokenizer()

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
        confirm_remove_dark: bool,
        confirm_declassify: bool,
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
            old_dark = [seg for seg in old_segments if seg["sensitivity"] == "dark"]
            old_dark_count = len(old_dark)
            old_light_ids = {seg["seg_id"] for seg in old_segments if seg["sensitivity"] == "light"}

            raw_restored_segments = json.loads(rev["raw_segments_json"])

            # Guard against unconfirmed declassification or removal of existing dark segments via undo.
            if old_dark:
                restored_by_id = {seg["seg_id"]: seg for seg in raw_restored_segments}
                would_declassify_dark = any(
                    seg["seg_id"] in restored_by_id and restored_by_id[seg["seg_id"]]["sensitivity"] != "dark"
                    for seg in old_dark
                )
                would_remove_dark = any(seg["seg_id"] not in restored_by_id for seg in old_dark)

                if would_declassify_dark:
                    if not confirm_declassify:
                        raise PermissionDeniedError(
                            "Undoing an entry that declassifies existing dark segments requires "
                            "confirm_declassify=True.",
                            code="confirm_declassify_required",
                        )
                    if not isinstance(reason, str) or not reason.strip():
                        raise ValidationError(
                            "Undoing an entry that declassifies existing dark segments requires a non-empty reason.",
                            code="reason_required",
                        )
                if would_remove_dark and not confirm_remove_dark:
                    raise PermissionDeniedError(
                        "Undoing an entry that removes existing dark segments requires "
                        "confirm_remove_dark=True.",
                        code="confirm_remove_dark_required",
                    )

            # Re-run explicit-wordlist hard floor & boot single-sensitivity enforcement on restored revision.
            restored_segments, auto_upgraded_segments = self._apply_sensitivity_guard(
                doc_type=doc["doc_type"],
                doc_slug=doc["slug"],
                fixed_sensitivity=doc["fixed_sensitivity"],
                segments=raw_restored_segments,
            )

            restored_dark_segs = [seg for seg in restored_segments if seg["sensitivity"] == "dark"]
            restored_has_dark = bool(restored_dark_segs)
            restored_has_light = any(seg["sensitivity"] == "light" for seg in restored_segments)
            restored_dark_count = len(restored_dark_segs)

            light_to_dark = (
                bool(auto_upgraded_segments)
                or (not bool(entry["has_dark"]) and restored_has_dark)
                or any(seg["seg_id"] in old_light_ids for seg in restored_dark_segs)
                or restored_dark_count > old_dark_count
            )

            ratcheted = self._empty_ratcheted()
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
            new_allow_resurface = 1 if any(bool(seg.get("allow_resurface", True)) for seg in restored_segments) else 0
            new_raw_json = json.dumps(restored_segments, ensure_ascii=False)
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
                    allow_resurface     = ?,
                    version             = ?,
                    derivation_status   = 'pending',
                    derivation_attempts = 0,
                    derivation_error    = NULL,
                    updated_at          = ?
                WHERE id = ?
                """,
                (new_raw_json, new_sha, int(restored_has_dark), new_allow_resurface, new_version, now_str, entry_id),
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
            if doc["doc_type"] == "topic" and restored_has_dark:
                topic_ratcheted = self._upgrade_topic_dark_if_needed(conn, doc=doc, now_str=now_str)
                if topic_ratcheted:
                    self._merge_ratcheted(ratcheted, topic_ratcheted)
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

        if doc["doc_type"] == "boot" and doc["fixed_sensitivity"] == "light":
            self.sync_light_boot_tokenizer()

        return {
            "entry_id": entry_id,
            "doc_id": doc["id"],
            "version": new_version,
            "restored_from_version": int(rev["version"]),
            "has_dark": bool(restored_has_dark),
            "auto_upgraded_segments": auto_upgraded_segments,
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
            ratcheted = self._empty_ratcheted()
            if doc["doc_type"] == "topic" and (sensitivity == "dark" or new_has_dark):
                topic_ratcheted = self._upgrade_topic_dark_if_needed(conn, doc=doc, now_str=now_str)
                if topic_ratcheted:
                    self._merge_ratcheted(ratcheted, topic_ratcheted)
            conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (now_str, doc["id"]))

            if sensitivity == "dark":
                # If external dark derivation is disabled, remove external part & cue vectors on newly darkened parts.
                if not self.config.allow_external_dark_derivation and affected_part_ids:
                    part_ph = ",".join("?" for _ in affected_part_ids)
                    conn.execute(
                        f"DELETE FROM part_cue_embeddings WHERE part_id IN ({part_ph})",
                        affected_part_ids,
                    )
                    conn.execute(
                        f"DELETE FROM part_embeddings WHERE part_id IN ({part_ph})",
                        affected_part_ids,
                    )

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

                entry_ratcheted = self._ratchet_sensitivity_dark(
                    conn,
                    entry_id=entry_id,
                    affected_part_ids=affected_part_ids,
                    now_str=now_str,
                )
                self._merge_ratcheted(ratcheted, entry_ratcheted)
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

    def _mend_set_resurface(
        self,
        *,
        entry_id: str | None,
        part_id: str | None,
        allow_resurface: bool | None,
        reason: str | None,
        now_str: str,
    ) -> dict[str, Any]:
        if not isinstance(allow_resurface, bool):
            raise ValidationError(
                "allow_resurface (bool) is required for set_resurface",
                code="invalid_allow_resurface",
            )
        cleaned_entry_id = entry_id.strip() if isinstance(entry_id, str) and entry_id.strip() else None
        cleaned_part_id = part_id.strip() if isinstance(part_id, str) and part_id.strip() else None
        if cleaned_entry_id is None and cleaned_part_id is None:
            raise ValidationError(
                "set_resurface requires entry_id or part_id",
                code="missing_target",
            )

        flag_int = 1 if allow_resurface else 0

        with self.db.write_tx() as conn:
            if cleaned_part_id is not None:
                part_row = conn.execute(
                    "SELECT id, entry_id, doc_id, seg_id, deleted_at FROM parts WHERE id = ?",
                    (cleaned_part_id,),
                ).fetchone()
                if part_row is None or part_row["deleted_at"] is not None:
                    raise NotFoundError(f"Part not found: {cleaned_part_id}", code="part_not_found")
                if cleaned_entry_id is not None and part_row["entry_id"] != cleaned_entry_id:
                    raise ValidationError(
                        f"Part {cleaned_part_id} does not belong to entry {cleaned_entry_id}",
                        code="target_mismatch",
                    )
                target_entry_id = str(part_row["entry_id"])
                entry, doc = self._find_entry_with_doc(conn, target_entry_id)
                if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                    raise NotFoundError(f"Entry is in trash: {target_entry_id}", code="entry_deleted")
                if doc["doc_type"] == "boot":
                    raise PermissionDeniedError(
                        f"Cannot change allow_resurface on boot document '{doc['slug']}'; "
                        "boot documents never participate in automatic resurfacing.",
                        code="boot_resurface_not_allowed",
                    )

                conn.execute(
                    "UPDATE parts SET allow_resurface = ? WHERE id = ?",
                    (flag_int, cleaned_part_id),
                )
                updated_part_ids = [cleaned_part_id]

                # Recompute entry-level allow_resurface from active parts and sync segment if uniform.
                active_parts = conn.execute(
                    "SELECT seg_id, allow_resurface FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
                    (target_entry_id,),
                ).fetchall()
                new_entry_allow = 1 if any(int(r["allow_resurface"]) == 1 for r in active_parts) else 0

                seg_id = str(part_row["seg_id"])
                same_seg_flags = {int(r["allow_resurface"]) for r in active_parts if str(r["seg_id"]) == seg_id}
                segments = json.loads(entry["raw_segments_json"])
                if len(same_seg_flags) == 1:
                    seg_flag_bool = next(iter(same_seg_flags)) == 1
                    for seg in segments:
                        if seg.get("seg_id") == seg_id:
                            seg["allow_resurface"] = seg_flag_bool
                new_raw_json = json.dumps(segments, ensure_ascii=False)
                conn.execute(
                    """
                    UPDATE entries
                    SET allow_resurface = ?, raw_segments_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_entry_allow, new_raw_json, now_str, target_entry_id),
                )
            else:
                assert cleaned_entry_id is not None
                target_entry_id = cleaned_entry_id
                entry, doc = self._find_entry_with_doc(conn, target_entry_id)
                if entry["deleted_at"] is not None or doc["deleted_at"] is not None:
                    raise NotFoundError(f"Entry is in trash: {target_entry_id}", code="entry_deleted")
                if doc["doc_type"] == "boot":
                    raise PermissionDeniedError(
                        f"Cannot change allow_resurface on boot document '{doc['slug']}'; "
                        "boot documents never participate in automatic resurfacing.",
                        code="boot_resurface_not_allowed",
                    )

                segments = json.loads(entry["raw_segments_json"])
                for seg in segments:
                    seg["allow_resurface"] = allow_resurface
                new_raw_json = json.dumps(segments, ensure_ascii=False)
                new_entry_allow = flag_int

                conn.execute(
                    """
                    UPDATE entries
                    SET allow_resurface = ?, raw_segments_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (flag_int, new_raw_json, now_str, target_entry_id),
                )
                updated_part_ids = [
                    str(r["id"])
                    for r in conn.execute(
                        "SELECT id FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
                        (target_entry_id,),
                    ).fetchall()
                ]
                conn.execute(
                    "UPDATE parts SET allow_resurface = ? WHERE entry_id = ? AND deleted_at IS NULL",
                    (flag_int, target_entry_id),
                )

        return {
            "action": "set_resurface",
            "entry_id": target_entry_id,
            "doc_id": doc["id"],
            "part_id": cleaned_part_id,
            "allow_resurface": allow_resurface,
            "entry_allow_resurface": bool(new_entry_allow),
            "updated_part_ids": updated_part_ids,
            "updated_part_count": len(updated_part_ids),
            "reason": reason,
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
                    "SELECT id, content, cues_json, sensitivity FROM parts WHERE entry_id = ?",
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
                    "SELECT id, content, cues_json, sensitivity FROM parts WHERE doc_id = ? AND deleted_at IS NOT NULL",
                    (target_doc["id"],),
                ).fetchall()
                conn.execute(
                    "UPDATE parts SET deleted_at = NULL WHERE doc_id = ? AND deleted_at IS NOT NULL",
                    (target_doc["id"],),
                )

            # Re-insert FTS5 rows from parts.content + cues_json while reusing existing embeddings untouched!
            has_restored_light = False
            for part in restored_parts:
                if part["sensitivity"] == "light":
                    has_restored_light = True
                conn.execute("DELETE FROM parts_fts WHERE part_id = ?", (part["id"],))
                cues: list[str] = []
                if part["cues_json"]:
                    try:
                        cues = normalize_cues(json.loads(part["cues_json"]))
                    except (TypeError, ValueError):
                        cues = []
                fts_text = "\n".join([part["content"], *cues]) if cues else part["content"]
                tokens = self.tokenizer.tokenize_for_fts(fts_text)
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

        if target_doc["doc_type"] == "boot" and target_doc["fixed_sensitivity"] == "light":
            self.sync_light_boot_tokenizer()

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

    def _mend_supersede_part(
        self,
        *,
        part_id: str | None,
        conflict_id: str | None,
        superseded_by_part_id: str | None,
        reason: str | None,
        now_str: str,
    ) -> dict[str, Any]:
        cleaned_conflict_id = (
            conflict_id.strip() if isinstance(conflict_id, str) and conflict_id.strip() else None
        )
        cleaned_part_id = part_id.strip() if isinstance(part_id, str) and part_id.strip() else None
        cleaned_by_id = (
            superseded_by_part_id.strip()
            if isinstance(superseded_by_part_id, str) and superseded_by_part_id.strip()
            else None
        )
        if cleaned_conflict_id is None and cleaned_part_id is None:
            raise ValidationError(
                "part_id or conflict_id is required for supersede_part",
                code="missing_part_id",
            )

        with self.db.write_tx() as conn:
            conflict_row: sqlite3.Row | None = None
            if cleaned_conflict_id is not None:
                conflict_row = conn.execute(
                    "SELECT * FROM conflicts WHERE id = ?",
                    (cleaned_conflict_id,),
                ).fetchone()
                if conflict_row is None:
                    raise NotFoundError(
                        f"Conflict not found: {cleaned_conflict_id}",
                        code="conflict_not_found",
                    )
                target_part_id = cleaned_part_id or str(conflict_row["existing_part_id"])
                eff_superseded_by = cleaned_by_id or str(conflict_row["new_part_id"])
            else:
                assert cleaned_part_id is not None
                target_part_id = cleaned_part_id
                eff_superseded_by = cleaned_by_id

            part_row = conn.execute(
                "SELECT id, deleted_at FROM parts WHERE id = ?",
                (target_part_id,),
            ).fetchone()
            if part_row is None or part_row["deleted_at"] is not None:
                raise NotFoundError(f"Part not found: {target_part_id}", code="part_not_found")

            if eff_superseded_by is not None:
                if eff_superseded_by == target_part_id:
                    raise ValidationError(
                        "superseded_by_part_id cannot equal part_id",
                        code="invalid_superseded_by_part_id",
                    )
                by_row = conn.execute(
                    "SELECT id, deleted_at FROM parts WHERE id = ?",
                    (eff_superseded_by,),
                ).fetchone()
                if by_row is None or by_row["deleted_at"] is not None:
                    raise NotFoundError(
                        f"Superseding part not found: {eff_superseded_by}",
                        code="part_not_found",
                    )

            conn.execute(
                """
                UPDATE parts
                SET superseded_at = ?,
                    superseded_by_part_id = ?,
                    supersede_reason = ?
                WHERE id = ?
                """,
                (now_str, eff_superseded_by, reason, target_part_id),
            )

            resolved_conflict_ids: list[str] = []
            if conflict_row is not None:
                conn.execute(
                    "UPDATE conflicts SET status = 'superseded' WHERE id = ?",
                    (conflict_row["id"],),
                )
                resolved_conflict_ids.append(str(conflict_row["id"]))

            if eff_superseded_by is not None:
                matching = conn.execute(
                    """
                    SELECT id FROM conflicts
                    WHERE status = 'pending'
                      AND existing_part_id = ?
                      AND new_part_id = ?
                    """,
                    (target_part_id, eff_superseded_by),
                ).fetchall()
            else:
                matching = conn.execute(
                    """
                    SELECT id FROM conflicts
                    WHERE status = 'pending'
                      AND existing_part_id = ?
                    """,
                    (target_part_id,),
                ).fetchall()

            for crow in matching:
                cid = str(crow["id"])
                conn.execute("UPDATE conflicts SET status = 'superseded' WHERE id = ?", (cid,))
                if cid not in resolved_conflict_ids:
                    resolved_conflict_ids.append(cid)

        return {
            "action": "supersede_part",
            "part_id": target_part_id,
            "superseded_at": now_str,
            "superseded_by_part_id": eff_superseded_by,
            "reason": reason,
            "resolved_conflict_ids": resolved_conflict_ids,
        }

    def _mend_dismiss_conflict(
        self,
        *,
        conflict_id: str | None,
        reason: str | None,
    ) -> dict[str, Any]:
        if not isinstance(conflict_id, str) or not conflict_id.strip():
            raise ValidationError(
                "conflict_id is required for dismiss_conflict",
                code="missing_conflict_id",
            )
        cleaned_id = conflict_id.strip()

        with self.db.write_tx() as conn:
            row = conn.execute("SELECT * FROM conflicts WHERE id = ?", (cleaned_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Conflict not found: {cleaned_id}", code="conflict_not_found")
            if row["status"] != "pending":
                raise ConflictError(
                    f"Conflict {cleaned_id} is already resolved (status={row['status']!r}).",
                    code="conflict_already_resolved",
                    details={"conflict_id": cleaned_id, "status": row["status"]},
                )
            conn.execute("UPDATE conflicts SET status = 'dismissed' WHERE id = ?", (cleaned_id,))

        return {
            "action": "dismiss_conflict",
            "conflict_id": cleaned_id,
            "status": "dismissed",
            "reason": reason,
        }

    def list_conflicts(
        self,
        *,
        include_dark: bool = False,
        status: str | None = "pending",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List detected conflicts with strict light/dark isolation."""
        if status is not None and status not in _VALID_CONFLICT_STATUSES:
            raise ValidationError(
                f"Invalid conflict status {status!r}; expected one of {sorted(_VALID_CONFLICT_STATUSES)}",
                code="invalid_conflict_status",
            )
        self._validate_pagination(limit, offset)

        clauses = [
            "p1.deleted_at IS NULL",
            "e1.deleted_at IS NULL",
            "d1.deleted_at IS NULL",
            "p2.deleted_at IS NULL",
            "e2.deleted_at IS NULL",
            "d2.deleted_at IS NULL",
        ]
        params: list[Any] = []
        if status is not None:
            clauses.append("c.status = ?")
            params.append(status)
        if not include_dark:
            clauses.extend(
                [
                    "c.sensitivity = 'light'",
                    "p1.sensitivity = 'light'",
                    "p2.sensitivity = 'light'",
                    "(d1.fixed_sensitivity IS NULL OR d1.fixed_sensitivity = 'light')",
                    "(d2.fixed_sensitivity IS NULL OR d2.fixed_sensitivity = 'light')",
                ]
            )
        where_sql = " AND ".join(clauses)

        with self.db.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.id,
                    c.new_part_id,
                    c.existing_part_id,
                    c.evidence,
                    c.sensitivity,
                    c.status,
                    c.created_at,
                    p1.content AS new_content,
                    p1.entry_id AS new_entry_id,
                    e1.occurred_start AS new_occurred_start,
                    d1.slug AS new_doc_slug,
                    p2.content AS existing_content,
                    p2.entry_id AS existing_entry_id,
                    e2.occurred_start AS existing_occurred_start,
                    d2.slug AS existing_doc_slug
                FROM conflicts c
                JOIN parts p1 ON p1.id = c.new_part_id
                JOIN entries e1 ON e1.id = p1.entry_id
                JOIN documents d1 ON d1.id = p1.doc_id
                JOIN parts p2 ON p2.id = c.existing_part_id
                JOIN entries e2 ON e2.id = p2.entry_id
                JOIN documents d2 ON d2.id = p2.doc_id
                WHERE {where_sql}
                ORDER BY c.created_at DESC, c.id ASC
                """,
                params,
            ).fetchall()

        all_items = [self._serialize_conflict(r) for r in rows]
        paged = all_items[offset : offset + limit]
        return {
            "conflicts": paged,
            "total": len(all_items),
            "limit": limit,
            "offset": offset,
        }

    @staticmethod
    def _serialize_conflict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "new_part_id": row["new_part_id"],
            "existing_part_id": row["existing_part_id"],
            "new_entry_id": row["new_entry_id"],
            "existing_entry_id": row["existing_entry_id"],
            "new_doc_slug": row["new_doc_slug"],
            "existing_doc_slug": row["existing_doc_slug"],
            "new_snippet": _compact_snippet(row["new_content"], 120),
            "existing_snippet": _compact_snippet(row["existing_content"], 120),
            "new_occurred_start": row["new_occurred_start"],
            "existing_occurred_start": row["existing_occurred_start"],
            "evidence": row["evidence"],
            "sensitivity": row["sensitivity"],
            "status": row["status"],
            "created_at": row["created_at"],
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
        category: str | None = None,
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
        normalized_category = self._normalize_category(category)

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
                    category=normalized_category,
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
        if not include_dark and doc["fixed_sensitivity"] == "dark":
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
        category: str | None,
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
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if not include_deleted:
            clauses.append("deleted_at IS NULL")
        if not include_archived:
            clauses.append("(doc_type != 'topic' OR status = 'active')")
        if not include_dark:
            clauses.append("(fixed_sensitivity IS NULL OR fixed_sensitivity = 'light')")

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
        if not include_dark and doc["fixed_sensitivity"] == "dark":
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
            # Strict zero leakage: never reveal dark entries, dark boot/topic docs, or their derivation errors in light mode.
            clauses.append("e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')")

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
                else "AND e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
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
            conn.execute(f"DELETE FROM part_cue_embeddings WHERE part_id IN ({placeholders})", part_ids)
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
        conn.execute("UPDATE bookmark_logs SET source_entry_id = NULL WHERE source_entry_id = ?", (entry_id,))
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

    # ------------------------------------------------------------------
    # Backup Monitor Metadata (system_meta['last_backup_at'])
    # ------------------------------------------------------------------

    def record_backup_success(
        self,
        *,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Record a successful backup timestamp in system_meta['last_backup_at']."""
        _, now_str = self._resolve_now(now)
        with self.db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO system_meta (key, value, updated_at)
                VALUES ('last_backup_at', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value      = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (now_str, now_str),
            )
        return {
            "last_backup_at": now_str,
            "updated_at": now_str,
        }

    def get_backup_status(
        self,
        *,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect system_meta['last_backup_at'] and emit 48h overdue warning when monitoring is enabled."""
        now_dt, _ = self._resolve_now(now)
        enabled = bool(self.config.backup_monitor_enabled)
        alert_hours = int(self.config.backup_alert_hours)

        with self.db.read_conn() as conn:
            row = conn.execute(
                "SELECT value, updated_at FROM system_meta WHERE key = 'last_backup_at'"
            ).fetchone()

        if row is not None and row["value"]:
            last_backup_at = str(row["value"])
            last_dt = parse_iso(last_backup_at, default_tz=self.config.user_tz)
            hours_since = max(0.0, (now_dt - last_dt).total_seconds() / 3600.0)
            days_since = int(hours_since // 24)
            overdue = enabled and (hours_since > alert_hours)
            alert_days = max(1, days_since) if overdue else None
        else:
            last_backup_at = None
            hours_since = None
            days_since = None
            overdue = enabled
            alert_days = max(1, math.ceil(alert_hours / 24)) if overdue else None

        warning = f"⚠ 已连续 {alert_days} 天未成功备份，请检查" if overdue else None
        return {
            "enabled": enabled,
            "alert_hours": alert_hours,
            "last_backup_at": last_backup_at,
            "hours_since_backup": round(hours_since, 2) if hours_since is not None else None,
            "days_since_backup": days_since,
            "overdue": overdue,
            "warning": warning,
        }

    # ------------------------------------------------------------------
    # Recall Observability Logs (v1.1 recall_logs)
    # ------------------------------------------------------------------

    def record_recall_log(
        self,
        *,
        mode: str,
        query_preview: str,
        effective_query: str | None = None,
        candidate_count: int = 0,
        gate_used: bool = False,
        gate_status: str = "skipped",
        pref_hits_count: int = 0,
        selected_part_ids: list[str] | None = None,
        zero_reason: str | None = None,
        latency_ms: int = 0,
        now: str | datetime | None = None,
    ) -> int:
        """Persist a lightweight observability row in `recall_logs` (including 0-recall calls)."""
        eff_mode = "dark" if mode == "dark" else "light"
        _, now_str = self._resolve_now(now)
        cleaned_preview = _compact_snippet(query_preview, 120) if query_preview else ""
        cleaned_eff = _compact_snippet(effective_query, 200) if effective_query else None
        selected = [str(pid) for pid in (selected_part_ids or []) if str(pid).strip()]
        selected_json = json.dumps(selected, ensure_ascii=False)
        with self.db.write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO recall_logs (
                    mode, query_preview, effective_query, candidate_count,
                    gate_used, gate_status, pref_hits_count, selected_count,
                    selected_part_ids_json, zero_reason, latency_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eff_mode,
                    cleaned_preview,
                    cleaned_eff,
                    max(0, int(candidate_count)),
                    1 if gate_used else 0,
                    str(gate_status or "skipped"),
                    max(0, int(pref_hits_count)),
                    len(selected),
                    selected_json,
                    zero_reason,
                    max(0, int(latency_ms)),
                    now_str,
                ),
            )
            return int(cur.lastrowid or 0)

    def list_recall_logs(
        self,
        *,
        include_dark: bool = False,
        mode: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List recent `/recall-hook` observability logs with strict light/dark isolation."""
        self._validate_pagination(limit, offset)
        if mode is not None and mode not in _VALID_SENSITIVITIES:
            raise ValidationError(
                f"Invalid recall_logs mode {mode!r}; expected 'light' or 'dark'",
                code="invalid_mode",
            )
        if not include_dark and mode == "dark":
            return {"logs": [], "total": 0, "limit": limit, "offset": offset}

        clauses = ["1 = 1"]
        params: list[Any] = []
        if not include_dark:
            clauses.append("mode = 'light'")
        elif mode is not None:
            clauses.append("mode = ?")
            params.append(mode)

        where_sql = " AND ".join(clauses)
        with self.db.read_conn() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM recall_logs WHERE {where_sql}",
                    params,
                ).fetchone()["cnt"]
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

        logs: list[dict[str, Any]] = []
        for r in rows:
            try:
                part_ids = json.loads(r["selected_part_ids_json"]) if r["selected_part_ids_json"] else []
                if not isinstance(part_ids, list):
                    part_ids = []
            except (TypeError, ValueError):
                part_ids = []
            logs.append(
                {
                    "id": int(r["id"]),
                    "mode": r["mode"],
                    "query_preview": r["query_preview"],
                    "effective_query": r["effective_query"],
                    "candidate_count": int(r["candidate_count"]),
                    "gate_used": bool(r["gate_used"]),
                    "gate_status": r["gate_status"],
                    "pref_hits_count": int(r["pref_hits_count"]),
                    "selected_count": int(r["selected_count"]),
                    "selected_part_ids": part_ids,
                    "zero_reason": r["zero_reason"],
                    "latency_ms": int(r["latency_ms"]),
                    "created_at": r["created_at"],
                }
            )
        return {
            "logs": logs,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def purge_old_recall_logs(
        self,
        *,
        retention_days: int = 30,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Rolling cleanup for `recall_logs` older than `retention_days` (default 30d)."""
        if not _is_strict_int(retention_days) or retention_days < 1:
            raise ValidationError("retention_days must be an integer >= 1", code="invalid_retention_days")
        now_dt, _ = self._resolve_now(now)
        cutoff_dt = now_dt - timedelta(days=retention_days)
        to_delete: list[int] = []
        with self.db.write_tx() as conn:
            rows = conn.execute("SELECT id, created_at FROM recall_logs").fetchall()
            for row in rows:
                try:
                    row_dt = parse_iso(row["created_at"], default_tz=self.config.user_tz)
                except (TypeError, ValueError):
                    continue
                if row_dt < cutoff_dt:
                    to_delete.append(int(row["id"]))
            if to_delete:
                placeholders = ",".join("?" for _ in to_delete)
                conn.execute(f"DELETE FROM recall_logs WHERE id IN ({placeholders})", to_delete)
        return {
            "purged_count": len(to_delete),
            "retention_days": retention_days,
            "cutoff": cutoff_dt.isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------------
    # Public Tool D: recall (Chinese hybrid BM25 + LIKE + Vector RRF)
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str | None = None,
        *,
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
        flashback_seed: int | None = None,
        exclude_recent_days: int = 7,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Hybrid/exact/flashback retrieval over Rosemary parts with strict light/dark & model isolation."""
        active_embed_model = (
            self.embed_provider.model_name.strip()
            if (
                self.embed_provider is not None
                and isinstance(getattr(self.embed_provider, "model_name", None), str)
                and self.embed_provider.model_name.strip()
            )
            else None
        )
        floor_res = self.config.resolve_vector_similarity_floor(
            model_name=active_embed_model,
            explicit_override=min_vector_similarity,
        )
        return recall_parts(
            self.db,
            self.tokenizer,
            query=query,
            mode=mode,
            include_dark=include_dark,
            scope=scope,
            date_from=date_from,
            date_to=date_to,
            include_superseded=include_superseded,
            include_archived=include_archived,
            only_key=only_key,
            only_resurfaceable=only_resurfaceable,
            context_window=context_window,
            limit=limit,
            exclude_doc_types=exclude_doc_types,
            exclude_entry_ids=exclude_entry_ids,
            min_score=min_score,
            min_vector_similarity=floor_res.threshold,
            vector_calibrated=floor_res.calibrated,
            embed_provider=self.embed_provider,
            flashback_seed=flashback_seed,
            exclude_recent_days=exclude_recent_days,
            now=now,
            user_tz=self.config.user_tz,
            day_cutoff=self.config.day_cutoff,
        )

    # ------------------------------------------------------------------
    # Public Tool E: wake (Prompt-Cache static-to-dynamic view)
    # ------------------------------------------------------------------

    def wake(
        self,
        *,
        mode: str = "day",
        profile: str | None = None,
        channel: str | None = None,
        token_budget: int | None = None,
        now: str | datetime | None = None,
        lazy_seal: bool = False,
        flashback_seed: int | None = None,
    ) -> dict[str, Any]:
        """Build the read-only wake view with strict light/dark isolation & Prompt Cache layout."""
        if mode not in _VALID_WAKE_MODES:
            raise ValidationError(
                f"Invalid wake mode {mode!r}; expected one of {sorted(_VALID_WAKE_MODES)}",
                code="invalid_wake_mode",
            )
        if token_budget is not None and (not _is_strict_int(token_budget) or token_budget < 1):
            raise ValidationError("token_budget must be a positive integer", code="invalid_token_budget")

        now_dt, now_str = self._resolve_now(now)
        today_str = compute_diary_date(now_str, self.config.user_tz, self.config.day_cutoff)
        today_date = date.fromisoformat(today_str)
        include_dark = mode == "night"
        track = "full" if include_dark else "light"
        effective_profile = profile.strip() if isinstance(profile, str) and profile.strip() else mode
        effective_channel = (
            channel.strip().lower()
            if isinstance(channel, str) and channel.strip()
            else ("code" if mode == "code" else "talk")
        )

        windows = compute_wake_windows(today_date) if mode != "code" else None

        # Lazy-seal overdue past days/weeks when a summary llm_provider is attached; fail gracefully if offline.
        if mode != "code" and lazy_seal and self.summary_llm_provider is not None:
            try:
                seal_overdue_summaries(
                    self.db,
                    config=self.config,
                    llm_provider=self.summary_llm_provider,
                    now=now_str,
                    tracks=(track,),
                    include_dirty=True,
                )
            except Exception:
                # Offline/failing summarizer must never break wake or leak stale text.
                pass

        with self.db.read_conn() as conn:
            boot_docs = self._wake_load_boot_docs(
                conn,
                profile=effective_profile,
                include_dark=include_dark,
            )

            topics: list[dict[str, Any]] = []
            dark_topics: list[dict[str, Any]] = []
            week_summaries: list[dict[str, Any]] = []
            coarse_day_summaries: list[dict[str, Any]] = []
            fine_day_summaries: list[dict[str, Any]] = []
            today_draft: dict[str, Any] | None = None
            fallback_snippets: list[dict[str, Any]] = []

            if mode == "code":
                topics = self._wake_load_active_light_code_topics(conn)
            else:
                assert windows is not None
                if mode == "night":
                    dark_topics = self._wake_load_active_dark_topics(conn)
                    topics = list(dark_topics)
                week_summaries = self._wake_load_week_summaries(conn, windows=windows, track=track)
                coarse_day_summaries, coarse_dirty_days = self._wake_load_day_summaries(
                    conn,
                    days=windows.coarse_days,
                    track=track,
                    granularity_kind="coarse",
                )
                fine_day_summaries, fine_dirty_days = self._wake_load_day_summaries(
                    conn,
                    days=windows.fine_days,
                    track=track,
                    granularity_kind="fine",
                )
                today_draft, today_fallbacks = self._wake_load_today_state(
                    conn,
                    today_str=today_str,
                    track=track,
                    include_dark=include_dark,
                )
                fallback_snippets.extend(
                    self._wake_load_dirty_day_fallbacks(
                        conn,
                        days=[*coarse_dirty_days, *fine_dirty_days],
                        include_dark=include_dark,
                    )
                )
                fallback_snippets.extend(today_fallbacks)

            bookmarks = self._wake_load_bookmarks(
                conn,
                mode=mode,
                include_dark=include_dark,
                today_date=today_date,
                now_dt=now_dt,
            )
            reminders = (
                []
                if mode == "code"
                else self._wake_load_due_reminders(
                    conn,
                    include_dark=include_dark,
                    now_dt=now_dt,
                )
            )
            postcards = self._wake_load_postcards(
                conn,
                channel=effective_channel,
                include_dark=include_dark,
            )
            derivation_failed_count = self._wake_count_derivation_failures(
                conn,
                include_dark=include_dark,
            )
            conflict_count = self._wake_count_pending_conflicts(
                conn,
                include_dark=include_dark,
            )
            pending_conflicts = self._wake_load_pending_conflicts(
                conn,
                include_dark=include_dark,
                limit=5,
            )

        flashback: dict[str, Any] | None = None
        if mode in ("day", "night") and self.config.wake_flashback_probability > 0.0:
            rng = random.Random(flashback_seed) if flashback_seed is not None else random.Random()
            if rng.random() < self.config.wake_flashback_probability:
                fb_res = recall_parts(
                    self.db,
                    self.tokenizer,
                    mode="flashback",
                    include_dark=include_dark,
                    limit=1,
                    context_window=0,
                    flashback_seed=flashback_seed,
                    now=now_str,
                    user_tz=self.config.user_tz,
                    day_cutoff=self.config.day_cutoff,
                )
                if fb_res["results"]:
                    flashback = fb_res["results"][0]

        trash_info = self.get_trash_summary(include_dark=include_dark, now=now_str)
        backup_info = self.get_backup_status(now=now_str)

        alert_messages: list[str] = []
        if derivation_failed_count > 0:
            alert_messages.append(f"派生失败 {derivation_failed_count} 条，请使用 leaf(derivation_status) 检查")
        if conflict_count > 0:
            alert_messages.append(f"待处理冲突 {conflict_count} 条")
        if trash_info["notice"]:
            alert_messages.append(trash_info["notice"])
        if backup_info["warning"]:
            alert_messages.append(backup_info["warning"])

        active_weeks = list(week_summaries)
        active_coarse = list(coarse_day_summaries)
        active_postcards = list(postcards)
        truncated: list[str] = []

        def _render() -> tuple[str, str, str]:
            static_text = self._render_wake_static(
                mode=mode,
                boot_docs=boot_docs,
                topics=topics,
                dark_topics=dark_topics,
                week_summaries=active_weeks,
                coarse_day_summaries=active_coarse,
                fine_day_summaries=fine_day_summaries,
            )
            dynamic_text = self._render_wake_dynamic(
                mode=mode,
                today_draft=today_draft,
                fallback_snippets=fallback_snippets,
                bookmarks=bookmarks,
                reminders=reminders,
                postcards=active_postcards,
                pending_conflicts=pending_conflicts,
                flashback=flashback,
                alert_messages=alert_messages,
                current_time=now_str,
                truncated=truncated,
            )
            return static_text, dynamic_text, f"{static_text}\n---动态区---\n{dynamic_text}"

        static_text, dynamic_text, rendered_text = _render()

        if token_budget is not None and _estimate_tokens(rendered_text) > token_budget:
            # Strict deterministic DESIGN.md pruning order:
            # oldest week -> next oldest week -> ... -> oldest coarse day -> ... -> older postcards
            pruning_queue: deque[tuple[str, str]] = deque()
            for item in active_weeks:
                pruning_queue.append(("week", item["prune_id"]))
            for item in active_coarse:
                pruning_queue.append(("coarse", item["prune_id"]))
            for item in active_postcards:
                pruning_queue.append(("postcard", item["prune_id"]))

            while _estimate_tokens(rendered_text) > token_budget and pruning_queue:
                kind, prune_id = pruning_queue.popleft()
                if kind == "week":
                    active_weeks = [w for w in active_weeks if w["prune_id"] != prune_id]
                elif kind == "coarse":
                    active_coarse = [c for c in active_coarse if c["prune_id"] != prune_id]
                elif kind == "postcard":
                    active_postcards = [p for p in active_postcards if p["prune_id"] != prune_id]
                truncated.append(prune_id)
                static_text, dynamic_text, rendered_text = _render()

        # Prompt-Cache-friendly key ordering: static/rendered text MUST precede dynamic timestamps.
        return {
            "mode": mode,
            "profile": effective_profile,
            "channel": effective_channel,
            "static_text": static_text,
            "rendered_text": rendered_text,
            "dynamic_text": dynamic_text,
            "truncated": truncated,
            "estimated_tokens": _estimate_tokens(rendered_text),
            "token_budget": token_budget,
            "current_business_date": today_str,
            "current_time": now_str,
            "windows": (
                None
                if windows is None
                else {
                    "today": windows.today.isoformat(),
                    "w_cut": windows.w_cut.isoformat(),
                    "fine_days": [d.isoformat() for d in windows.fine_days],
                    "coarse_days": [d.isoformat() for d in windows.coarse_days],
                    "weeks": [
                        {
                            "week_key": w.week_key,
                            "start_date": w.start_date.isoformat(),
                            "end_date": w.end_date.isoformat(),
                        }
                        for w in windows.weeks
                    ],
                }
            ),
            "boot_docs": boot_docs,
            "topics": topics,
            "dark_topics": dark_topics,
            "week_summaries": active_weeks,
            "coarse_day_summaries": active_coarse,
            "fine_day_summaries": fine_day_summaries,
            "today_draft": today_draft,
            "fallback_snippets": fallback_snippets,
            "bookmarks": bookmarks,
            "reminders": reminders,
            "postcards": active_postcards,
            "pending_conflicts": pending_conflicts,
            "flashback": flashback,
            "alerts": {
                "derivation_failed_count": derivation_failed_count,
                "conflict_count": conflict_count,
                "trash": trash_info,
                "backup": backup_info,
                "messages": alert_messages,
            },
        }

    # ------------------------------------------------------------------
    # Wake internal loaders & renderers
    # ------------------------------------------------------------------

    @staticmethod
    def _wake_load_boot_docs(
        conn: sqlite3.Connection,
        *,
        profile: str,
        include_dark: bool,
    ) -> list[dict[str, Any]]:
        sens_clause = "" if include_dark else "AND fixed_sensitivity = 'light'"
        docs = conn.execute(
            f"""
            SELECT *
            FROM documents
            WHERE doc_type = 'boot'
              AND deleted_at IS NULL
              {sens_clause}
            ORDER BY slug ASC
            """
        ).fetchall()

        loaded: list[dict[str, Any]] = []
        for doc in docs:
            try:
                profiles = json.loads(doc["boot_profiles_json"]) if doc["boot_profiles_json"] else []
            except json.JSONDecodeError:
                profiles = []
            if profile not in profiles:
                continue

            entry_rows = conn.execute(
                """
                SELECT id, version, raw_segments_json
                FROM entries
                WHERE doc_id = ? AND deleted_at IS NULL
                ORDER BY seq ASC
                """,
                (doc["id"],),
            ).fetchall()

            parts_text: list[str] = []
            for erow in entry_rows:
                segs = json.loads(erow["raw_segments_json"])
                for seg in segs:
                    if include_dark or seg.get("sensitivity") == "light":
                        content = str(seg.get("content", "")).strip()
                        if content:
                            parts_text.append(content)

            loaded.append(
                {
                    "id": doc["id"],
                    "slug": doc["slug"],
                    "title": doc["title"],
                    "fixed_sensitivity": doc["fixed_sensitivity"],
                    "content": "\n".join(parts_text),
                }
            )
        return loaded

    @staticmethod
    def _wake_load_active_light_code_topics(conn: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT id, slug, title, summary_hint, category, fixed_sensitivity, updated_at
            FROM documents
            WHERE doc_type = 'topic'
              AND status = 'active'
              AND (fixed_sensitivity IS NULL OR fixed_sensitivity = 'light')
              AND COALESCE(category, 'code') = 'code'
              AND deleted_at IS NULL
            ORDER BY updated_at DESC, slug ASC
            """
        ).fetchall()

        topics: list[dict[str, Any]] = []
        for doc in rows:
            entry_rows = conn.execute(
                "SELECT raw_segments_json FROM entries WHERE doc_id = ? AND deleted_at IS NULL",
                (doc["id"],),
            ).fetchall()
            if entry_rows:
                has_light = any(
                    any(seg.get("sensitivity") == "light" for seg in json.loads(erow["raw_segments_json"]))
                    for erow in entry_rows
                )
                if not has_light:
                    continue
            topics.append(
                {
                    "id": doc["id"],
                    "slug": doc["slug"],
                    "title": doc["title"],
                    "category": doc["category"] or "code",
                    "fixed_sensitivity": doc["fixed_sensitivity"] or "light",
                    "summary_hint": doc["summary_hint"] or "",
                }
            )
        return topics

    @staticmethod
    def _wake_load_active_dark_topics(conn: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT id, slug, title, summary_hint, category, fixed_sensitivity, updated_at
            FROM documents
            WHERE doc_type = 'topic'
              AND status = 'active'
              AND fixed_sensitivity = 'dark'
              AND deleted_at IS NULL
            ORDER BY updated_at DESC, slug ASC
            """
        ).fetchall()
        return [
            {
                "id": doc["id"],
                "slug": doc["slug"],
                "title": doc["title"],
                "category": doc["category"] or "code",
                "fixed_sensitivity": "dark",
                "summary_hint": doc["summary_hint"] or "",
            }
            for doc in rows
        ]

    @staticmethod
    def _wake_load_week_summaries(
        conn: sqlite3.Connection,
        *,
        windows: Any,
        track: str,
    ) -> list[dict[str, Any]]:
        week_keys = [w.week_key for w in windows.weeks]
        placeholders = ",".join("?" for _ in week_keys)
        rows = conn.execute(
            f"""
            SELECT period_key, coarse_text, key_points_json, entry_count, status
            FROM summaries
            WHERE granularity = 'week'
              AND track = ?
              AND status = 'sealed'
              AND period_key IN ({placeholders})
            """,
            [track, *week_keys],
        ).fetchall()
        by_key = {r["period_key"]: r for r in rows}

        items: list[dict[str, Any]] = []
        for w in windows.weeks:
            row = by_key.get(w.week_key)
            if row is None or int(row["entry_count"]) <= 0:
                continue
            coarse = (row["coarse_text"] or "").strip()
            kps = json.loads(row["key_points_json"]) if row["key_points_json"] else []
            if not coarse and not kps:
                continue
            items.append(
                {
                    "prune_id": f"summary:week:{w.week_key}",
                    "week_key": w.week_key,
                    "start_date": w.start_date.isoformat(),
                    "end_date": w.end_date.isoformat(),
                    "date_range_display": f"{format_absolute_date(w.start_date)} ~ {format_absolute_date(w.end_date)}",
                    "coarse_text": coarse,
                    "key_points": kps,
                    "entry_count": int(row["entry_count"]),
                }
            )
        return items

    @staticmethod
    def _wake_load_day_summaries(
        conn: sqlite3.Connection,
        *,
        days: tuple[date, ...],
        track: str,
        granularity_kind: str,
    ) -> tuple[list[dict[str, Any]], list[date]]:
        day_keys = [d.isoformat() for d in days]
        placeholders = ",".join("?" for _ in day_keys)
        rows = conn.execute(
            f"""
            SELECT period_key, fine_text, coarse_text, key_points_json, entry_count, status
            FROM summaries
            WHERE granularity = 'day'
              AND track = ?
              AND period_key IN ({placeholders})
            """,
            [track, *day_keys],
        ).fetchall()
        by_key = {r["period_key"]: r for r in rows}

        sealed_items: list[dict[str, Any]] = []
        unsealed_days: list[date] = []

        for d in days:
            d_str = d.isoformat()
            row = by_key.get(d_str)
            if row is None:
                unsealed_days.append(d)
                continue
            if row["status"] != "sealed":
                # Never return stale dirty/failed/draft text in static section!
                unsealed_days.append(d)
                continue
            if int(row["entry_count"]) <= 0:
                # Zero-trace sealed day: omit completely (no date stamp!).
                continue
            fine = (row["fine_text"] or "").strip()
            coarse = (row["coarse_text"] or "").strip()
            kps = json.loads(row["key_points_json"]) if row["key_points_json"] else []
            primary_text = fine if granularity_kind == "fine" else coarse
            if not primary_text and not kps:
                continue
            sealed_items.append(
                {
                    "prune_id": f"summary:day_{granularity_kind}:{d_str}",
                    "date": d_str,
                    "date_display": format_absolute_date(d),
                    "fine_text": fine,
                    "coarse_text": coarse,
                    "text": primary_text or coarse or fine,
                    "key_points": kps,
                    "entry_count": int(row["entry_count"]),
                }
            )
        return sealed_items, unsealed_days

    @staticmethod
    def _wake_load_today_state(
        conn: sqlite3.Connection,
        *,
        today_str: str,
        track: str,
        include_dark: bool,
        max_fallbacks: int = _WAKE_TODAY_FALLBACK_LIMIT,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        sens_clause = "" if include_dark else "AND p.sensitivity = 'light'"
        visible_parts = conn.execute(
            f"""
            SELECT p.id AS part_id, p.entry_id, p.content, p.sensitivity,
                   e.derivation_status, e.occurred_start, e.recorded_tz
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
            (today_str,),
        ).fetchall()

        if not visible_parts:
            return None, []

        draft_row = conn.execute(
            """
            SELECT fine_text, coarse_text, key_points_json, status, entry_count
            FROM summaries
            WHERE granularity = 'day' AND period_key = ? AND track = ?
            """,
            (today_str, track),
        ).fetchone()

        today_draft: dict[str, Any] | None = None
        if (
            draft_row is not None
            and draft_row["status"] in ("draft", "sealed")
            and int(draft_row["entry_count"]) > 0
            and (draft_row["fine_text"] or draft_row["coarse_text"])
        ):
            today_draft = {
                "date": today_str,
                "date_display": format_absolute_date(today_str),
                "fine_text": (draft_row["fine_text"] or "").strip(),
                "coarse_text": (draft_row["coarse_text"] or "").strip(),
                "key_points": json.loads(draft_row["key_points_json"]) if draft_row["key_points_json"] else [],
                "status": draft_row["status"],
            }

        fallbacks: list[dict[str, Any]] = []
        for p in visible_parts:
            if today_draft is None or p["derivation_status"] != "ready":
                fallbacks.append(
                    {
                        "date": today_str,
                        "date_display": format_absolute_date(today_str),
                        "part_id": p["part_id"],
                        "entry_id": p["entry_id"],
                        "occurred_display": f"{p['occurred_start']} ({p['recorded_tz']})",
                        "snippet": _compact_snippet(p["content"]),
                        "reason": "today_fallback" if today_draft is None else "underived_today",
                    }
                )
        if max_fallbacks > 0 and len(fallbacks) > max_fallbacks:
            fallbacks = fallbacks[-max_fallbacks:]
        return today_draft, fallbacks

    @staticmethod
    def _wake_load_dirty_day_fallbacks(
        conn: sqlite3.Connection,
        *,
        days: list[date],
        include_dark: bool,
    ) -> list[dict[str, Any]]:
        if not days:
            return []
        sens_clause = "" if include_dark else "AND p.sensitivity = 'light'"
        snippets: list[dict[str, Any]] = []
        for d in sorted(set(days)):
            d_str = d.isoformat()
            rows = conn.execute(
                f"""
                SELECT p.id AS part_id, p.entry_id, p.content, e.occurred_start, e.recorded_tz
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
                LIMIT 5
                """,
                (d_str,),
            ).fetchall()
            for r in rows:
                snippets.append(
                    {
                        "date": d_str,
                        "date_display": format_absolute_date(d),
                        "part_id": r["part_id"],
                        "entry_id": r["entry_id"],
                        "occurred_display": f"{r['occurred_start']} ({r['recorded_tz']})",
                        "snippet": _compact_snippet(r["content"]),
                        "reason": "summary_pending_fallback",
                    }
                )
        return snippets

    def _wake_load_bookmarks(
        self,
        conn: sqlite3.Connection,
        *,
        mode: str,
        include_dark: bool,
        today_date: date,
        now_dt: datetime,
    ) -> list[dict[str, Any]]:
        sens_clause = "" if include_dark else "AND sensitivity = 'light'"
        scopes = ("global", "code") if mode == "code" else ("global", "talk")
        placeholders = ",".join("?" for _ in scopes)
        rows = conn.execute(
            f"""
            SELECT *
            FROM bookmarks
            WHERE closed_at IS NULL
              AND scope IN ({placeholders})
              {sens_clause}
            ORDER BY updated_at DESC, id ASC
            """,
            scopes,
        ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            logs = self._load_bookmark_logs(conn, bookmark_id=r["id"], include_dark=include_dark)
            item = self._serialize_bookmark(r, logs=logs, today_date=today_date, now_dt=now_dt)
            if item["is_expired"]:
                continue
            items.append(item)
        return items

    def _wake_load_due_reminders(
        self,
        conn: sqlite3.Connection,
        *,
        include_dark: bool,
        now_dt: datetime,
    ) -> list[dict[str, Any]]:
        sens_clause = "" if include_dark else "AND sensitivity = 'light'"
        rows = conn.execute(
            f"""
            SELECT *
            FROM reminders
            WHERE deleted_at IS NULL
              AND completed_at IS NULL
              {sens_clause}
            ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC, due_at ASC, id ASC
            """
        ).fetchall()

        due_items: list[dict[str, Any]] = []
        for r in rows:
            item = self._serialize_reminder(r, now_dt=now_dt)
            if not item["is_due"]:
                continue
            due_items.append(item)
        return due_items

    @staticmethod
    def _wake_load_postcards(
        conn: sqlite3.Connection,
        *,
        channel: str,
        include_dark: bool,
    ) -> list[dict[str, Any]]:
        sens_clause = "" if include_dark else "AND sensitivity = 'light'"
        rows = conn.execute(
            f"""
            SELECT id, channel, content, sensitivity, created_at
            FROM postcards
            WHERE archived_at IS NULL
              AND channel = ?
              {sens_clause}
            ORDER BY created_at ASC, id ASC
            """,
            (channel,),
        ).fetchall()

        return [
            {
                "prune_id": f"postcard:{r['id']}",
                "id": r["id"],
                "channel": r["channel"],
                "content": r["content"],
                "sensitivity": r["sensitivity"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    @staticmethod
    def _wake_count_derivation_failures(
        conn: sqlite3.Connection,
        *,
        include_dark: bool,
    ) -> int:
        dark_clause = (
            ""
            if include_dark
            else "AND e.has_dark = 0 AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')"
        )
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS cnt
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.derivation_status = 'failed'
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              {dark_clause}
            """
        ).fetchone()
        return int(row["cnt"])

    @staticmethod
    def _wake_count_pending_conflicts(
        conn: sqlite3.Connection,
        *,
        include_dark: bool,
    ) -> int:
        if include_dark:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM conflicts c
                JOIN parts p1 ON p1.id = c.new_part_id
                JOIN entries e1 ON e1.id = p1.entry_id
                JOIN documents d1 ON d1.id = p1.doc_id
                JOIN parts p2 ON p2.id = c.existing_part_id
                JOIN entries e2 ON e2.id = p2.entry_id
                JOIN documents d2 ON d2.id = p2.doc_id
                WHERE c.status = 'pending'
                  AND p1.deleted_at IS NULL AND e1.deleted_at IS NULL AND d1.deleted_at IS NULL
                  AND p2.deleted_at IS NULL AND e2.deleted_at IS NULL AND d2.deleted_at IS NULL
                """
            ).fetchone()
            return int(row["cnt"])
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM conflicts c
            JOIN parts p1 ON p1.id = c.new_part_id
            JOIN entries e1 ON e1.id = p1.entry_id
            JOIN documents d1 ON d1.id = p1.doc_id
            JOIN parts p2 ON p2.id = c.existing_part_id
            JOIN entries e2 ON e2.id = p2.entry_id
            JOIN documents d2 ON d2.id = p2.doc_id
            WHERE c.status = 'pending'
              AND p1.deleted_at IS NULL AND e1.deleted_at IS NULL AND d1.deleted_at IS NULL
              AND p2.deleted_at IS NULL AND e2.deleted_at IS NULL AND d2.deleted_at IS NULL
              AND c.sensitivity = 'light'
              AND p1.sensitivity = 'light'
              AND p2.sensitivity = 'light'
              AND (d1.fixed_sensitivity IS NULL OR d1.fixed_sensitivity = 'light')
              AND (d2.fixed_sensitivity IS NULL OR d2.fixed_sensitivity = 'light')
            """
        ).fetchone()
        return int(row["cnt"])

    @classmethod
    def _wake_load_pending_conflicts(
        cls,
        conn: sqlite3.Connection,
        *,
        include_dark: bool,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        light_clause = (
            ""
            if include_dark
            else """
              AND c.sensitivity = 'light'
              AND p1.sensitivity = 'light'
              AND p2.sensitivity = 'light'
              AND (d1.fixed_sensitivity IS NULL OR d1.fixed_sensitivity = 'light')
              AND (d2.fixed_sensitivity IS NULL OR d2.fixed_sensitivity = 'light')
            """
        )
        rows = conn.execute(
            f"""
            SELECT
                c.id,
                c.new_part_id,
                c.existing_part_id,
                c.evidence,
                c.sensitivity,
                c.status,
                c.created_at,
                p1.content AS new_content,
                p1.entry_id AS new_entry_id,
                e1.occurred_start AS new_occurred_start,
                d1.slug AS new_doc_slug,
                p2.content AS existing_content,
                p2.entry_id AS existing_entry_id,
                e2.occurred_start AS existing_occurred_start,
                d2.slug AS existing_doc_slug
            FROM conflicts c
            JOIN parts p1 ON p1.id = c.new_part_id
            JOIN entries e1 ON e1.id = p1.entry_id
            JOIN documents d1 ON d1.id = p1.doc_id
            JOIN parts p2 ON p2.id = c.existing_part_id
            JOIN entries e2 ON e2.id = p2.entry_id
            JOIN documents d2 ON d2.id = p2.doc_id
            WHERE c.status = 'pending'
              AND p1.deleted_at IS NULL AND e1.deleted_at IS NULL AND d1.deleted_at IS NULL
              AND p2.deleted_at IS NULL AND e2.deleted_at IS NULL AND d2.deleted_at IS NULL
              {light_clause}
            ORDER BY c.created_at DESC, c.id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [cls._serialize_conflict(r) for r in rows]

    @staticmethod
    def _render_wake_static(
        *,
        mode: str,
        boot_docs: list[dict[str, Any]],
        topics: list[dict[str, Any]],
        dark_topics: list[dict[str, Any]],
        week_summaries: list[dict[str, Any]],
        coarse_day_summaries: list[dict[str, Any]],
        fine_day_summaries: list[dict[str, Any]],
    ) -> str:
        """Render the Prompt-Cache-friendly static prefix (strictly absolute dates, no current time)."""
        blocks: list[str] = []

        # 1. Boot documents
        boot_lines: list[str] = []
        for b in boot_docs:
            if b["content"]:
                boot_lines.append(f"### {b['title']} ({b['slug']})\n{b['content']}")
        if boot_lines:
            blocks.append("## 开机底色\n" + "\n\n".join(boot_lines))

        if mode == "code":
            if topics:
                topic_lines = [
                    f"- {t['slug']} | {t['title']}: {t['summary_hint'] or '活跃'}" for t in topics
                ]
                blocks.append("## 活跃主题本\n" + "\n".join(topic_lines))
            return "\n\n".join(blocks)

        if mode == "night" and dark_topics:
            dt_lines = [
                f"- {t['slug']} [{t['category']}] | {t['title']}: {t['summary_hint'] or '活跃'}"
                for t in dark_topics
            ]
            blocks.append("## 活跃暗区主题本\n" + "\n".join(dt_lines))

        # 2. Sealed week summaries (ascending)
        if week_summaries:
            w_lines: list[str] = []
            for w in week_summaries:
                kp_suffix = f" | 关键锚点: {'；'.join(w['key_points'])}" if w["key_points"] else ""
                w_lines.append(f"- {w['week_key']} [{w['date_range_display']}]: {w['coarse_text']}{kp_suffix}")
            blocks.append("## 封账周摘要\n" + "\n".join(w_lines))

        # 3. Sealed coarse day summaries (ascending)
        if coarse_day_summaries:
            c_lines: list[str] = []
            for c in coarse_day_summaries:
                kp_suffix = f" | 关键锚点: {'；'.join(c['key_points'])}" if c["key_points"] else ""
                c_lines.append(f"- {c['date_display']}: {c['coarse_text']}{kp_suffix}")
            blocks.append("## 封账粗日摘要\n" + "\n".join(c_lines))

        # 4. Sealed fine day summaries (ascending)
        if fine_day_summaries:
            f_lines: list[str] = []
            for f in fine_day_summaries:
                kp_suffix = f" | 关键锚点: {'；'.join(f['key_points'])}" if f["key_points"] else ""
                f_lines.append(f"- {f['date_display']}: {f['text']}{kp_suffix}")
            blocks.append("## 封账细日摘要\n" + "\n".join(f_lines))

        return "\n\n".join(blocks)

    @staticmethod
    def _render_wake_dynamic(
        *,
        mode: str,
        today_draft: dict[str, Any] | None,
        fallback_snippets: list[dict[str, Any]],
        bookmarks: list[dict[str, Any]],
        reminders: list[dict[str, Any]],
        postcards: list[dict[str, Any]],
        pending_conflicts: list[dict[str, Any]] | None = None,
        flashback: dict[str, Any] | None = None,
        alert_messages: list[str],
        current_time: str,
        truncated: list[str],
    ) -> str:
        """Render the dynamic suffix placed strictly after ---动态区---."""
        blocks: list[str] = []

        # 5. Today draft & safe fallback snippets (talk modes only)
        if mode != "code":
            live_lines: list[str] = []
            if today_draft is not None:
                draft_text = today_draft["fine_text"] or today_draft["coarse_text"]
                live_lines.append(f"- {today_draft['date_display']} [草稿]: {draft_text}")
            for fb in fallback_snippets:
                live_lines.append(f"- {fb['date_display']} ({fb['occurred_display']}): {fb['snippet']}")
            if live_lines:
                blocks.append("## 实时进展与兜底片段\n" + "\n".join(live_lines))

        # 6. Bookmarks + Reminders
        br_lines: list[str] = []
        for bm in bookmarks:
            logs_tail = ""
            if bm["recent_logs"]:
                formatted_logs = " / ".join(
                    RosemaryService._format_bookmark_log_item(x) for x in bm["recent_logs"]
                )
                logs_tail = f" | 近期记录: {formatted_logs}"
            if mode == "code":
                if bm["scope"] == "global":
                    br_lines.append(f"- [global] {bm['display']}")
                else:
                    br_lines.append(f"- [{bm['scope']}] {bm['display']}{logs_tail}")
            else:
                br_lines.append(f"- [{bm['kind']}/{bm['scope']}] {bm['display']}{logs_tail}")
        for rem in reminders:
            due_hint = f" (截止: {rem['due_at']})" if rem["due_at"] else ""
            notes_hint = f" - {rem['notes']}" if rem["notes"] else ""
            br_lines.append(f"- [提醒] {rem['title']}{due_hint}{notes_hint}")
        if br_lines:
            blocks.append("## 书签与提醒\n" + "\n".join(br_lines))

        # 7. Channel postcards
        if postcards:
            pc_lines = [f"- [{pc['channel']} {pc['created_at']}] {pc['content']}" for pc in postcards]
            blocks.append("## 频道明信片\n" + "\n".join(pc_lines))

        # 8. Alerts, pending conflicts, optional flashback, metadata, current time, and truncated IDs
        meta_lines: list[str] = [f"- 当前时间: {current_time}"]
        for msg in alert_messages:
            meta_lines.append(f"- {msg}")
        for cf in pending_conflicts or ():
            ev = f" | 依据: {cf['evidence']}" if cf.get("evidence") else ""
            meta_lines.append(
                f"- [冲突 {cf['id']}] 旧({cf['existing_part_id']}): {cf['existing_snippet']} "
                f"↔ 新({cf['new_part_id']}): {cf['new_snippet']}{ev}"
            )
        if flashback is not None:
            meta_lines.append(
                f"- [走神闪回] ({flashback['occurred_display']} / {flashback['doc_slug']}) "
                f"{_compact_snippet(flashback['content'])}"
            )
        if truncated:
            meta_lines.append(f"- 已裁剪 (truncated): {json.dumps(truncated, ensure_ascii=False)}")
        blocks.append("## 状态与提示\n" + "\n".join(meta_lines))

        return "\n\n".join(blocks)

    # ------------------------------------------------------------------
    # Phase 1.5 Helpers: Auxiliary Sensitivity, Dates, Recurrence & Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_date_only(value: Any, *, field_name: str = "anchor_date") -> str:
        if not isinstance(value, str):
            raise ValidationError(
                f"Invalid {field_name} {value!r}; expected strict YYYY-MM-DD",
                code=f"invalid_{field_name}",
            )
        cleaned = value.strip()
        if not _DATE_ONLY_RE.match(cleaned):
            raise ValidationError(
                f"Invalid {field_name} {value!r}; expected strict YYYY-MM-DD",
                code=f"invalid_{field_name}",
            )
        try:
            date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValidationError(
                f"Invalid {field_name} {value!r}; expected strict YYYY-MM-DD",
                code=f"invalid_{field_name}",
            ) from exc
        return cleaned

    def _normalize_date_or_iso(
        self,
        value: str | datetime,
        *,
        date_only_time: str,
        field_name: str,
    ) -> str:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValidationError(
                    f"Invalid {field_name}: cannot be empty",
                    code=f"invalid_{field_name}",
                )
            if _DATE_ONLY_RE.match(cleaned):
                try:
                    date.fromisoformat(cleaned)
                except ValueError as exc:
                    raise ValidationError(
                        f"Invalid {field_name}: {value!r}",
                        code=f"invalid_{field_name}",
                    ) from exc
                dt = parse_iso(f"{cleaned}T{date_only_time}", default_tz=self.config.user_tz)
                return dt.isoformat(timespec="seconds")
            try:
                return self._normalize_timestamp_preserve_offset(cleaned)
            except ValidationError as exc:
                raise ValidationError(
                    f"Invalid {field_name}: {value!r}",
                    code=f"invalid_{field_name}",
                ) from exc
        if isinstance(value, datetime):
            try:
                return self._normalize_timestamp_preserve_offset(value)
            except ValidationError as exc:
                raise ValidationError(
                    f"Invalid {field_name}: {value!r}",
                    code=f"invalid_{field_name}",
                ) from exc
        raise ValidationError(
            f"Invalid {field_name}: {value!r}",
            code=f"invalid_{field_name}",
        )

    def _parse_reminder_ts(self, value: str) -> datetime:
        cleaned = str(value).strip()
        if _DATE_ONLY_RE.match(cleaned):
            cleaned = f"{cleaned}T{self.config.day_cutoff}:00"
        return parse_iso(cleaned, default_tz=self.config.user_tz)

    @staticmethod
    def _normalize_channel(channel: str | None, *, default: str | None = None) -> str | None:
        if channel is None:
            return default
        if not isinstance(channel, str):
            raise ValidationError("channel must be a string", code="invalid_channel")
        cleaned = channel.strip().lower()
        if not cleaned:
            raise ValidationError("channel must be a non-empty string", code="invalid_channel")
        return cleaned

    @staticmethod
    def _validate_pagination(limit: int, offset: int) -> None:
        if not _is_strict_int(limit) or limit < 1:
            raise ValidationError("limit must be an integer >= 1", code="invalid_limit")
        if not _is_strict_int(offset) or offset < 0:
            raise ValidationError("offset must be an integer >= 0", code="invalid_offset")

    @staticmethod
    def _validate_recurrence(
        recurrence: str | None,
        recurrence_interval: int | None,
    ) -> tuple[str | None, int | None]:
        if recurrence is None:
            if recurrence_interval is not None:
                raise ValidationError(
                    "recurrence_interval cannot be specified when recurrence is None",
                    code="invalid_recurrence_interval",
                )
            return None, None
        if not isinstance(recurrence, str) or recurrence not in _VALID_RECURRENCES:
            raise ValidationError(
                f"Invalid recurrence {recurrence!r}; expected one of {sorted(_VALID_RECURRENCES)}",
                code="invalid_recurrence",
            )
        if recurrence == "every_n_days":
            if not _is_strict_int(recurrence_interval) or recurrence_interval < 1:
                raise ValidationError(
                    "recurrence='every_n_days' requires recurrence_interval to be an integer >= 1",
                    code="invalid_recurrence_interval",
                )
            return recurrence, recurrence_interval
        if recurrence_interval is None:
            return recurrence, 1
        if not _is_strict_int(recurrence_interval) or recurrence_interval < 1:
            raise ValidationError(
                "recurrence_interval must be an integer >= 1",
                code="invalid_recurrence_interval",
            )
        return recurrence, recurrence_interval

    @staticmethod
    def _add_recurrence_steps(base_dt: datetime, recurrence: str, interval: int, steps: int) -> datetime:
        total = interval * steps
        if recurrence in ("daily", "every_n_days"):
            return base_dt + timedelta(days=total)
        if recurrence == "weekly":
            return base_dt + timedelta(weeks=total)
        if recurrence == "monthly":
            total_months = (base_dt.year * 12 + (base_dt.month - 1)) + total
            new_year, zero_month = divmod(total_months, 12)
            new_month = zero_month + 1
            max_day = calendar.monthrange(new_year, new_month)[1]
            new_day = min(base_dt.day, max_day)
            return base_dt.replace(year=new_year, month=new_month, day=new_day)
        if recurrence == "yearly":
            new_year = base_dt.year + total
            max_day = calendar.monthrange(new_year, base_dt.month)[1]
            new_day = min(base_dt.day, max_day)
            return base_dt.replace(year=new_year, day=new_day)
        raise ValidationError(f"Unsupported recurrence: {recurrence!r}", code="invalid_recurrence")

    @classmethod
    def _compute_next_recurrence(
        cls,
        *,
        base_dt: datetime,
        now_dt: datetime,
        recurrence: str,
        interval: int,
    ) -> datetime:
        eff_interval = max(1, int(interval))
        now_in_base_tz = now_dt.astimezone(base_dt.tzinfo) if base_dt.tzinfo is not None else now_dt

        if recurrence in ("daily", "every_n_days"):
            diff_days = (now_dt - base_dt).total_seconds() / 86400.0
            step = max(1, int(diff_days // eff_interval))
        elif recurrence == "weekly":
            diff_days = (now_dt - base_dt).total_seconds() / 86400.0
            step = max(1, int(diff_days // (7 * eff_interval)))
        elif recurrence == "monthly":
            months_diff = (now_in_base_tz.year - base_dt.year) * 12 + (now_in_base_tz.month - base_dt.month)
            step = max(1, months_diff // eff_interval)
        elif recurrence == "yearly":
            years_diff = now_in_base_tz.year - base_dt.year
            step = max(1, years_diff // eff_interval)
        else:
            raise ValidationError(f"Unsupported recurrence: {recurrence!r}", code="invalid_recurrence")

        candidate = cls._add_recurrence_steps(base_dt, recurrence, eff_interval, step)
        while candidate <= now_dt:
            step += 1
            candidate = cls._add_recurrence_steps(base_dt, recurrence, eff_interval, step)
        return candidate

    def _resolve_aux_sensitivity(
        self,
        conn: sqlite3.Connection,
        *,
        requested_sensitivity: str | None,
        existing_sensitivity: str | None,
        texts_to_scan: Iterable[str],
        source_entry_id: str | None,
        target_type: str,
        target_id: str,
    ) -> tuple[str, bool, bool, list[str]]:
        """Enforce Phase 1.5 dark-attribute inheritance, one-way ratchet, and wordlist hard floor."""
        if requested_sensitivity is not None and requested_sensitivity not in _VALID_SENSITIVITIES:
            raise ValidationError(
                f"Invalid sensitivity {requested_sensitivity!r}; expected 'light' or 'dark'",
                code="invalid_sensitivity",
            )
        if existing_sensitivity == "dark" and requested_sensitivity == "light":
            raise PermissionDeniedError(
                "Cannot declassify a dark item back to light (one-way sensitivity ratchet).",
                code="declassify_not_allowed",
            )

        final_sensitivity = (
            "dark" if (existing_sensitivity == "dark" or requested_sensitivity == "dark") else "light"
        )
        inherited_dark = False

        if source_entry_id is not None:
            if not isinstance(source_entry_id, str) or not source_entry_id.strip():
                raise ValidationError(
                    "source_entry_id must be a non-empty string",
                    code="invalid_source_entry_id",
                )
            cleaned_source_id = source_entry_id.strip()
            entry, doc = self._find_entry_with_doc(conn, cleaned_source_id)
            conn.execute(
                """
                INSERT OR IGNORE INTO sensitivity_links (source_type, source_id, target_type, target_id)
                VALUES ('entry', ?, ?, ?)
                """,
                (cleaned_source_id, target_type, target_id),
            )
            if int(entry["has_dark"]) == 1 or doc["fixed_sensitivity"] == "dark":
                final_sensitivity = "dark"
                inherited_dark = True

        auto_upgraded = False
        matched_terms: list[str] = []
        if final_sensitivity == "light":
            seen_terms: set[str] = set()
            for text in texts_to_scan:
                if not isinstance(text, str) or not text.strip():
                    continue
                for term in self.scanner.scan(text):
                    if term not in seen_terms:
                        seen_terms.add(term)
                        matched_terms.append(term)
            if matched_terms:
                final_sensitivity = "dark"
                auto_upgraded = True

        return final_sensitivity, inherited_dark, auto_upgraded, matched_terms

    @staticmethod
    def _format_bookmark_log_item(item: Any) -> str:
        if isinstance(item, dict):
            ts = str(item.get("created_at") or item.get("ts") or "")
            date_part = ts[:10] if len(ts) >= 10 else ts
            text = str(item.get("content") or item.get("text") or "")
            wid = str(item.get("window_id") or "").strip()
            prefix = f"[{date_part}] " if date_part else ""
            suffix = f" ({wid})" if wid else ""
            return f"{prefix}{text}{suffix}".strip()
        return str(item)

    @staticmethod
    def _serialize_bookmark_log(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "bookmark_id": row["bookmark_id"],
            "content": row["content"],
            "sensitivity": row["sensitivity"],
            "source_entry_id": row["source_entry_id"],
            "window_id": row["window_id"],
            "created_at": row["created_at"],
        }

    @classmethod
    def _load_bookmark_logs(
        cls,
        conn: sqlite3.Connection,
        *,
        bookmark_id: str,
        include_dark: bool,
    ) -> list[dict[str, Any]]:
        sens_clause = "" if include_dark else "AND sensitivity = 'light'"
        rows = conn.execute(
            f"""
            SELECT id, bookmark_id, content, sensitivity, source_entry_id, window_id, created_at
            FROM bookmark_logs
            WHERE bookmark_id = ?
              {sens_clause}
            ORDER BY created_at ASC, id ASC
            """,
            (bookmark_id,),
        ).fetchall()
        return [cls._serialize_bookmark_log(r) for r in rows]

    def _serialize_bookmark(
        self,
        row: sqlite3.Row,
        *,
        logs: list[dict[str, Any]],
        today_date: date,
        now_dt: datetime,
    ) -> dict[str, Any]:
        elapsed_days: int | None = None
        days_remaining: int | None = None
        if row["kind"] == "since" and row["anchor_date"]:
            try:
                anchor = date.fromisoformat(str(row["anchor_date"])[:10])
                elapsed_days = max(1, (today_date - anchor).days + 1)
            except ValueError:
                elapsed_days = None
        elif row["kind"] == "countdown" and row["anchor_date"]:
            try:
                target = date.fromisoformat(str(row["anchor_date"])[:10])
                days_remaining = (target - today_date).days
            except ValueError:
                days_remaining = None

        expires_expired = False
        if row["expires_at"]:
            raw_exp = str(row["expires_at"]).strip()
            if _DATE_ONLY_RE.match(raw_exp):
                raw_exp = f"{raw_exp}T23:59:59"
            exp_dt = parse_iso(raw_exp, default_tz=self.config.user_tz)
            expires_expired = exp_dt < now_dt
        countdown_expired = row["kind"] == "countdown" and days_remaining is not None and days_remaining < 0
        is_expired = bool(expires_expired or countdown_expired)

        updated_dt = parse_iso(row["updated_at"], default_tz=self.config.user_tz)
        delta = now_dt - updated_dt
        days_since_update = max(0, int(delta.total_seconds() // 86400))
        is_stale = bool(
            row["kind"] == "since" and row["closed_at"] is None and delta > timedelta(days=30)
        )
        stale_reminder = (
            f"已超过 {days_since_update} 天未更新，确认是否仍在持续或可以关闭" if is_stale else None
        )

        if row["kind"] == "since":
            base_label = (
                f"{row['title']}（第 {elapsed_days} 天）" if elapsed_days is not None else row["title"]
            )
            display = f"{base_label}（{stale_reminder}）" if is_stale else base_label
        elif row["kind"] == "countdown":
            display = (
                f"{row['title']}（目标 {row['anchor_date']}，余 {days_remaining} 天）"
                if days_remaining is not None
                else row["title"]
            )
        else:
            display = row["title"]

        return {
            "id": row["id"],
            "idempotency_key": row["idempotency_key"],
            "title": row["title"],
            "kind": row["kind"],
            "scope": row["scope"],
            "anchor_date": row["anchor_date"],
            "expires_at": row["expires_at"],
            "sensitivity": row["sensitivity"],
            "source_entry_id": row["source_entry_id"],
            "closed_at": row["closed_at"],
            "updated_at": row["updated_at"],
            "elapsed_days": elapsed_days,
            "days_remaining": days_remaining,
            "is_expired": is_expired,
            "days_since_update": days_since_update,
            "is_stale": is_stale,
            "stale_reminder": stale_reminder,
            "recent_logs": logs[-5:],
            "log_count": len(logs),
            "display": display,
        }

    def _serialize_reminder(
        self,
        row: sqlite3.Row,
        *,
        now_dt: datetime,
    ) -> dict[str, Any]:
        is_snoozed = bool(row["snoozed_until"] and self._parse_reminder_ts(row["snoozed_until"]) > now_dt)
        if row["deleted_at"] is not None or row["completed_at"] is not None or is_snoozed:
            is_due = False
        elif row["due_at"]:
            is_due = self._parse_reminder_ts(row["due_at"]) <= now_dt
        else:
            is_due = True

        return {
            "id": row["id"],
            "idempotency_key": row["idempotency_key"],
            "title": row["title"],
            "notes": row["notes"],
            "due_at": row["due_at"],
            "recurrence": row["recurrence"],
            "recurrence_interval": row["recurrence_interval"],
            "sensitivity": row["sensitivity"],
            "source_entry_id": row["source_entry_id"],
            "completed_at": row["completed_at"],
            "snoozed_until": row["snoozed_until"],
            "deleted_at": row["deleted_at"],
            "updated_at": row["updated_at"],
            "is_due": is_due,
            "is_snoozed": is_snoozed,
        }

    @staticmethod
    def _serialize_postcard(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "idempotency_key": row["idempotency_key"],
            "channel": row["channel"],
            "content": row["content"],
            "sensitivity": row["sensitivity"],
            "source_entry_id": row["source_entry_id"],
            "archived_at": row["archived_at"],
            "created_at": row["created_at"],
        }

    @staticmethod
    def _clean_optional_idempotency_key(idempotency_key: str | None) -> str | None:
        if idempotency_key is None:
            return None
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValidationError(
                "idempotency_key must be a non-empty string",
                code="invalid_idempotency_key",
            )
        return idempotency_key.strip()

    # ------------------------------------------------------------------
    # Phase 1.5 Public Tools: bookmark, remind, postcard
    # ------------------------------------------------------------------

    def bookmark(
        self,
        action: str,
        *,
        bookmark_id: str | None = None,
        idempotency_key: str | None = None,
        title: str | None = None,
        kind: str | None = None,
        scope: str | None = None,
        anchor_date: str | None = None,
        expires_at: str | datetime | None = None,
        sensitivity: str | None = None,
        source_entry_id: str | None = None,
        content: str | None = None,
        log_text: str | None = None,
        window_id: str | None = None,
        include_dark: bool = False,
        include_closed: bool = False,
        now: str | datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Manage living status bookmarks (since / countdown / ongoing) with strict sensitivity isolation."""
        if action not in _VALID_BOOKMARK_ACTIONS:
            raise ValidationError(
                f"Invalid bookmark action {action!r}; expected one of {sorted(_VALID_BOOKMARK_ACTIONS)}",
                code="invalid_bookmark_action",
            )
        if kind is not None and kind not in _VALID_BOOKMARK_KINDS:
            raise ValidationError(
                f"Invalid bookmark kind {kind!r}; expected one of {sorted(_VALID_BOOKMARK_KINDS)}",
                code="invalid_bookmark_kind",
            )
        if scope is not None and scope not in _VALID_BOOKMARK_SCOPES:
            raise ValidationError(
                f"Invalid bookmark scope {scope!r}; expected one of {sorted(_VALID_BOOKMARK_SCOPES)}",
                code="invalid_bookmark_scope",
            )
        validated_anchor_date = (
            self._validate_date_only(anchor_date, field_name="anchor_date")
            if anchor_date is not None
            else None
        )
        normalized_expires_at = (
            self._normalize_date_or_iso(expires_at, date_only_time="23:59:59", field_name="expires_at")
            if expires_at is not None
            else None
        )
        self._validate_pagination(limit, offset)
        cleaned_idempotency_key = self._clean_optional_idempotency_key(idempotency_key)

        cleaned_bookmark_id: str | None = None
        if bookmark_id is not None:
            if not isinstance(bookmark_id, str) or not bookmark_id.strip():
                raise ValidationError("bookmark_id must be a non-empty string", code="invalid_bookmark_id")
            cleaned_bookmark_id = bookmark_id.strip()

        cleaned_source_entry_id: str | None = None
        if source_entry_id is not None:
            if not isinstance(source_entry_id, str) or not source_entry_id.strip():
                raise ValidationError(
                    "source_entry_id must be a non-empty string",
                    code="invalid_source_entry_id",
                )
            cleaned_source_entry_id = source_entry_id.strip()

        now_dt, now_str = self._resolve_now(now)
        today_str = compute_diary_date(now_str, self.config.user_tz, self.config.day_cutoff)
        today_date = date.fromisoformat(today_str)

        if action == "list":
            clauses = ["1 = 1"]
            params: list[Any] = []
            if not include_dark:
                clauses.append("sensitivity = 'light'")
            if not include_closed:
                clauses.append("closed_at IS NULL")
            if scope is not None:
                clauses.append("scope = ?")
                params.append(scope)
            if kind is not None:
                clauses.append("kind = ?")
                params.append(kind)
            where_sql = " AND ".join(clauses)

            all_items: list[dict[str, Any]] = []
            with self.db.read_conn() as conn:
                rows = conn.execute(
                    f"""
                    SELECT *
                    FROM bookmarks
                    WHERE {where_sql}
                    ORDER BY updated_at DESC, id ASC
                    """,
                    params,
                ).fetchall()

                for r in rows:
                    logs = self._load_bookmark_logs(conn, bookmark_id=r["id"], include_dark=include_dark)
                    item = self._serialize_bookmark(r, logs=logs, today_date=today_date, now_dt=now_dt)
                    if not include_closed and item["is_expired"]:
                        continue
                    all_items.append(item)

            paged = all_items[offset : offset + limit]
            return {
                "action": "list",
                "bookmarks": paged,
                "total": len(all_items),
                "limit": limit,
                "offset": offset,
            }

        if action == "upsert":
            cleaned_title: str | None = None
            if title is not None:
                if not isinstance(title, str) or not title.strip():
                    raise ValidationError("title must be a non-empty string", code="invalid_title")
                cleaned_title = title.strip()

            with self.db.write_tx() as conn:
                if cleaned_idempotency_key is not None:
                    existing_idem = conn.execute(
                        "SELECT * FROM bookmarks WHERE idempotency_key = ?",
                        (cleaned_idempotency_key,),
                    ).fetchone()
                    if existing_idem is not None:
                        effective_req_sens = sensitivity if sensitivity is not None else "light"
                        dark_replay_mismatch = (
                            existing_idem["sensitivity"] == "dark" and effective_req_sens != "dark"
                        )
                        exp_scope = scope if scope is not None else "global"
                        anchor_matches = (
                            validated_anchor_date == existing_idem["anchor_date"]
                            if validated_anchor_date is not None
                            else (existing_idem["kind"] == "since" or existing_idem["anchor_date"] is None)
                        )
                        same_payload = (
                            not dark_replay_mismatch
                            and (cleaned_bookmark_id is None or cleaned_bookmark_id == existing_idem["id"])
                            and cleaned_title == existing_idem["title"]
                            and (kind is None or kind == existing_idem["kind"])
                            and (
                                (scope is None and cleaned_bookmark_id is not None)
                                or exp_scope == existing_idem["scope"]
                            )
                            and anchor_matches
                            and normalized_expires_at == existing_idem["expires_at"]
                            and cleaned_source_entry_id == existing_idem["source_entry_id"]
                            and existing_idem["sensitivity"] == effective_req_sens
                        )
                        if not same_payload:
                            err_details: dict[str, Any] = {"idempotency_key": cleaned_idempotency_key}
                            if not dark_replay_mismatch:
                                err_details["existing_bookmark_id"] = existing_idem["id"]
                            raise ConflictError(
                                f"Idempotency key {cleaned_idempotency_key!r} was already used for a different bookmark payload.",
                                code="idempotency_conflict",
                                details=err_details,
                            )
                        logs = self._load_bookmark_logs(
                            conn,
                            bookmark_id=existing_idem["id"],
                            include_dark=(existing_idem["sensitivity"] == "dark"),
                        )
                        serialized = self._serialize_bookmark(
                            existing_idem, logs=logs, today_date=today_date, now_dt=now_dt
                        )
                        return {
                            "action": "upsert",
                            "created": False,
                            "deduplicated": True,
                            "dedup_reason": "idempotency_key",
                            "bookmark": serialized,
                            "inherited_dark": False,
                            "auto_upgraded": False,
                            "matched_terms": [],
                        }

                effective_id = cleaned_bookmark_id if cleaned_bookmark_id is not None else _new_id("bm")
                existing = conn.execute(
                    "SELECT * FROM bookmarks WHERE id = ?",
                    (effective_id,),
                ).fetchone()

                if existing is None:
                    if cleaned_title is None:
                        raise ValidationError(
                            "title is required when creating a bookmark",
                            code="missing_title",
                        )
                    if kind is None:
                        raise ValidationError(
                            "kind is required when creating a bookmark",
                            code="missing_bookmark_kind",
                        )
                    effective_title = cleaned_title
                    effective_kind = kind
                    effective_scope = scope if scope is not None else "global"
                    effective_anchor_date = validated_anchor_date
                    if effective_kind == "since" and effective_anchor_date is None:
                        effective_anchor_date = today_str
                    if effective_kind == "countdown" and effective_anchor_date is None:
                        raise ValidationError(
                            "countdown bookmark requires anchor_date (YYYY-MM-DD)",
                            code="missing_anchor_date",
                        )
                    effective_expires_at = normalized_expires_at

                    final_sens, inherited_dark, auto_upgraded, matched_terms = self._resolve_aux_sensitivity(
                        conn,
                        requested_sensitivity=sensitivity,
                        existing_sensitivity=None,
                        texts_to_scan=[effective_title],
                        source_entry_id=cleaned_source_entry_id,
                        target_type="bookmark",
                        target_id=effective_id,
                    )

                    conn.execute(
                        """
                        INSERT INTO bookmarks (
                            id, idempotency_key, title, kind, scope, anchor_date, expires_at,
                            sensitivity, source_entry_id, closed_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                        """,
                        (
                            effective_id,
                            cleaned_idempotency_key,
                            effective_title,
                            effective_kind,
                            effective_scope,
                            effective_anchor_date,
                            effective_expires_at,
                            final_sens,
                            cleaned_source_entry_id,
                            now_str,
                        ),
                    )
                    created = True
                else:
                    effective_title = cleaned_title if cleaned_title is not None else existing["title"]
                    effective_kind = kind if kind is not None else existing["kind"]
                    effective_scope = scope if scope is not None else existing["scope"]
                    effective_anchor_date = (
                        validated_anchor_date if anchor_date is not None else existing["anchor_date"]
                    )
                    if effective_kind == "since" and effective_anchor_date is None:
                        effective_anchor_date = today_str
                    if effective_kind == "countdown" and effective_anchor_date is None:
                        raise ValidationError(
                            "countdown bookmark requires anchor_date (YYYY-MM-DD)",
                            code="missing_anchor_date",
                        )
                    effective_expires_at = (
                        normalized_expires_at if expires_at is not None else existing["expires_at"]
                    )
                    effective_source_entry_id = (
                        existing["source_entry_id"]
                        if existing["source_entry_id"] is not None
                        else cleaned_source_entry_id
                    )
                    effective_idem_key = (
                        existing["idempotency_key"]
                        if existing["idempotency_key"] is not None
                        else cleaned_idempotency_key
                    )

                    final_sens, inherited_dark, auto_upgraded, matched_terms = self._resolve_aux_sensitivity(
                        conn,
                        requested_sensitivity=sensitivity,
                        existing_sensitivity=existing["sensitivity"],
                        texts_to_scan=[effective_title],
                        source_entry_id=cleaned_source_entry_id,
                        target_type="bookmark",
                        target_id=effective_id,
                    )

                    conn.execute(
                        """
                        UPDATE bookmarks
                        SET idempotency_key = ?,
                            title = ?,
                            kind = ?,
                            scope = ?,
                            anchor_date = ?,
                            expires_at = ?,
                            sensitivity = ?,
                            source_entry_id = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            effective_idem_key,
                            effective_title,
                            effective_kind,
                            effective_scope,
                            effective_anchor_date,
                            effective_expires_at,
                            final_sens,
                            effective_source_entry_id,
                            now_str,
                            effective_id,
                        ),
                    )
                    if existing["sensitivity"] != "dark" and final_sens == "dark":
                        conn.execute(
                            "UPDATE bookmark_logs SET sensitivity = 'dark' WHERE bookmark_id = ? AND sensitivity != 'dark'",
                            (effective_id,),
                        )
                    created = False

                row = conn.execute("SELECT * FROM bookmarks WHERE id = ?", (effective_id,)).fetchone()
                assert row is not None
                logs = self._load_bookmark_logs(
                    conn,
                    bookmark_id=effective_id,
                    include_dark=(row["sensitivity"] == "dark"),
                )
                serialized = self._serialize_bookmark(row, logs=logs, today_date=today_date, now_dt=now_dt)

            return {
                "action": "upsert",
                "created": created,
                "deduplicated": False,
                "dedup_reason": None,
                "bookmark": serialized,
                "inherited_dark": inherited_dark,
                "auto_upgraded": auto_upgraded,
                "matched_terms": matched_terms,
            }

        if action == "append_log":
            if cleaned_bookmark_id is None:
                raise ValidationError("bookmark_id is required for append_log", code="missing_bookmark_id")
            raw_log_content = content if content is not None else log_text
            if not isinstance(raw_log_content, str) or not raw_log_content.strip():
                raise ValidationError(
                    "content (or log_text) must be a non-empty string for append_log",
                    code="missing_log_text",
                )
            cleaned_log_content = raw_log_content.strip()
            if window_id is not None and not isinstance(window_id, str):
                raise ValidationError("window_id must be a string", code="invalid_window_id")
            cleaned_window_id = window_id.strip() if isinstance(window_id, str) and window_id.strip() else None

            with self.db.write_tx() as conn:
                if cleaned_idempotency_key is not None:
                    existing_log = conn.execute(
                        "SELECT * FROM bookmark_logs WHERE idempotency_key = ?",
                        (cleaned_idempotency_key,),
                    ).fetchone()
                    if existing_log is not None:
                        effective_req_sens = sensitivity if sensitivity is not None else "light"
                        dark_replay_mismatch = (
                            existing_log["sensitivity"] == "dark" and effective_req_sens != "dark"
                        )
                        same_payload = (
                            not dark_replay_mismatch
                            and existing_log["bookmark_id"] == cleaned_bookmark_id
                            and existing_log["content"] == cleaned_log_content
                            and existing_log["window_id"] == cleaned_window_id
                            and existing_log["source_entry_id"] == cleaned_source_entry_id
                            and existing_log["sensitivity"] == effective_req_sens
                        )
                        if not same_payload:
                            err_details = {"idempotency_key": cleaned_idempotency_key}
                            if not dark_replay_mismatch:
                                err_details["existing_log_id"] = existing_log["id"]
                            raise ConflictError(
                                f"Idempotency key {cleaned_idempotency_key!r} was already used for a different bookmark log.",
                                code="idempotency_conflict",
                                details=err_details,
                            )
                        parent_row = conn.execute(
                            "SELECT * FROM bookmarks WHERE id = ?",
                            (existing_log["bookmark_id"],),
                        ).fetchone()
                        assert parent_row is not None
                        logs = self._load_bookmark_logs(
                            conn,
                            bookmark_id=parent_row["id"],
                            include_dark=(parent_row["sensitivity"] == "dark"),
                        )
                        serialized = self._serialize_bookmark(
                            parent_row, logs=logs, today_date=today_date, now_dt=now_dt
                        )
                        return {
                            "action": "append_log",
                            "deduplicated": True,
                            "dedup_reason": "idempotency_key",
                            "bookmark": serialized,
                            "appended_log": self._serialize_bookmark_log(existing_log),
                            "log_count": len(logs),
                            "inherited_dark": False,
                            "auto_upgraded": False,
                            "matched_terms": [],
                        }

                row = conn.execute(
                    "SELECT * FROM bookmarks WHERE id = ?",
                    (cleaned_bookmark_id,),
                ).fetchone()
                if row is None:
                    raise NotFoundError(
                        f"Bookmark not found: {cleaned_bookmark_id}",
                        code="bookmark_not_found",
                    )
                if row["closed_at"] is not None:
                    raise ConflictError(
                        f"Bookmark is already closed: {cleaned_bookmark_id}",
                        code="bookmark_closed",
                    )

                log_id = _new_id("bml")
                final_sens, inherited_dark, auto_upgraded, matched_terms = self._resolve_aux_sensitivity(
                    conn,
                    requested_sensitivity=sensitivity,
                    existing_sensitivity=row["sensitivity"],
                    texts_to_scan=[cleaned_log_content],
                    source_entry_id=cleaned_source_entry_id,
                    target_type="bookmark_log",
                    target_id=log_id,
                )
                if row["sensitivity"] == "dark" and sensitivity != "dark":
                    inherited_dark = True

                # Record bidirectional/lineage sensitivity links
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sensitivity_links (source_type, source_id, target_type, target_id)
                    VALUES ('bookmark', ?, 'bookmark_log', ?)
                    """,
                    (cleaned_bookmark_id, log_id),
                )
                if cleaned_source_entry_id is not None:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO sensitivity_links (source_type, source_id, target_type, target_id)
                        VALUES ('entry', ?, 'bookmark', ?)
                        """,
                        (cleaned_source_entry_id, cleaned_bookmark_id),
                    )

                conn.execute(
                    """
                    INSERT INTO bookmark_logs (
                        id, bookmark_id, idempotency_key, content, sensitivity,
                        source_entry_id, window_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        log_id,
                        cleaned_bookmark_id,
                        cleaned_idempotency_key,
                        cleaned_log_content,
                        final_sens,
                        cleaned_source_entry_id,
                        cleaned_window_id,
                        now_str,
                    ),
                )

                parent_sens = "dark" if (row["sensitivity"] == "dark" or final_sens == "dark") else "light"
                effective_source_entry_id = (
                    row["source_entry_id"]
                    if row["source_entry_id"] is not None
                    else cleaned_source_entry_id
                )

                conn.execute(
                    """
                    UPDATE bookmarks
                    SET sensitivity = ?,
                        source_entry_id = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        parent_sens,
                        effective_source_entry_id,
                        now_str,
                        cleaned_bookmark_id,
                    ),
                )
                if row["sensitivity"] != "dark" and parent_sens == "dark":
                    conn.execute(
                        "UPDATE bookmark_logs SET sensitivity = 'dark' WHERE bookmark_id = ? AND sensitivity != 'dark'",
                        (cleaned_bookmark_id,),
                    )

                updated_row = conn.execute(
                    "SELECT * FROM bookmarks WHERE id = ?",
                    (cleaned_bookmark_id,),
                ).fetchone()
                log_row = conn.execute("SELECT * FROM bookmark_logs WHERE id = ?", (log_id,)).fetchone()
                assert updated_row is not None and log_row is not None
                logs = self._load_bookmark_logs(
                    conn,
                    bookmark_id=cleaned_bookmark_id,
                    include_dark=(updated_row["sensitivity"] == "dark"),
                )
                serialized = self._serialize_bookmark(
                    updated_row, logs=logs, today_date=today_date, now_dt=now_dt
                )
                appended_log = self._serialize_bookmark_log(log_row)

            return {
                "action": "append_log",
                "deduplicated": False,
                "dedup_reason": None,
                "bookmark": serialized,
                "appended_log": appended_log,
                "log_count": len(logs),
                "inherited_dark": inherited_dark,
                "auto_upgraded": auto_upgraded,
                "matched_terms": matched_terms,
            }

        # action == "close"
        if cleaned_bookmark_id is None:
            raise ValidationError("bookmark_id is required for close", code="missing_bookmark_id")

        with self.db.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM bookmarks WHERE id = ?",
                (cleaned_bookmark_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(
                    f"Bookmark not found: {cleaned_bookmark_id}",
                    code="bookmark_not_found",
                )
            if row["closed_at"] is not None:
                logs = self._load_bookmark_logs(
                    conn,
                    bookmark_id=cleaned_bookmark_id,
                    include_dark=(row["sensitivity"] == "dark"),
                )
                serialized = self._serialize_bookmark(row, logs=logs, today_date=today_date, now_dt=now_dt)
                return {
                    "action": "close",
                    "already_closed": True,
                    "bookmark": serialized,
                }

            conn.execute(
                "UPDATE bookmarks SET closed_at = ?, updated_at = ? WHERE id = ?",
                (now_str, now_str, cleaned_bookmark_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM bookmarks WHERE id = ?",
                (cleaned_bookmark_id,),
            ).fetchone()
            assert updated_row is not None
            logs = self._load_bookmark_logs(
                conn,
                bookmark_id=cleaned_bookmark_id,
                include_dark=(updated_row["sensitivity"] == "dark"),
            )
            serialized = self._serialize_bookmark(
                updated_row, logs=logs, today_date=today_date, now_dt=now_dt
            )

        return {
            "action": "close",
            "already_closed": False,
            "bookmark": serialized,
        }

    def remind(
        self,
        action: str,
        *,
        reminder_id: str | None = None,
        idempotency_key: str | None = None,
        title: str | None = None,
        notes: str | None = None,
        due_at: str | datetime | None = None,
        recurrence: str | None = None,
        recurrence_interval: int | None = None,
        sensitivity: str | None = None,
        source_entry_id: str | None = None,
        snoozed_until: str | datetime | None = None,
        snooze_minutes: int | None = None,
        snooze_hours: int | None = None,
        snooze_days: int | None = None,
        include_dark: bool = False,
        include_completed: bool = False,
        include_deleted: bool = False,
        only_due: bool = False,
        now: str | datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Manage independent todos and scheduled/recurring reminders with strict sensitivity isolation."""
        if action not in _VALID_REMIND_ACTIONS:
            raise ValidationError(
                f"Invalid remind action {action!r}; expected one of {sorted(_VALID_REMIND_ACTIONS)}",
                code="invalid_remind_action",
            )
        self._validate_pagination(limit, offset)
        cleaned_idempotency_key = self._clean_optional_idempotency_key(idempotency_key)

        cleaned_reminder_id: str | None = None
        if reminder_id is not None:
            if not isinstance(reminder_id, str) or not reminder_id.strip():
                raise ValidationError("reminder_id must be a non-empty string", code="invalid_reminder_id")
            cleaned_reminder_id = reminder_id.strip()

        cleaned_source_entry_id: str | None = None
        if source_entry_id is not None:
            if not isinstance(source_entry_id, str) or not source_entry_id.strip():
                raise ValidationError(
                    "source_entry_id must be a non-empty string",
                    code="invalid_source_entry_id",
                )
            cleaned_source_entry_id = source_entry_id.strip()

        now_dt, now_str = self._resolve_now(now)
        date_only_time = f"{self.config.day_cutoff}:00"

        if action == "list":
            clauses = ["1 = 1"]
            if not include_dark:
                clauses.append("sensitivity = 'light'")
            if not include_deleted:
                clauses.append("deleted_at IS NULL")
            if not include_completed:
                clauses.append("completed_at IS NULL")
            where_sql = " AND ".join(clauses)

            with self.db.read_conn() as conn:
                rows = conn.execute(
                    f"""
                    SELECT *
                    FROM reminders
                    WHERE {where_sql}
                    ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC, due_at ASC, id ASC
                    """
                ).fetchall()

            all_items: list[dict[str, Any]] = []
            for r in rows:
                item = self._serialize_reminder(r, now_dt=now_dt)
                if only_due and not item["is_due"]:
                    continue
                all_items.append(item)

            paged = all_items[offset : offset + limit]
            return {
                "action": "list",
                "reminders": paged,
                "total": len(all_items),
                "limit": limit,
                "offset": offset,
            }

        if action == "upsert":
            cleaned_title: str | None = None
            if title is not None:
                if not isinstance(title, str) or not title.strip():
                    raise ValidationError("title must be a non-empty string", code="invalid_title")
                cleaned_title = title.strip()
            if notes is not None and not isinstance(notes, str):
                raise ValidationError("notes must be a string", code="invalid_notes")
            normalized_due_at = (
                self._normalize_date_or_iso(due_at, date_only_time=date_only_time, field_name="due_at")
                if due_at is not None
                else None
            )

            with self.db.write_tx() as conn:
                if cleaned_idempotency_key is not None:
                    existing_idem = conn.execute(
                        "SELECT * FROM reminders WHERE idempotency_key = ?",
                        (cleaned_idempotency_key,),
                    ).fetchone()
                    if existing_idem is not None:
                        effective_req_sens = sensitivity if sensitivity is not None else "light"
                        dark_replay_mismatch = (
                            existing_idem["sensitivity"] == "dark" and effective_req_sens != "dark"
                        )
                        exp_rec, exp_int = self._validate_recurrence(recurrence, recurrence_interval)
                        due_matches = (
                            normalized_due_at == existing_idem["due_at"]
                            if normalized_due_at is not None
                            else (existing_idem["recurrence"] is not None or existing_idem["due_at"] is None)
                        )
                        same_payload = (
                            not dark_replay_mismatch
                            and (cleaned_reminder_id is None or cleaned_reminder_id == existing_idem["id"])
                            and cleaned_title == existing_idem["title"]
                            and notes == existing_idem["notes"]
                            and due_matches
                            and exp_rec == existing_idem["recurrence"]
                            and exp_int == existing_idem["recurrence_interval"]
                            and cleaned_source_entry_id == existing_idem["source_entry_id"]
                            and existing_idem["sensitivity"] == effective_req_sens
                        )
                        if not same_payload:
                            err_details = {"idempotency_key": cleaned_idempotency_key}
                            if not dark_replay_mismatch:
                                err_details["existing_reminder_id"] = existing_idem["id"]
                            raise ConflictError(
                                f"Idempotency key {cleaned_idempotency_key!r} was already used for a different reminder payload.",
                                code="idempotency_conflict",
                                details=err_details,
                            )
                        return {
                            "action": "upsert",
                            "created": False,
                            "deduplicated": True,
                            "dedup_reason": "idempotency_key",
                            "reminder": self._serialize_reminder(existing_idem, now_dt=now_dt),
                            "inherited_dark": False,
                            "auto_upgraded": False,
                            "matched_terms": [],
                        }

                effective_id = cleaned_reminder_id if cleaned_reminder_id is not None else _new_id("rem")
                existing = conn.execute(
                    "SELECT * FROM reminders WHERE id = ?",
                    (effective_id,),
                ).fetchone()

                if existing is None:
                    if cleaned_title is None:
                        raise ValidationError(
                            "title is required when creating a reminder",
                            code="missing_title",
                        )
                    eff_recurrence, eff_interval = self._validate_recurrence(recurrence, recurrence_interval)
                    effective_title = cleaned_title
                    effective_notes = notes
                    effective_due_at = normalized_due_at
                    if eff_recurrence is not None and effective_due_at is None:
                        effective_due_at = now_str

                    final_sens, inherited_dark, auto_upgraded, matched_terms = self._resolve_aux_sensitivity(
                        conn,
                        requested_sensitivity=sensitivity,
                        existing_sensitivity=None,
                        texts_to_scan=[effective_title, effective_notes or ""],
                        source_entry_id=cleaned_source_entry_id,
                        target_type="reminder",
                        target_id=effective_id,
                    )

                    conn.execute(
                        """
                        INSERT INTO reminders (
                            id, idempotency_key, title, notes, due_at, recurrence, recurrence_interval,
                            sensitivity, source_entry_id, completed_at, snoozed_until,
                            deleted_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?)
                        """,
                        (
                            effective_id,
                            cleaned_idempotency_key,
                            effective_title,
                            effective_notes,
                            effective_due_at,
                            eff_recurrence,
                            eff_interval,
                            final_sens,
                            cleaned_source_entry_id,
                            now_str,
                        ),
                    )
                    created = True
                else:
                    if existing["deleted_at"] is not None:
                        raise NotFoundError(
                            f"Reminder has been deleted: {effective_id}",
                            code="reminder_deleted",
                        )
                    effective_title = cleaned_title if cleaned_title is not None else existing["title"]
                    effective_notes = notes if notes is not None else existing["notes"]
                    effective_due_at = (
                        normalized_due_at if due_at is not None else existing["due_at"]
                    )
                    if recurrence is not None:
                        eff_recurrence, eff_interval = self._validate_recurrence(
                            recurrence, recurrence_interval
                        )
                    elif recurrence_interval is not None:
                        eff_recurrence, eff_interval = self._validate_recurrence(
                            existing["recurrence"], recurrence_interval
                        )
                    else:
                        eff_recurrence = existing["recurrence"]
                        eff_interval = existing["recurrence_interval"]

                    if eff_recurrence is not None and effective_due_at is None:
                        effective_due_at = now_str

                    effective_source_entry_id = (
                        existing["source_entry_id"]
                        if existing["source_entry_id"] is not None
                        else cleaned_source_entry_id
                    )
                    effective_idem_key = (
                        existing["idempotency_key"]
                        if existing["idempotency_key"] is not None
                        else cleaned_idempotency_key
                    )
                    final_sens, inherited_dark, auto_upgraded, matched_terms = self._resolve_aux_sensitivity(
                        conn,
                        requested_sensitivity=sensitivity,
                        existing_sensitivity=existing["sensitivity"],
                        texts_to_scan=[effective_title, effective_notes or ""],
                        source_entry_id=cleaned_source_entry_id,
                        target_type="reminder",
                        target_id=effective_id,
                    )

                    conn.execute(
                        """
                        UPDATE reminders
                        SET idempotency_key = ?,
                            title = ?,
                            notes = ?,
                            due_at = ?,
                            recurrence = ?,
                            recurrence_interval = ?,
                            sensitivity = ?,
                            source_entry_id = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            effective_idem_key,
                            effective_title,
                            effective_notes,
                            effective_due_at,
                            eff_recurrence,
                            eff_interval,
                            final_sens,
                            effective_source_entry_id,
                            now_str,
                            effective_id,
                        ),
                    )
                    created = False

                row = conn.execute("SELECT * FROM reminders WHERE id = ?", (effective_id,)).fetchone()
                assert row is not None
                serialized = self._serialize_reminder(row, now_dt=now_dt)

            return {
                "action": "upsert",
                "created": created,
                "deduplicated": False,
                "dedup_reason": None,
                "reminder": serialized,
                "inherited_dark": inherited_dark,
                "auto_upgraded": auto_upgraded,
                "matched_terms": matched_terms,
            }

        if action == "complete":
            if cleaned_reminder_id is None:
                raise ValidationError("reminder_id is required for complete", code="missing_reminder_id")

            with self.db.write_tx() as conn:
                row = conn.execute(
                    "SELECT * FROM reminders WHERE id = ?",
                    (cleaned_reminder_id,),
                ).fetchone()
                if row is None:
                    raise NotFoundError(
                        f"Reminder not found: {cleaned_reminder_id}",
                        code="reminder_not_found",
                    )
                if row["deleted_at"] is not None:
                    raise NotFoundError(
                        f"Reminder has been deleted: {cleaned_reminder_id}",
                        code="reminder_deleted",
                    )

                if row["recurrence"] is None:
                    if row["completed_at"] is not None:
                        raise ConflictError(
                            f"Reminder is already completed: {cleaned_reminder_id}",
                            code="reminder_already_completed",
                        )
                    conn.execute(
                        """
                        UPDATE reminders
                        SET completed_at = ?, snoozed_until = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (now_str, now_str, cleaned_reminder_id),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM reminders WHERE id = ?",
                        (cleaned_reminder_id,),
                    ).fetchone()
                    assert updated_row is not None
                    serialized = self._serialize_reminder(updated_row, now_dt=now_dt)
                    return {
                        "action": "complete",
                        "recurred": False,
                        "completed_at": now_str,
                        "reminder": serialized,
                    }

                prev_due = row["due_at"]
                base_dt = self._parse_reminder_ts(prev_due) if prev_due else now_dt
                interval = int(row["recurrence_interval"]) if row["recurrence_interval"] else 1
                next_due_dt = self._compute_next_recurrence(
                    base_dt=base_dt,
                    now_dt=now_dt,
                    recurrence=row["recurrence"],
                    interval=interval,
                )
                next_due_str = next_due_dt.isoformat(timespec="seconds")

                conn.execute(
                    """
                    UPDATE reminders
                    SET due_at = ?, completed_at = NULL, snoozed_until = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (next_due_str, now_str, cleaned_reminder_id),
                )
                updated_row = conn.execute(
                    "SELECT * FROM reminders WHERE id = ?",
                    (cleaned_reminder_id,),
                ).fetchone()
                assert updated_row is not None
                serialized = self._serialize_reminder(updated_row, now_dt=now_dt)

            return {
                "action": "complete",
                "recurred": True,
                "previous_due_at": prev_due,
                "next_due_at": next_due_str,
                "reminder": serialized,
            }

        if action == "snooze":
            if cleaned_reminder_id is None:
                raise ValidationError("reminder_id is required for snooze", code="missing_reminder_id")

            relative_values = (snooze_minutes, snooze_hours, snooze_days)
            has_relative = any(v is not None for v in relative_values)
            if snoozed_until is not None and has_relative:
                raise ValidationError(
                    "Provide either snoozed_until or relative snooze_minutes/snooze_hours/snooze_days, not both",
                    code="ambiguous_snooze_target",
                )

            if snoozed_until is not None:
                target_iso = self._normalize_date_or_iso(
                    snoozed_until,
                    date_only_time=date_only_time,
                    field_name="snoozed_until",
                )
            elif has_relative:
                for field_name, val in (
                    ("snooze_minutes", snooze_minutes),
                    ("snooze_hours", snooze_hours),
                    ("snooze_days", snooze_days),
                ):
                    if val is not None and (not _is_strict_int(val) or val < 1):
                        raise ValidationError(
                            f"{field_name} must be an integer >= 1",
                            code="invalid_snooze_duration",
                        )
                delta = timedelta(
                    minutes=snooze_minutes or 0,
                    hours=snooze_hours or 0,
                    days=snooze_days or 0,
                )
                target_iso = (now_dt + delta).isoformat(timespec="seconds")
            else:
                raise ValidationError(
                    "snooze requires snoozed_until or at least one positive snooze_minutes/snooze_hours/snooze_days",
                    code="missing_snooze_target",
                )

            with self.db.write_tx() as conn:
                row = conn.execute(
                    "SELECT * FROM reminders WHERE id = ?",
                    (cleaned_reminder_id,),
                ).fetchone()
                if row is None:
                    raise NotFoundError(
                        f"Reminder not found: {cleaned_reminder_id}",
                        code="reminder_not_found",
                    )
                if row["deleted_at"] is not None:
                    raise NotFoundError(
                        f"Reminder has been deleted: {cleaned_reminder_id}",
                        code="reminder_deleted",
                    )
                if row["completed_at"] is not None:
                    raise ConflictError(
                        f"Cannot snooze completed reminder: {cleaned_reminder_id}",
                        code="reminder_already_completed",
                    )
                conn.execute(
                    "UPDATE reminders SET snoozed_until = ?, updated_at = ? WHERE id = ?",
                    (target_iso, now_str, cleaned_reminder_id),
                )
                updated_row = conn.execute(
                    "SELECT * FROM reminders WHERE id = ?",
                    (cleaned_reminder_id,),
                ).fetchone()
                assert updated_row is not None
                serialized = self._serialize_reminder(updated_row, now_dt=now_dt)

            return {
                "action": "snooze",
                "snoozed_until": target_iso,
                "reminder": serialized,
            }

        # action == "delete"
        if cleaned_reminder_id is None:
            raise ValidationError("reminder_id is required for delete", code="missing_reminder_id")

        with self.db.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM reminders WHERE id = ?",
                (cleaned_reminder_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(
                    f"Reminder not found: {cleaned_reminder_id}",
                    code="reminder_not_found",
                )
            if row["deleted_at"] is not None:
                raise ConflictError(
                    f"Reminder is already deleted: {cleaned_reminder_id}",
                    code="reminder_already_deleted",
                )
            conn.execute(
                "UPDATE reminders SET deleted_at = ?, updated_at = ? WHERE id = ?",
                (now_str, now_str, cleaned_reminder_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM reminders WHERE id = ?",
                (cleaned_reminder_id,),
            ).fetchone()
            assert updated_row is not None
            serialized = self._serialize_reminder(updated_row, now_dt=now_dt)

        return {
            "action": "delete",
            "deleted_at": now_str,
            "reminder": serialized,
        }

    def postcard(
        self,
        action: str,
        *,
        postcard_id: str | None = None,
        idempotency_key: str | None = None,
        channel: str | None = None,
        content: str | None = None,
        sensitivity: str | None = None,
        source_entry_id: str | None = None,
        include_dark: bool = False,
        include_archived: bool = False,
        now: str | datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Manage channel-isolated cross-window handoff postcards with history preservation."""
        if action not in _VALID_POSTCARD_ACTIONS:
            raise ValidationError(
                f"Invalid postcard action {action!r}; expected one of {sorted(_VALID_POSTCARD_ACTIONS)}",
                code="invalid_postcard_action",
            )
        self._validate_pagination(limit, offset)
        cleaned_idempotency_key = self._clean_optional_idempotency_key(idempotency_key)

        cleaned_postcard_id: str | None = None
        if postcard_id is not None:
            if not isinstance(postcard_id, str) or not postcard_id.strip():
                raise ValidationError("postcard_id must be a non-empty string", code="invalid_postcard_id")
            cleaned_postcard_id = postcard_id.strip()

        cleaned_source_entry_id: str | None = None
        if source_entry_id is not None:
            if not isinstance(source_entry_id, str) or not source_entry_id.strip():
                raise ValidationError(
                    "source_entry_id must be a non-empty string",
                    code="invalid_source_entry_id",
                )
            cleaned_source_entry_id = source_entry_id.strip()

        _, now_str = self._resolve_now(now)

        if action == "list":
            effective_channel = self._normalize_channel(channel, default=None)
            clauses = ["1 = 1"]
            params: list[Any] = []
            if not include_dark:
                clauses.append("sensitivity = 'light'")
            if not include_archived:
                clauses.append("archived_at IS NULL")
            if effective_channel is not None:
                clauses.append("channel = ?")
                params.append(effective_channel)
            where_sql = " AND ".join(clauses)

            with self.db.read_conn() as conn:
                rows = conn.execute(
                    f"""
                    SELECT *
                    FROM postcards
                    WHERE {where_sql}
                    ORDER BY created_at ASC, id ASC
                    """,
                    params,
                ).fetchall()

            all_items = [self._serialize_postcard(r) for r in rows]
            paged = all_items[offset : offset + limit]
            return {
                "action": "list",
                "postcards": paged,
                "total": len(all_items),
                "limit": limit,
                "offset": offset,
            }

        if action == "write":
            if not isinstance(content, str) or not content.strip():
                raise ValidationError("content must be a non-empty string", code="missing_content")
            effective_channel = self._normalize_channel(channel, default="talk")
            assert effective_channel is not None
            pc_id = _new_id("pc")

            with self.db.write_tx() as conn:
                if cleaned_idempotency_key is not None:
                    existing_idem = conn.execute(
                        "SELECT * FROM postcards WHERE idempotency_key = ?",
                        (cleaned_idempotency_key,),
                    ).fetchone()
                    if existing_idem is not None:
                        effective_req_sens = sensitivity if sensitivity is not None else "light"
                        dark_replay_mismatch = (
                            existing_idem["sensitivity"] == "dark" and effective_req_sens != "dark"
                        )
                        same_payload = (
                            not dark_replay_mismatch
                            and existing_idem["channel"] == effective_channel
                            and existing_idem["content"] == content
                            and existing_idem["source_entry_id"] == cleaned_source_entry_id
                            and existing_idem["sensitivity"] == effective_req_sens
                        )
                        if not same_payload:
                            err_details = {"idempotency_key": cleaned_idempotency_key}
                            if not dark_replay_mismatch:
                                err_details["existing_postcard_id"] = existing_idem["id"]
                            raise ConflictError(
                                f"Idempotency key {cleaned_idempotency_key!r} was already used for a different postcard payload.",
                                code="idempotency_conflict",
                                details=err_details,
                            )
                        return {
                            "action": "write",
                            "deduplicated": True,
                            "dedup_reason": "idempotency_key",
                            "postcard": self._serialize_postcard(existing_idem),
                            "inherited_dark": False,
                            "auto_upgraded": False,
                            "matched_terms": [],
                        }

                final_sens, inherited_dark, auto_upgraded, matched_terms = self._resolve_aux_sensitivity(
                    conn,
                    requested_sensitivity=sensitivity,
                    existing_sensitivity=None,
                    texts_to_scan=[content],
                    source_entry_id=cleaned_source_entry_id,
                    target_type="postcard",
                    target_id=pc_id,
                )
                conn.execute(
                    """
                    INSERT INTO postcards (
                        id, idempotency_key, channel, content, sensitivity,
                        source_entry_id, archived_at, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        pc_id,
                        cleaned_idempotency_key,
                        effective_channel,
                        content,
                        final_sens,
                        cleaned_source_entry_id,
                        now_str,
                    ),
                )
                row = conn.execute("SELECT * FROM postcards WHERE id = ?", (pc_id,)).fetchone()
                assert row is not None
                serialized = self._serialize_postcard(row)

            return {
                "action": "write",
                "deduplicated": False,
                "dedup_reason": None,
                "postcard": serialized,
                "inherited_dark": inherited_dark,
                "auto_upgraded": auto_upgraded,
                "matched_terms": matched_terms,
            }

        # action == "archive"
        if cleaned_postcard_id is None:
            raise ValidationError("postcard_id is required for archive", code="missing_postcard_id")

        with self.db.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM postcards WHERE id = ?",
                (cleaned_postcard_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(
                    f"Postcard not found: {cleaned_postcard_id}",
                    code="postcard_not_found",
                )
            if row["archived_at"] is not None:
                return {
                    "action": "archive",
                    "already_archived": True,
                    "postcard": self._serialize_postcard(row),
                }

            conn.execute(
                "UPDATE postcards SET archived_at = ? WHERE id = ?",
                (now_str, cleaned_postcard_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM postcards WHERE id = ?",
                (cleaned_postcard_id,),
            ).fetchone()
            assert updated_row is not None
            serialized = self._serialize_postcard(updated_row)

        return {
            "action": "archive",
            "already_archived": False,
            "postcard": serialized,
        }
