"""SQLite-backed asynchronous derivation & summary worker for Rosemary."""

from __future__ import annotations

import inspect
import json
import logging
import uuid
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from rosemary.conflicts import (
    detect_and_record_conflicts,
    resolve_preserved_supersession,
    snapshot_part_supersessions,
)
from rosemary.providers import (
    EmbeddingProvider,
    LLMProvider,
    normalize_cues,
    pack_vector,
    rule_split_segment,
)
from rosemary.reindex import reindex_missing_embeddings
from rosemary.retrieval import load_light_boot_custom_terms
from rosemary.summaries import (
    MAX_SUMMARY_KEY_POINTS,
    _fetch_day_summary_source,
    generate_day_summary,
    generate_week_summary,
    iso_week_dates,
)
from rosemary.time_utils import compute_diary_date, parse_iso

if TYPE_CHECKING:
    from rosemary.service import RosemaryService

logger = logging.getLogger("rosemary.worker")

DEFAULT_STALE_JOB_TIMEOUT_SECONDS = 900


def _new_part_id() -> str:
    return f"prt_{uuid.uuid4().hex[:16]}"


def _build_part_fts_text(content: str, cues: list[str] | None) -> str:
    if not cues:
        return content
    return "\n".join([content, *cues])


class DerivationWorker:
    """Priority-ordered SQLite job worker with exponential backoff and stale-write protection."""

    def __init__(
        self,
        service: RosemaryService,
        *,
        llm_provider: LLMProvider | None = None,
        embed_provider: EmbeddingProvider | None = None,
        gate_llm_provider: LLMProvider | None = None,
        base_backoff_seconds: float = 10.0,
    ) -> None:
        self.service = service
        self._explicit_llm = llm_provider is not None
        self.llm_provider: LLMProvider | None = (
            llm_provider
            if llm_provider is not None
            else (
                getattr(service, "summary_llm_provider", None)
                or getattr(service, "llm_provider", None)
            )
        )
        if gate_llm_provider is not None:
            self.gate_llm_provider: LLMProvider | None = gate_llm_provider
        elif self._explicit_llm:
            self.gate_llm_provider = llm_provider
        else:
            self.gate_llm_provider = (
                getattr(service, "gate_llm_provider", None)
                or self.llm_provider
            )
        self.embed_provider: EmbeddingProvider | None = (
            embed_provider if embed_provider is not None else getattr(service, "embed_provider", None)
        )
        self.base_backoff_seconds = float(base_backoff_seconds)

    def _claim_next_job(
        self,
        *,
        now_dt: datetime,
        now_str: str,
    ) -> dict[str, Any] | None:
        """Atomically claim the highest-priority due pending job inside BEGIN IMMEDIATE."""
        with self.service.db.write_tx() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM jobs
                WHERE status = 'pending'
                ORDER BY priority ASC, next_run_at ASC, created_at ASC, id ASC
                """
            ).fetchall()

            due_candidates: list[tuple[int, datetime, str, str, Any]] = []
            for row in rows:
                next_dt = parse_iso(row["next_run_at"], default_tz=self.service.config.user_tz)
                if next_dt <= now_dt:
                    due_candidates.append(
                        (int(row["priority"]), next_dt, row["created_at"], row["id"], row)
                    )

            if not due_candidates:
                return None

            due_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            chosen = due_candidates[0][4]
            new_attempts = int(chosen["attempts"]) + 1

            conn.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    attempts = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (new_attempts, now_str, chosen["id"]),
            )

            payload = json.loads(chosen["payload_json"])
            if chosen["job_type"] == "derive_entry":
                entry_id = payload.get("entry_id")
                expected_version = payload.get("expected_version")
                if entry_id and expected_version is not None:
                    conn.execute(
                        """
                        UPDATE entries
                        SET derivation_status = 'running',
                            derivation_attempts = ?,
                            updated_at = ?
                        WHERE id = ? AND version = ? AND deleted_at IS NULL
                        """,
                        (new_attempts, now_str, entry_id, int(expected_version)),
                    )

            return {
                "id": chosen["id"],
                "job_type": chosen["job_type"],
                "dedup_key": chosen["dedup_key"],
                "payload_json": chosen["payload_json"],
                "payload": payload,
                "priority": int(chosen["priority"]),
                "attempts": new_attempts,
                "max_attempts": int(chosen["max_attempts"]),
            }

    def run_once(self, *, now: str | datetime | None = None) -> dict[str, Any] | None:
        """Claim and execute a single due pending job. Returns None if no job is due."""
        now_dt, now_str = self.service._resolve_now(now)
        job = self._claim_next_job(now_dt=now_dt, now_str=now_str)
        if job is None:
            return None

        job_id = job["id"]
        job_type = job["job_type"]
        payload = job["payload"]
        payload_json = job["payload_json"]
        attempts = job["attempts"]
        max_attempts = job["max_attempts"]

        try:
            if job_type == "derive_entry":
                outcome = self._handle_derive_entry(payload=payload, now_str=now_str)
            elif job_type == "refresh_summary":
                outcome = self._handle_refresh_summary(payload=payload, now_str=now_str)
            elif job_type == "backfill_embeddings":
                outcome = self._handle_backfill_embeddings(payload=payload, now_str=now_str)
            else:
                raise ValueError(f"Unknown job_type: {job_type!r}")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            exhausted = attempts >= max_attempts

            with self.service.db.write_tx() as conn:
                if exhausted:
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'failed',
                            last_error = ?,
                            updated_at = ?
                        WHERE id = ? AND status = 'running' AND payload_json = ?
                        """,
                        (err_msg, now_str, job_id, payload_json),
                    )
                    if job_type == "derive_entry":
                        entry_id = payload.get("entry_id")
                        expected_version = payload.get("expected_version")
                        if entry_id and expected_version is not None:
                            conn.execute(
                                """
                                UPDATE entries
                                SET derivation_status = 'failed',
                                    derivation_attempts = ?,
                                    derivation_error = ?,
                                    updated_at = ?
                                WHERE id = ? AND version = ? AND deleted_at IS NULL
                                """,
                                (attempts, err_msg, now_str, entry_id, int(expected_version)),
                            )
                    next_run_str = None
                else:
                    delay_seconds = self.base_backoff_seconds * (2 ** (attempts - 1))
                    next_run_str = (now_dt + timedelta(seconds=delay_seconds)).isoformat(timespec="seconds")
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'pending',
                            next_run_at = ?,
                            last_error = ?,
                            updated_at = ?
                        WHERE id = ? AND status = 'running' AND payload_json = ?
                        """,
                        (next_run_str, err_msg, now_str, job_id, payload_json),
                    )
                    if job_type == "derive_entry":
                        entry_id = payload.get("entry_id")
                        expected_version = payload.get("expected_version")
                        if entry_id and expected_version is not None:
                            conn.execute(
                                """
                                UPDATE entries
                                SET derivation_status = 'pending',
                                    derivation_attempts = ?,
                                    derivation_error = ?,
                                    updated_at = ?
                                WHERE id = ? AND version = ? AND deleted_at IS NULL
                                """,
                                (attempts, err_msg, now_str, entry_id, int(expected_version)),
                            )

            return {
                "job_id": job_id,
                "job_type": job_type,
                "priority": job["priority"],
                "status": "failed" if exhausted else "retry_scheduled",
                "attempts": attempts,
                "max_attempts": max_attempts,
                "error": err_msg,
                "next_run_at": next_run_str,
            }

        if isinstance(outcome, dict) and outcome.get("stale_discarded") and outcome.get("requeued"):
            return {
                "job_id": job_id,
                "job_type": job_type,
                "priority": job["priority"],
                "status": "requeued",
                "attempts": attempts,
                "max_attempts": max_attempts,
                "outcome": outcome,
            }

        if (
            job_type == "backfill_embeddings"
            and isinstance(outcome, dict)
            and int(outcome.get("remaining_missing_parts") or 0) > 0
            and int(outcome.get("indexed_parts") or 0) > 0
        ):
            with self.service.db.write_tx() as conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'pending',
                        attempts = 0,
                        next_run_at = ?,
                        last_error = NULL,
                        updated_at = ?
                    WHERE id = ? AND status = 'running' AND payload_json = ?
                    """,
                    (now_str, now_str, job_id, payload_json),
                )
            return {
                "job_id": job_id,
                "job_type": job_type,
                "priority": job["priority"],
                "status": "requeued",
                "attempts": attempts,
                "max_attempts": max_attempts,
                "outcome": outcome,
            }

        with self.service.db.write_tx() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'done',
                    last_error = NULL,
                    updated_at = ?
                WHERE id = ? AND status = 'running' AND payload_json = ?
                """,
                (now_str, job_id, payload_json),
            )

        return {
            "job_id": job_id,
            "job_type": job_type,
            "priority": job["priority"],
            "status": "done",
            "attempts": attempts,
            "max_attempts": max_attempts,
            "outcome": outcome,
        }

    def recover_stale_running_jobs(
        self,
        *,
        stale_after_seconds: int | None = None,
        now: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Safely recover zombie `running` jobs back to `pending` after timeout (default >= 900s)."""
        timeout = (
            int(stale_after_seconds)
            if stale_after_seconds is not None
            else int(
                getattr(
                    self.service.config,
                    "worker_stale_job_timeout_seconds",
                    DEFAULT_STALE_JOB_TIMEOUT_SECONDS,
                )
            )
        )
        if timeout < 1:
            raise ValueError("stale_after_seconds must be >= 1")

        now_dt, now_str = self.service._resolve_now(now)
        recovered_ids: list[str] = []

        with self.service.db.write_tx() as conn:
            running_rows = conn.execute(
                """
                SELECT id, job_type, payload_json, updated_at
                FROM jobs
                WHERE status = 'running'
                ORDER BY updated_at ASC, id ASC
                """
            ).fetchall()

            for row in running_rows:
                updated_dt = parse_iso(row["updated_at"], default_tz=self.service.config.user_tz)
                elapsed_seconds = (now_dt - updated_dt).total_seconds()
                if elapsed_seconds < timeout:
                    continue

                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'pending',
                        next_run_at = ?,
                        last_error = ?,
                        updated_at = ?
                    WHERE id = ? AND status = 'running'
                    """,
                    (
                        now_str,
                        f"Recovered stale running job after {int(elapsed_seconds)}s timeout",
                        now_str,
                        row["id"],
                    ),
                )
                if row["job_type"] == "derive_entry":
                    try:
                        payload = json.loads(row["payload_json"])
                    except (TypeError, ValueError):
                        payload = {}
                    entry_id = payload.get("entry_id")
                    expected_version = payload.get("expected_version")
                    if entry_id and expected_version is not None:
                        conn.execute(
                            """
                            UPDATE entries
                            SET derivation_status = 'pending',
                                updated_at = ?
                            WHERE id = ? AND version = ? AND derivation_status = 'running' AND deleted_at IS NULL
                            """,
                            (now_str, entry_id, int(expected_version)),
                        )
                recovered_ids.append(str(row["id"]))

        if recovered_ids:
            logger.warning(
                "Recovered %d stale running job(s) back to pending (timeout=%ds): %s",
                len(recovered_ids),
                timeout,
                recovered_ids,
            )

        return {
            "recovered_count": len(recovered_ids),
            "recovered_job_ids": recovered_ids,
            "stale_after_seconds": timeout,
            "checked_at": now_str,
        }

    def drain(
        self,
        *,
        max_jobs: int = 100,
        now: str | datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Process up to `max_jobs` due pending jobs in priority order."""
        results: list[dict[str, Any]] = []
        for _ in range(max_jobs):
            item = self.run_once(now=now)
            if item is None:
                break
            results.append(item)
        return results

    def _handle_derive_entry(
        self,
        *,
        payload: dict[str, Any],
        now_str: str,
    ) -> dict[str, Any]:
        entry_id = payload["entry_id"]
        expected_version = int(payload["expected_version"])

        with self.service.db.read_conn() as conn:
            load_light_boot_custom_terms(conn, self.service.tokenizer)
            entry = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
            if entry is None or entry["deleted_at"] is not None:
                return {"action": "stale_discarded", "reason": "entry_missing_or_deleted", "entry_id": entry_id}
            if int(entry["version"]) != expected_version:
                return {
                    "action": "stale_discarded",
                    "reason": "version_mismatch_before_compute",
                    "entry_id": entry_id,
                    "expected_version": expected_version,
                    "actual_version": int(entry["version"]),
                }
            doc = conn.execute("SELECT * FROM documents WHERE id = ?", (entry["doc_id"],)).fetchone()
            if doc is None or doc["deleted_at"] is not None:
                return {"action": "stale_discarded", "reason": "doc_missing_or_deleted", "entry_id": entry_id}

        segments = json.loads(entry["raw_segments_json"])
        expected_sha256 = str(entry["content_sha256"] or "")
        context_hint = f"{doc['slug']} ({entry['occurred_start']})"
        entry_allow_resurface = bool(entry["allow_resurface"])

        allow_ext_dark = bool(self.service.config.allow_external_dark_derivation)
        doc_is_dark = doc["fixed_sensitivity"] == "dark"

        # Compute derived parts OUTSIDE the SQLite write lock.
        derived_specs: list[dict[str, Any]] = []
        for seg in segments:
            sensitivity = seg["sensitivity"]
            is_dark_effective = sensitivity == "dark" or doc_is_dark
            is_verbatim = bool(seg.get("verbatim", False))
            is_playful = bool(seg.get("playful", False))
            keep_longer = bool(seg.get("keep_longer", False))
            if "allow_resurface" in seg:
                allow_resurface = bool(seg["allow_resurface"])
            else:
                allow_resurface = entry_allow_resurface
            seg_id = seg["seg_id"]
            raw_content = str(seg["content"])

            if is_verbatim:
                # Verbatim segments ALWAYS bypass the LLM completely.
                derived_specs.append(
                    {
                        "seg_id": seg_id,
                        "source": "verbatim_bypass",
                        "content": raw_content,
                        "sensitivity": sensitivity,
                        "is_verbatim": 1,
                        "is_playful": int(is_playful),
                        "keep_longer": int(keep_longer),
                        "allow_resurface": int(allow_resurface),
                        "cues": [],
                    }
                )
            else:
                structured_pieces: list[dict[str, Any]] = []
                if is_dark_effective and not allow_ext_dark:
                    cleaned_pieces = rule_split_segment(raw_content, context_hint=context_hint) or [raw_content.strip()]
                    structured_pieces = [{"content": piece, "cues": []} for piece in cleaned_pieces]
                    source = "rule_split"
                elif self.llm_provider is not None:
                    if hasattr(self.llm_provider, "split_segment_with_cues"):
                        raw_items = self.llm_provider.split_segment_with_cues(
                            raw_content,
                            context_hint=context_hint,
                        )
                        for item in raw_items:
                            if isinstance(item, dict):
                                piece_text = str(item.get("content") or "").strip()
                                if piece_text:
                                    structured_pieces.append(
                                        {
                                            "content": piece_text,
                                            "cues": normalize_cues(item.get("cues")),
                                        }
                                    )
                            elif isinstance(item, str) and item.strip():
                                structured_pieces.append({"content": item.strip(), "cues": []})
                    else:
                        pieces = self.llm_provider.split_segment(raw_content, context_hint=context_hint)
                        structured_pieces = [
                            {"content": str(p).strip(), "cues": []}
                            for p in pieces
                            if isinstance(p, str) and p.strip()
                        ]
                    if not structured_pieces:
                        structured_pieces = [{"content": raw_content.strip(), "cues": []}]
                    source = "llm_split"
                else:
                    cleaned_pieces = rule_split_segment(raw_content, context_hint=context_hint) or [raw_content.strip()]
                    structured_pieces = [{"content": piece, "cues": []} for piece in cleaned_pieces]
                    source = "rule_split"

                for item in structured_pieces:
                    derived_specs.append(
                        {
                            "seg_id": seg_id,
                            "source": source,
                            "content": item["content"],
                            # Strictly inherit original sensitivity (read-only derivation).
                            "sensitivity": sensitivity,
                            "is_verbatim": 0,
                            "is_playful": int(is_playful),
                            "keep_longer": int(keep_longer),
                            "allow_resurface": int(allow_resurface),
                            "cues": item["cues"],
                        }
                    )

        # Compute embeddings outside the write lock if an embedding provider is configured.
        # When allow_external_dark_derivation is False, never send dark parts or cues to external embeddings.
        vectors_by_index: dict[int, list[float]] = {}
        cue_vectors_by_key: dict[tuple[int, int], list[float]] = {}
        embed_model_name: str | None = None
        if (
            derived_specs
            and self.embed_provider is not None
            and getattr(self.embed_provider, "model_name", "").strip()
        ):
            eligible_indices = [
                idx
                for idx, spec in enumerate(derived_specs)
                if allow_ext_dark or (spec["sensitivity"] == "light" and not doc_is_dark)
            ]
            if eligible_indices:
                embed_model_name = self.embed_provider.model_name.strip()
                embedded_vectors = self.embed_provider.embed_texts(
                    [derived_specs[idx]["content"] for idx in eligible_indices]
                )
                if len(embedded_vectors) != len(eligible_indices):
                    raise ValueError(
                        f"Embedding provider returned {len(embedded_vectors)} vectors for {len(eligible_indices)} parts"
                    )
                for idx, vec in zip(eligible_indices, embedded_vectors):
                    vectors_by_index[idx] = vec

                cue_jobs: list[tuple[int, int, str]] = []
                for idx in eligible_indices:
                    for cue_idx, cue_text in enumerate(derived_specs[idx]["cues"]):
                        cue_jobs.append((idx, cue_idx, cue_text))
                if cue_jobs:
                    cue_vecs = self.embed_provider.embed_texts([c[2] for c in cue_jobs])
                    if len(cue_vecs) != len(cue_jobs):
                        raise ValueError(
                            f"Embedding provider returned {len(cue_vecs)} cue vectors for {len(cue_jobs)} cues"
                        )
                    for (part_idx, cue_idx, _), vec in zip(cue_jobs, cue_vecs):
                        cue_vectors_by_key[(part_idx, cue_idx)] = vec

        # Stale Write Guard inside BEGIN IMMEDIATE: verify (version, content_sha256) & deleted_at before committing!
        with self.service.db.write_tx() as conn:
            current = conn.execute(
                "SELECT version, content_sha256, derivation_status, deleted_at FROM entries WHERE id = ?",
                (entry_id,),
            ).fetchone()
            if current is None or current["deleted_at"] is not None:
                return {
                    "action": "stale_discarded",
                    "reason": "version_changed_during_compute",
                    "entry_id": entry_id,
                    "expected_version": expected_version,
                    "actual_version": int(current["version"]) if current is not None else None,
                }
            actual_version = int(current["version"])
            actual_sha256 = str(current["content_sha256"] or "")
            if actual_version != expected_version or actual_sha256 != expected_sha256:
                requeued = False
                if str(current["derivation_status"]) == "running":
                    dedup_key = f"derive_entry:{entry_id}"
                    existing_job = conn.execute(
                        "SELECT status, payload_json FROM jobs WHERE dedup_key = ?",
                        (dedup_key,),
                    ).fetchone()
                    has_pending_for_actual = False
                    if existing_job is not None and str(existing_job["status"]) == "pending":
                        try:
                            ex_payload = json.loads(existing_job["payload_json"])
                            has_pending_for_actual = int(ex_payload.get("expected_version", -1)) == actual_version
                        except (TypeError, ValueError):
                            has_pending_for_actual = False
                    if not has_pending_for_actual:
                        conn.execute(
                            """
                            UPDATE entries
                            SET derivation_status   = 'pending',
                                derivation_attempts = 0,
                                updated_at          = ?
                            WHERE id = ? AND version = ? AND deleted_at IS NULL
                            """,
                            (now_str, entry_id, actual_version),
                        )
                        self.service._enqueue_job(
                            conn,
                            job_type="derive_entry",
                            dedup_key=dedup_key,
                            payload={"entry_id": entry_id, "expected_version": actual_version},
                            priority=10,
                            now_str=now_str,
                        )
                        requeued = True
                return {
                    "action": "stale_discarded",
                    "stale_discarded": True,
                    "requeued": requeued,
                    "reason": "version_changed_during_compute",
                    "entry_id": entry_id,
                    "expected_version": expected_version,
                    "actual_version": actual_version,
                }

            current_doc = conn.execute(
                "SELECT deleted_at, fixed_sensitivity, diary_date FROM documents WHERE id = ?",
                (entry["doc_id"],),
            ).fetchone()
            if current_doc is None or current_doc["deleted_at"] is not None:
                return {
                    "action": "stale_discarded",
                    "reason": "doc_deleted_during_compute",
                    "entry_id": entry_id,
                    "expected_version": expected_version,
                }
            if not allow_ext_dark and current_doc["fixed_sensitivity"] == "dark":
                vectors_by_index.clear()
                cue_vectors_by_key.clear()

            by_seg_content, uniform_by_seg = snapshot_part_supersessions(conn, entry_id)

            resurface_by_seg_content: dict[tuple[str, str], int] = {}
            resurface_values_by_seg: dict[str, set[int]] = {}
            cues_by_seg_content: dict[tuple[str, str], list[str]] = {}
            raw_fallback_cues_by_seg: dict[str, list[str]] = {}
            for prev_row in conn.execute(
                """
                SELECT seg_id, source, content, allow_resurface, cues_json
                FROM parts
                WHERE entry_id = ?
                ORDER BY part_index ASC, id ASC
                """,
                (entry_id,),
            ).fetchall():
                prev_sid = str(prev_row["seg_id"])
                prev_content = str(prev_row["content"]).strip()
                prev_allow = int(prev_row["allow_resurface"])
                prev_key = (prev_sid, prev_content)
                resurface_by_seg_content[prev_key] = prev_allow
                resurface_values_by_seg.setdefault(prev_sid, set()).add(prev_allow)
                raw_cues_json = prev_row["cues_json"]
                if raw_cues_json:
                    try:
                        parsed_cues = normalize_cues(json.loads(raw_cues_json))
                    except (TypeError, ValueError):
                        parsed_cues = []
                    if parsed_cues:
                        cues_by_seg_content.setdefault(prev_key, []).extend(parsed_cues)
                        if str(prev_row["source"]) == "raw_fallback":
                            raw_fallback_cues_by_seg.setdefault(prev_sid, []).extend(parsed_cues)

            uniform_resurface_by_seg: dict[str, int] = {
                sid: next(iter(vals))
                for sid, vals in resurface_values_by_seg.items()
                if len(vals) == 1
            }

            old_part_ids = [
                r["id"]
                for r in conn.execute("SELECT id FROM parts WHERE entry_id = ?", (entry_id,)).fetchall()
            ]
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

            new_part_ids: list[str] = []
            need_cue_backfill = False
            has_embed_provider = (
                self.embed_provider is not None
                and bool(getattr(self.embed_provider, "model_name", "").strip())
            )
            for part_index, spec in enumerate(derived_specs):
                part_id = _new_part_id()
                sup_at, sup_by, sup_reason = resolve_preserved_supersession(
                    seg_id=spec["seg_id"],
                    content=spec["content"],
                    by_seg_content=by_seg_content,
                    uniform_by_seg=uniform_by_seg,
                )
                spec_sid = str(spec["seg_id"])
                spec_key = (spec_sid, str(spec["content"]).strip())
                if spec_key in resurface_by_seg_content:
                    part_allow_resurface = resurface_by_seg_content[spec_key]
                elif uniform_resurface_by_seg.get(spec_sid) == 0:
                    part_allow_resurface = 0
                else:
                    part_allow_resurface = spec["allow_resurface"]

                orig_cues = list(spec["cues"])
                orig_cue_vec_by_text: dict[str, list[float]] = {}
                for orig_idx, orig_text in enumerate(orig_cues):
                    vec = cue_vectors_by_key.get((part_index, orig_idx))
                    if vec is not None:
                        orig_cue_vec_by_text[orig_text] = vec

                preserved_cues: list[str] = []
                if spec_key in cues_by_seg_content:
                    preserved_cues.extend(cues_by_seg_content[spec_key])
                if spec_sid in raw_fallback_cues_by_seg:
                    preserved_cues.extend(raw_fallback_cues_by_seg[spec_sid])
                cues = normalize_cues(preserved_cues + orig_cues) if preserved_cues else orig_cues
                cues_json = json.dumps(cues, ensure_ascii=False) if cues else None
                conn.execute(
                    """
                    INSERT INTO parts (
                        id, entry_id, doc_id, seg_id, part_index, source, content,
                        sensitivity, is_verbatim, is_playful, keep_longer,
                        allow_resurface, cues_json,
                        superseded_at, superseded_by_part_id, supersede_reason,
                        deleted_at, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        part_id,
                        entry_id,
                        entry["doc_id"],
                        spec["seg_id"],
                        part_index,
                        spec["source"],
                        spec["content"],
                        spec["sensitivity"],
                        spec["is_verbatim"],
                        spec["is_playful"],
                        spec["keep_longer"],
                        part_allow_resurface,
                        cues_json,
                        sup_at,
                        sup_by,
                        sup_reason,
                        now_str,
                    ),
                )
                tokens = self.service.build_part_fts_tokens(
                    spec["content"],
                    cues=cues,
                    diary_date=current_doc["diary_date"],
                    occurred_start=entry["occurred_start"],
                )
                conn.execute(
                    "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
                    (part_id, tokens),
                )
                if embed_model_name is not None and part_index in vectors_by_index:
                    vec = vectors_by_index[part_index]
                    conn.execute(
                        """
                        INSERT INTO part_embeddings (part_id, model_name, dim, vector)
                        VALUES (?, ?, ?, ?)
                        """,
                        (part_id, embed_model_name, len(vec), pack_vector(vec)),
                    )
                if cues:
                    part_embed_allowed = allow_ext_dark or (
                        spec["sensitivity"] == "light" and current_doc["fixed_sensitivity"] != "dark"
                    )
                    for cue_idx, cue_text in enumerate(cues):
                        c_vec = orig_cue_vec_by_text.get(cue_text) if embed_model_name is not None else None
                        if c_vec is not None and embed_model_name is not None:
                            conn.execute(
                                """
                                INSERT INTO part_cue_embeddings (part_id, cue_index, model_name, dim, vector)
                                VALUES (?, ?, ?, ?, ?)
                                """,
                                (part_id, cue_idx, embed_model_name, len(c_vec), pack_vector(c_vec)),
                            )
                        elif has_embed_provider and part_embed_allowed:
                            need_cue_backfill = True
                new_part_ids.append(part_id)

            if need_cue_backfill:
                existing_bf = conn.execute(
                    "SELECT status FROM jobs WHERE dedup_key = ?",
                    ("backfill_embeddings:all",),
                ).fetchone()
                if existing_bf is None or str(existing_bf["status"]) not in ("pending", "running"):
                    self.service._enqueue_job(
                        conn,
                        job_type="backfill_embeddings",
                        dedup_key="backfill_embeddings:all",
                        payload={"batch_size": 32, "max_parts_per_job": 128},
                        priority=0,
                        now_str=now_str,
                    )

            conn.execute(
                """
                UPDATE entries
                SET derivation_status = 'ready',
                    derivation_error = NULL,
                    updated_at = ?
                WHERE id = ? AND version = ?
                """,
                (now_str, entry_id, expected_version),
            )

        conflicts_detected = 0
        conflict_error: str | None = None
        if (
            bool(getattr(self.service.config, "conflict_detection_enabled", True))
            and not bool(payload.get("skip_conflict_check", False))
            and doc["doc_type"] != "boot"
            and new_part_ids
        ):
            try:
                configured_embed_model = (
                    self.embed_provider.model_name.strip()
                    if (
                        self.embed_provider is not None
                        and getattr(self.embed_provider, "model_name", "").strip()
                    )
                    else None
                )
                conflict_kwargs: dict[str, Any] = {
                    "tokenizer": self.service.tokenizer,
                    "entry_id": entry_id,
                    "new_part_ids": new_part_ids,
                    "llm_provider": self.gate_llm_provider,
                    "allow_external_dark_derivation": allow_ext_dark,
                    "now_str": now_str,
                }
                sig_params = inspect.signature(detect_and_record_conflicts).parameters
                optional_map: dict[str, Any] = {
                    "config": self.service.config,
                    "embed_provider": self.embed_provider,
                    "embed_model_name": embed_model_name or configured_embed_model,
                    "conflict_min_similarity": getattr(self.service.config, "conflict_min_similarity", 0.68),
                    "min_similarity": getattr(self.service.config, "conflict_min_similarity", 0.68),
                    "conflict_detection_enabled": bool(
                        getattr(self.service.config, "conflict_detection_enabled", True)
                    ),
                }
                for key, val in optional_map.items():
                    if key in sig_params:
                        conflict_kwargs[key] = val

                created_conflicts = detect_and_record_conflicts(
                    self.service.db,
                    **conflict_kwargs,
                )
                conflicts_detected = len(created_conflicts)
            except Exception as exc:
                conflict_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Conflict detection failed for entry %s (derivation remains ready): %s",
                    entry_id,
                    conflict_error,
                )

        result: dict[str, Any] = {
            "action": "derived",
            "entry_id": entry_id,
            "version": expected_version,
            "part_ids": new_part_ids,
            "part_count": len(new_part_ids),
            "embedded_model": embed_model_name,
            "conflicts_detected": conflicts_detected,
        }
        if conflict_error is not None:
            result["conflict_error"] = conflict_error
        return result

    def _handle_backfill_embeddings(
        self,
        *,
        payload: dict[str, Any],
        now_str: str,
    ) -> dict[str, Any]:
        _ = now_str
        model_name = (
            getattr(self.embed_provider, "model_name", None)
            if self.embed_provider is not None
            else None
        )
        if self.embed_provider is None or not isinstance(model_name, str) or not model_name.strip():
            return {"skipped": True, "reason": "no_embed_provider"}

        batch_size = int(payload.get("batch_size") or 32)
        max_parts = int(payload.get("max_parts_per_job") or 128)
        return reindex_missing_embeddings(
            self.service,
            self.embed_provider,
            batch_size=batch_size,
            max_parts=max_parts,
        )

    def _handle_refresh_summary(
        self,
        *,
        payload: dict[str, Any],
        now_str: str,
    ) -> dict[str, Any]:
        granularity = payload["granularity"]
        period_key = payload["period_key"]
        track = payload["track"]
        today_str = compute_diary_date(now_str, self.service.config.user_tz, self.service.config.day_cutoff)
        today_date = date.fromisoformat(today_str)

        allow_ext_dark = bool(self.service.config.allow_external_dark_derivation)

        if granularity == "day":
            target_status = "draft" if period_key >= today_str else "sealed"
            if target_status == "sealed":
                with self.service.db.read_conn() as conn:
                    existing_sum = conn.execute(
                        """
                        SELECT status, source_hash
                        FROM summaries
                        WHERE granularity = 'day' AND period_key = ? AND track = ?
                        """,
                        (period_key, track),
                    ).fetchone()
                    if (
                        existing_sum is not None
                        and existing_sum["status"] == "sealed"
                        and existing_sum["source_hash"]
                    ):
                        _, _, _, _, current_hash = _fetch_day_summary_source(
                            conn,
                            day_str=period_key,
                            track=track,
                        )
                        if current_hash == existing_sum["source_hash"]:
                            return {
                                "granularity": "day",
                                "period_key": period_key,
                                "track": track,
                                "status": "sealed",
                                "skipped": True,
                                "reason": "already_sealed_fresh",
                            }
            return generate_day_summary(
                self.service.db,
                diary_date=period_key,
                track=track,
                llm_provider=self.llm_provider,
                now_str=now_str,
                status=target_status,
                user_tz=self.service.config.user_tz,
                allow_external_dark_derivation=allow_ext_dark,
            )
        if granularity == "week":
            return generate_week_summary(
                self.service.db,
                week_key=period_key,
                track=track,
                llm_provider=self.llm_provider,
                now_str=now_str,
                current_business_date=today_date,
                auto_seal_days=True,
                user_tz=self.service.config.user_tz,
                allow_external_dark_derivation=allow_ext_dark,
            )
        raise ValueError(f"Unsupported summary granularity: {granularity!r}")


    def prune_stale_old_empty_summary_jobs(
        self,
        *,
        older_than_days: int = 35,
        now: str | datetime | None = None,
    ) -> dict[str, int]:
        """Remove empty-shell dirty summaries & pending refresh_summary jobs older than `older_than_days`,
        and promote any pending `backfill_embeddings` jobs to top priority (0)."""
        _, now_str = self.service._resolve_now(now)
        today_str = compute_diary_date(now_str, self.service.config.user_tz, self.service.config.day_cutoff)
        today_date = date.fromisoformat(today_str)
        cutoff_date = today_date - timedelta(days=max(int(older_than_days), 1))
        cutoff_str = cutoff_date.isoformat()

        removed_summaries = 0
        removed_jobs = 0
        promoted_backfill = 0

        def _is_older_period(granularity: str, period_key: str) -> bool:
            if granularity == "day":
                return period_key < cutoff_str
            if granularity == "week":
                try:
                    wk_days = iso_week_dates(period_key)
                except Exception:
                    return False
                return wk_days[-1] < cutoff_date
            return False

        with self.service.db.write_tx() as conn:
            empty_dirty_rows = conn.execute(
                """
                SELECT id, granularity, period_key, track
                FROM summaries
                WHERE status = 'dirty'
                  AND fine_text IS NULL
                  AND coarse_text IS NULL
                  AND source_hash IS NULL
                """
            ).fetchall()
            for r in empty_dirty_rows:
                gran = str(r["granularity"])
                pkey = str(r["period_key"])
                track = str(r["track"])
                if not _is_older_period(gran, pkey):
                    continue
                conn.execute("DELETE FROM summaries WHERE id = ?", (r["id"],))
                removed_summaries += 1
                dedup_key = f"refresh_summary:{gran}:{pkey}:{track}"
                cur = conn.execute(
                    "DELETE FROM jobs WHERE dedup_key = ? AND status = 'pending'",
                    (dedup_key,),
                )
                removed_jobs += int(cur.rowcount)

            # Also prune orphaned old pending refresh_summary jobs whose summary row does not exist
            pending_sum_jobs = conn.execute(
                """
                SELECT id, payload_json
                FROM jobs
                WHERE job_type = 'refresh_summary'
                  AND status = 'pending'
                """
            ).fetchall()
            for j in pending_sum_jobs:
                try:
                    payload = json.loads(j["payload_json"])
                except (TypeError, ValueError):
                    continue
                gran = str(payload.get("granularity") or "")
                pkey = str(payload.get("period_key") or "")
                track = str(payload.get("track") or "")
                if not gran or not pkey or not track or not _is_older_period(gran, pkey):
                    continue
                exists = conn.execute(
                    """
                    SELECT 1 FROM summaries
                    WHERE granularity = ? AND period_key = ? AND track = ?
                    """,
                    (gran, pkey, track),
                ).fetchone()
                if exists is None:
                    conn.execute("DELETE FROM jobs WHERE id = ?", (j["id"],))
                    removed_jobs += 1

            # Ensure any pending backfill_embeddings job runs ahead of bulk summary/reslice jobs
            cur_bf = conn.execute(
                """
                UPDATE jobs
                SET priority = 0, next_run_at = ?, updated_at = ?
                WHERE job_type = 'backfill_embeddings'
                  AND status = 'pending'
                  AND priority > 0
                """,
                (now_str, now_str),
            )
            promoted_backfill = int(cur_bf.rowcount)

        return {
            "removed_summaries": removed_summaries,
            "removed_jobs": removed_jobs,
            "promoted_backfill": promoted_backfill,
        }

    def requeue_bloated_recent_week_summaries(
        self,
        *,
        older_than_days: int = 35,
        now: str | datetime | None = None,
    ) -> dict[str, int]:
        """Requeue sealed recent weekly summaries whose key_points exceeded MAX_SUMMARY_KEY_POINTS."""
        _, now_str = self.service._resolve_now(now)
        today_str = compute_diary_date(now_str, self.service.config.user_tz, self.service.config.day_cutoff)
        today_date = date.fromisoformat(today_str)
        cutoff_date = today_date - timedelta(days=max(int(older_than_days), 1))

        requeued_weeks = 0
        with self.service.db.write_tx() as conn:
            rows = conn.execute(
                """
                SELECT id, period_key, track, key_points_json
                FROM summaries
                WHERE granularity = 'week'
                  AND status = 'sealed'
                  AND key_points_json IS NOT NULL
                """
            ).fetchall()
            for r in rows:
                wk = str(r["period_key"])
                tr = str(r["track"])
                try:
                    wk_days = iso_week_dates(wk)
                    kps = json.loads(r["key_points_json"])
                except Exception:
                    continue
                if not isinstance(kps, list) or len(kps) <= MAX_SUMMARY_KEY_POINTS:
                    continue
                if wk_days[-1] < cutoff_date or wk_days[-1] >= today_date:
                    continue
                conn.execute(
                    "UPDATE summaries SET status = 'dirty', updated_at = ? WHERE id = ?",
                    (now_str, r["id"]),
                )
                self.service._enqueue_job(
                    conn,
                    job_type="refresh_summary",
                    dedup_key=f"refresh_summary:week:{wk}:{tr}",
                    payload={"granularity": "week", "period_key": wk, "track": tr},
                    priority=1,
                    now_str=now_str,
                )
                requeued_weeks += 1

        return {"requeued_weeks": requeued_weeks}


def recover_stale_running_jobs(
    service: RosemaryService,
    *,
    stale_after_seconds: int | None = None,
    now: str | datetime | None = None,
) -> dict[str, Any]:
    """Convenience helper to recover zombie `running` jobs back to `pending`."""
    return DerivationWorker(service).recover_stale_running_jobs(
        stale_after_seconds=stale_after_seconds,
        now=now,
    )
