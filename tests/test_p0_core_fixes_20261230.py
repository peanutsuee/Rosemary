"""Regression tests for 2026-12-30 P0 core backend fixes (P0-1 & P0-5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rosemary.config import RosemaryConfig
from rosemary.providers import EmbeddingProvider, LLMProvider
from rosemary.service import RosemaryService
from rosemary.worker import DerivationWorker


class _DeterministicEmbedder(EmbeddingProvider):
    model_name = "test-embed-v1"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float((idx + 1) % 7 + 1), 0.5, 0.25, 0.125] for idx, _ in enumerate(texts)]


class _RewritingSplitLLM(LLMProvider):
    """Splits a segment into two rewritten chunks with cues, optionally running a hook on first call."""

    def __init__(self, *, on_first_call: Any = None) -> None:
        self.on_first_call = on_first_call
        self.calls = 0

    def split_segment(self, content: str, *, context_hint: str) -> list[str]:
        return [item["content"] for item in self.split_segment_with_cues(content, context_hint=context_hint)]

    def split_segment_with_cues(self, content: str, *, context_hint: str) -> list[dict[str, Any]]:
        self.calls += 1
        if self.calls == 1 and callable(self.on_first_call):
            self.on_first_call()
        return [
            {"content": f"改写切片A：{content[:8]}", "cues": ["自动线索甲"]},
            {"content": f"改写切片B：{content[-8:]}", "cues": ["自动线索乙"]},
        ]

    def judge_conflict(
        self,
        *,
        new_part_content: str,
        existing_part_content: str,
        context_hint: str,
    ) -> dict[str, Any]:
        return {"is_conflict": False, "confidence": 0.0, "reason": "no conflict"}

    def summarize(self, *, period_type: str, period_key: str, track: str, items: list[str]) -> str:
        return " | ".join(items)


def _make_service(
    tmp_path: Path,
    *,
    allow_external_dark_derivation: bool = False,
    embed_provider: EmbeddingProvider | None = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        allow_external_dark_derivation=allow_external_dark_derivation,
        conflict_detection_enabled=False,
    )
    return RosemaryService(cfg, embed_provider=embed_provider)


def test_p0_1_set_resurface_during_inflight_worker_discards_stale_and_preserves_mute(tmp_path: Path) -> None:
    """When set_resurface runs while Worker is mid-LLM-compute:
    1. entries.version increments and is returned;
    2. stale v1 derivation is discarded instead of overwriting allow_resurface;
    3. re-enqueued v2 derivation splits/rewrites raw_fallback into multiple llm_split parts,
       all preserving allow_resurface=0 and reaching derivation_status='ready'.
    """
    svc = _make_service(tmp_path)
    inked = svc.ink(
        "diary",
        segments=[{"seg_id": "seg_1", "content": "一段不想再被主动闪回的长记忆原文内容", "sensitivity": "light"}],
        occurred_start="2026-12-30T10:00:00+08:00",
        server_received_at="2026-12-30T10:00:00+08:00",
        enqueue_summary=False,
    )
    entry_id = inked["entry_id"]
    raw_part_id = inked["part_ids"][0]

    resurface_result: dict[str, Any] = {}

    def _mute_mid_flight() -> None:
        resurface_result.update(
            svc.mend(
                "set_resurface",
                part_id=raw_part_id,
                allow_resurface=False,
                now="2026-12-30T10:01:00+08:00",
            )
        )

    llm = _RewritingSplitLLM(on_first_call=_mute_mid_flight)
    worker = DerivationWorker(svc, llm_provider=llm)

    # First run_once claims v1; mid-flight hook bumps version to 2 and re-enqueues v2.
    first_run = worker.run_once(now="2026-12-30T10:02:00+08:00")
    assert first_run is not None
    assert first_run["outcome"]["action"] == "stale_discarded"
    assert resurface_result["version"] == 2
    assert resurface_result["allow_resurface"] is False

    # Second run_once processes v2 cleanly and produces 2 rewritten llm_split parts, both muted.
    second_run = worker.run_once(now="2026-12-30T10:03:00+08:00")
    assert second_run is not None
    assert second_run["outcome"]["action"] == "derived"
    assert second_run["outcome"]["version"] == 2

    with svc.db.read_conn() as conn:
        ent = conn.execute(
            "SELECT version, allow_resurface, derivation_status FROM entries WHERE id = ?",
            (entry_id,),
        ).fetchone()
        parts = conn.execute(
            "SELECT source, content, allow_resurface FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (entry_id,),
        ).fetchall()

    assert int(ent["version"]) == 2
    assert int(ent["allow_resurface"]) == 0
    assert ent["derivation_status"] == "ready"
    assert len(parts) == 2
    assert all(p["source"] == "llm_split" for p in parts)
    assert all(int(p["allow_resurface"]) == 0 for p in parts)


def test_p0_1_manual_cues_on_raw_fallback_preserved_and_backfill_enqueued(tmp_path: Path) -> None:
    """Manual cues written onto a raw_fallback part before derivation MUST survive LLM split
    and enqueue backfill_embeddings for the newly merged cue vectors.
    """
    embedder = _DeterministicEmbedder()
    svc = _make_service(tmp_path, embed_provider=embedder)
    inked = svc.ink(
        "diary",
        segments=[{"seg_id": "seg_1", "content": "周末和朋友去公园野餐拍了很多照片", "sensitivity": "light"}],
        occurred_start="2026-12-30T11:00:00+08:00",
        server_received_at="2026-12-30T11:00:00+08:00",
        enqueue_summary=False,
    )
    entry_id = inked["entry_id"]
    raw_part_id = inked["part_ids"][0]

    # Simulate dashboard_patch_part writing manual cues onto raw_fallback before Worker runs.
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE parts SET cues_json = ? WHERE id = ?",
            (json.dumps(["手写线索词", "野餐回忆"], ensure_ascii=False), raw_part_id),
        )

    llm = _RewritingSplitLLM()
    worker = DerivationWorker(svc, llm_provider=llm, embed_provider=embedder)
    res = worker.run_once(now="2026-12-30T11:05:00+08:00")
    assert res is not None
    assert res["outcome"]["action"] == "derived"

    with svc.db.read_conn() as conn:
        parts = conn.execute(
            "SELECT id, cues_json FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (entry_id,),
        ).fetchall()
        bf_job = conn.execute(
            "SELECT status FROM jobs WHERE dedup_key = 'backfill_embeddings:all'"
        ).fetchone()

    assert len(parts) == 2
    for p in parts:
        cues = json.loads(p["cues_json"])
        assert "手写线索词" in cues
        assert "野餐回忆" in cues
    assert bf_job is not None and bf_job["status"] == "pending"

    # FTS also indexes the preserved manual cues.
    rec = svc.recall(query="手写线索词", mode="exact", include_dark=False)
    assert len(rec["results"]) >= 1


def test_p0_1_worker_stale_running_safety_net_requeues_instead_of_sticking(tmp_path: Path) -> None:
    """If entries.version changes during compute without a new pending job, Worker resets
    derivation_status='pending' and re-enqueues derive_entry for the actual version.
    """
    svc = _make_service(tmp_path)
    inked = svc.ink(
        "diary",
        segments=[{"seg_id": "seg_1", "content": "测试兜底重入队防止卡死在running状态", "sensitivity": "light"}],
        occurred_start="2026-12-30T12:00:00+08:00",
        server_received_at="2026-12-30T12:00:00+08:00",
        enqueue_summary=False,
    )
    entry_id = inked["entry_id"]

    def _bump_version_only() -> None:
        with svc.db.write_tx() as conn:
            conn.execute("UPDATE entries SET version = version + 1 WHERE id = ?", (entry_id,))

    llm = _RewritingSplitLLM(on_first_call=_bump_version_only)
    worker = DerivationWorker(svc, llm_provider=llm)

    first_run = worker.run_once(now="2026-12-30T12:01:00+08:00")
    assert first_run is not None
    assert first_run["status"] == "requeued"
    assert first_run["outcome"]["requeued"] is True

    second_run = worker.run_once(now="2026-12-30T12:02:00+08:00")
    assert second_run is not None
    assert second_run["outcome"]["action"] == "derived"
    assert second_run["outcome"]["version"] == 2

    with svc.db.read_conn() as conn:
        ent = conn.execute("SELECT derivation_status, version FROM entries WHERE id = ?", (entry_id,)).fetchone()
    assert ent["derivation_status"] == "ready"
    assert int(ent["version"]) == 2


def test_p0_5_topic_upgrade_dark_upgrades_existing_entries_parts_and_purges_external_vectors(tmp_path: Path) -> None:
    """When a light topic upgrades to fixed_sensitivity='dark' under allow_external_dark_derivation=False:
    1. Existing entries get has_dark=1 and raw_segments_json segment sensitivity='dark' (content untouched);
    2. Existing parts (active & trashed) get sensitivity='dark';
    3. External part_embeddings & part_cue_embeddings for all parts in the topic are purged;
    4. Subsequent retry_derivation keeps parts.sensitivity='dark' and creates 0 external vectors.
    """
    embedder = _DeterministicEmbedder()
    svc = _make_service(tmp_path, allow_external_dark_derivation=False, embed_provider=embedder)
    llm = _RewritingSplitLLM()
    worker = DerivationWorker(svc, llm_provider=llm, embed_provider=embedder)

    original_text_1 = "轻主题里的第一条明区记录原文不变"
    original_text_2 = "轻主题里后来被放进回收站的明区记录"

    e1 = svc.ink(
        "topic",
        target_id="topic:project-upgrade",
        title="待升暗主题桶",
        segments=[{"content": original_text_1, "sensitivity": "light"}],
        occurred_start="2026-12-30T13:00:00+08:00",
        server_received_at="2026-12-30T13:00:00+08:00",
        enqueue_summary=False,
    )
    e2 = svc.ink(
        "topic",
        target_id="topic:project-upgrade",
        segments=[{"content": original_text_2, "sensitivity": "light"}],
        occurred_start="2026-12-30T13:05:00+08:00",
        server_received_at="2026-12-30T13:05:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-30T13:10:00+08:00")

    # Soft-delete e2 (soft_delete keeps part_embeddings intact for restore).
    svc.mend(
        "soft_delete",
        entry_id=e2["entry_id"],
        reason="archive draft",
        now="2026-12-30T13:12:00+08:00",
    )

    with svc.db.read_conn() as conn:
        doc_id = e1["doc_id"]
        pre_emb = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings pe JOIN parts p ON p.id = pe.part_id WHERE p.doc_id = ?",
            (doc_id,),
        ).fetchone()[0]
        pre_cue_emb = conn.execute(
            "SELECT COUNT(*) FROM part_cue_embeddings pce JOIN parts p ON p.id = pce.part_id WHERE p.doc_id = ?",
            (doc_id,),
        ).fetchone()[0]
    assert pre_emb > 0
    assert pre_cue_emb > 0

    # Trigger one-way upgrade to dark by inking a dark entry into the same topic.
    e3 = svc.ink(
        "topic",
        target_id="topic:project-upgrade",
        segments=[{"content": "新增暗区片段触发整个主题桶单向升暗", "sensitivity": "dark"}],
        occurred_start="2026-12-30T13:20:00+08:00",
        server_received_at="2026-12-30T13:20:00+08:00",
        enqueue_summary=False,
    )
    assert e3["fixed_sensitivity"] == "dark"

    with svc.db.read_conn() as conn:
        ent1 = conn.execute(
            "SELECT has_dark, version, raw_segments_json FROM entries WHERE id = ?",
            (e1["entry_id"],),
        ).fetchone()
        ent2 = conn.execute(
            "SELECT has_dark, version, raw_segments_json FROM entries WHERE id = ?",
            (e2["entry_id"],),
        ).fetchone()
        all_parts = conn.execute(
            "SELECT id, sensitivity FROM parts WHERE doc_id = ?",
            (doc_id,),
        ).fetchall()
        post_emb = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings pe JOIN parts p ON p.id = pe.part_id WHERE p.doc_id = ?",
            (doc_id,),
        ).fetchone()[0]
        post_cue_emb = conn.execute(
            "SELECT COUNT(*) FROM part_cue_embeddings pce JOIN parts p ON p.id = pce.part_id WHERE p.doc_id = ?",
            (doc_id,),
        ).fetchone()[0]

    assert int(ent1["has_dark"]) == 1
    assert int(ent1["version"]) == 2
    segs1 = json.loads(ent1["raw_segments_json"])
    assert segs1[0]["content"] == original_text_1
    assert segs1[0]["sensitivity"] == "dark"

    assert int(ent2["has_dark"]) == 1
    segs2 = json.loads(ent2["raw_segments_json"])
    assert segs2[0]["content"] == original_text_2
    assert segs2[0]["sensitivity"] == "dark"

    assert len(all_parts) >= 3
    assert all(p["sensitivity"] == "dark" for p in all_parts)
    assert post_emb == 0
    assert post_cue_emb == 0

    # Re-deriving e1 must NOT revert parts.sensitivity to light or create external vectors.
    svc.mend(
        "retry_derivation",
        entry_id=e1["entry_id"],
        include_dark=True,
        now="2026-12-30T13:25:00+08:00",
    )
    worker.drain(now="2026-12-30T13:30:00+08:00")

    with svc.db.read_conn() as conn:
        e1_parts_after = conn.execute(
            "SELECT sensitivity, source FROM parts WHERE entry_id = ?",
            (e1["entry_id"],),
        ).fetchall()
        final_emb = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings pe JOIN parts p ON p.id = pe.part_id WHERE p.doc_id = ?",
            (doc_id,),
        ).fetchone()[0]
    assert len(e1_parts_after) >= 1
    assert all(p["sensitivity"] == "dark" for p in e1_parts_after)
    assert all(p["source"] == "rule_split" for p in e1_parts_after)
    assert final_emb == 0


def test_p0_5_topic_upgrade_via_patch_entry_keeps_trigger_version_consistent_for_worker(tmp_path: Path) -> None:
    """When mend(patch_entry) triggers a topic dark upgrade on a multi-segment entry,
    the triggering entry must not double-bump version so its enqueued derive_entry completes cleanly.
    """
    svc = _make_service(tmp_path, allow_external_dark_derivation=False)
    worker = DerivationWorker(svc)

    sibling = svc.ink(
        "topic",
        target_id="topic:patch-multi",
        title="多段补丁升暗测试",
        segments=[{"content": "同桶另一条明区条目", "sensitivity": "light"}],
        occurred_start="2026-12-30T14:00:00+08:00",
        server_received_at="2026-12-30T14:00:00+08:00",
        enqueue_summary=False,
    )
    target = svc.ink(
        "topic",
        target_id="topic:patch-multi",
        segments=[
            {"seg_id": "seg_a", "content": "第一段普通明区草稿", "sensitivity": "light"},
            {"seg_id": "seg_b", "content": "第二段待替换普通内容", "sensitivity": "light"},
        ],
        occurred_start="2026-12-30T14:05:00+08:00",
        server_received_at="2026-12-30T14:05:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-30T14:10:00+08:00")

    patch_res = svc.mend(
        "patch_entry",
        entry_id=target["entry_id"],
        expected_version=1,
        patches=[{"old_text": "第二段待替换普通内容", "new_text": "包含BDSM安全词设置"}],
        now="2026-12-30T14:15:00+08:00",
    )
    assert patch_res["version"] == 2
    assert patch_res["auto_upgraded_segments"]

    # Draining worker must derive target (v2) to 'ready', NOT discard due to version mismatch.
    worker.drain(now="2026-12-30T14:20:00+08:00")

    with svc.db.read_conn() as conn:
        t_ent = conn.execute(
            "SELECT version, has_dark, derivation_status FROM entries WHERE id = ?",
            (target["entry_id"],),
        ).fetchone()
        s_ent = conn.execute(
            "SELECT version, has_dark FROM entries WHERE id = ?",
            (sibling["entry_id"],),
        ).fetchone()
        all_parts = conn.execute(
            "SELECT sensitivity FROM parts WHERE doc_id = ?",
            (target["doc_id"],),
        ).fetchall()

    assert int(t_ent["version"]) == 2
    assert int(t_ent["has_dark"]) == 1
    assert t_ent["derivation_status"] == "ready"
    assert int(s_ent["version"]) == 2
    assert int(s_ent["has_dark"]) == 1
    assert all(p["sensitivity"] == "dark" for p in all_parts)
