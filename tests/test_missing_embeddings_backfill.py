"""Tests for incremental missing-embeddings counting, backfill reindexing, worker job, and HTTP error diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rosemary.config import RosemaryConfig
from rosemary.providers import OpenAICompatibleEmbeddingProvider, OpenAICompatibleLLMProvider
from rosemary.reindex import count_missing_embeddings, reindex_missing_embeddings
from rosemary.service import RosemaryService
from rosemary.worker import DerivationWorker


class RecordingEmbedProvider:
    """Deterministic local EmbeddingProvider that records every embed_texts call."""

    def __init__(self, model_name: str, *, dim: int = 4) -> None:
        self.model_name = model_name
        self.dim = dim
        self.calls: list[list[str]] = []

    @property
    def all_embedded_texts(self) -> list[str]:
        return [text for call in self.calls for text in call]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            base = float((len(text) % 7) + 1) / 10.0
            vectors.append([base, 0.25, float(idx + 1) / 10.0, 0.5][: self.dim])
        return vectors


def _make_service(tmp_path: Path, **cfg_overrides: Any) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        **cfg_overrides,
    )
    return RosemaryService(cfg)


def _enqueue_backfill_job(
    svc: RosemaryService,
    *,
    payload: dict[str, Any],
    now_str: str = "2026-12-28T10:00:00+08:00",
    dedup_key: str = "backfill_embeddings:all",
    priority: int = 8,
) -> str:
    job_id = "job_backfill_test_1"
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                id, job_type, dedup_key, payload_json, priority,
                status, attempts, max_attempts, next_run_at, last_error, created_at, updated_at
            )
            VALUES (?, 'backfill_embeddings', ?, ?, ?, 'pending', 0, 3, ?, NULL, ?, ?)
            """,
            (job_id, dedup_key, json.dumps(payload, ensure_ascii=False), priority, now_str, now_str, now_str),
        )
    return job_id


# ---------------------------------------------------------------------------
# 1. count_missing_embeddings: unconfigured + light/dark isolation
# ---------------------------------------------------------------------------


def test_count_missing_embeddings_unconfigured_provider(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    svc.embed_provider = None
    assert count_missing_embeddings(svc, include_dark=False) == {
        "configured": False,
        "model_name": None,
        "total_parts": 0,
        "indexed_parts": 0,
        "missing_parts": 0,
    }

    svc.embed_provider = RecordingEmbedProvider("   ")
    assert count_missing_embeddings(svc, include_dark=True) == {
        "configured": False,
        "model_name": None,
        "total_parts": 0,
        "indexed_parts": 0,
        "missing_parts": 0,
    }


def test_count_missing_embeddings_light_dark_isolation(tmp_path: Path) -> None:
    # A. allow_external_dark_derivation=False -> dark parts excluded even when include_dark=True
    svc = _make_service(tmp_path, allow_external_dark_derivation=False)
    provider = RecordingEmbedProvider("embed-v1")
    svc.embed_provider = provider

    svc.ink(
        target_type="diary",
        segments=[
            {"content": "白天去公园散步，阳光很好。", "sensitivity": "light"},
            {"content": "DARK_SECRET_DIARY_PART", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-20T10:00:00+08:00",
        server_received_at="2026-12-20T10:00:00+08:00",
    )
    svc.ink(
        target_type="boot",
        target_id="boot:intimate",
        segments=[{"content": "DARK_BOOT_SECRET_PART", "sensitivity": "dark"}],
        occurred_start="2026-12-20T10:05:00+08:00",
        server_received_at="2026-12-20T10:05:00+08:00",
    )
    e2 = svc.ink(
        target_type="diary",
        segments=[{"content": "第二条浅色记忆，准备被软删除。", "sensitivity": "light"}],
        occurred_start="2026-12-20T11:00:00+08:00",
        server_received_at="2026-12-20T11:00:00+08:00",
    )
    svc.mend(action="soft_delete", entry_id=e2["entry_id"], reason="cleanup")
    svc.ink(
        target_type="diary",
        segments=[{"content": "第三条浅色记忆，尚未建向量。", "sensitivity": "light"}],
        occurred_start="2026-12-20T12:00:00+08:00",
        server_received_at="2026-12-20T12:00:00+08:00",
    )

    # Only 2 active light parts exist; 2 dark parts and 1 soft-deleted light part must be excluded.
    day_counts = count_missing_embeddings(svc, include_dark=False)
    assert day_counts == {
        "configured": True,
        "model_name": "embed-v1",
        "total_parts": 2,
        "indexed_parts": 0,
        "missing_parts": 2,
    }
    night_counts_ext_disabled = count_missing_embeddings(svc, include_dark=True)
    assert night_counts_ext_disabled == {
        "configured": True,
        "model_name": "embed-v1",
        "total_parts": 2,
        "indexed_parts": 0,
        "missing_parts": 2,
    }

    # B. allow_external_dark_derivation=True -> include_dark=False STILL hides dark parts!
    svc.config.allow_external_dark_derivation = True
    day_counts_ext_enabled = count_missing_embeddings(svc, include_dark=False)
    assert day_counts_ext_enabled == {
        "configured": True,
        "model_name": "embed-v1",
        "total_parts": 2,
        "indexed_parts": 0,
        "missing_parts": 2,
    }
    night_counts_ext_enabled = count_missing_embeddings(svc, include_dark=True)
    assert night_counts_ext_enabled == {
        "configured": True,
        "model_name": "embed-v1",
        "total_parts": 4,
        "indexed_parts": 0,
        "missing_parts": 4,
    }

    # After embedding 1 part, counts reflect exact indexed vs missing
    res = reindex_missing_embeddings(svc, provider, batch_size=2, max_parts=1)
    assert res["indexed_parts"] == 1
    assert res["remaining_missing_parts"] == 3
    after_one = count_missing_embeddings(svc, include_dark=True)
    assert after_one["total_parts"] == 4
    assert after_one["indexed_parts"] == 1
    assert after_one["missing_parts"] == 3


# ---------------------------------------------------------------------------
# 2. reindex_missing_embeddings: incremental only, max_parts, and missing cues
# ---------------------------------------------------------------------------


def test_reindex_missing_embeddings_only_embeds_missing_respects_max_parts_and_indexes_cues(
    tmp_path: Path,
) -> None:
    svc = _make_service(tmp_path, allow_external_dark_derivation=False)
    provider = RecordingEmbedProvider("embed-v2")
    svc.embed_provider = provider

    texts = [
        "片段一：早起泡了一杯手冲耶加雪菲。",
        "片段二：中午在书店买了一本建筑设计画册。",
        "片段三：下午调试了 Rosemary 的向量索引模块。",
        "片段四：傍晚去江边慢跑五公里。",
    ]
    for idx, text in enumerate(texts, start=1):
        svc.ink(
            target_type="diary",
            segments=[{"content": text, "sensitivity": "light"}],
            occurred_start=f"2026-12-2{idx}T10:00:00+08:00",
            server_received_at=f"2026-12-2{idx}T10:00:00+08:00",
        )
    # Add a dark part that must NEVER be sent to embed_provider
    svc.ink(
        target_type="diary",
        segments=[{"content": "DARK_MUST_NEVER_BE_EMBEDDED", "sensitivity": "dark"}],
        occurred_start="2026-12-25T23:00:00+08:00",
        server_received_at="2026-12-25T23:00:00+08:00",
    )

    # Attach cues_json to the first and third light parts
    with svc.db.write_tx() as conn:
        light_rows = conn.execute(
            "SELECT id, content FROM parts WHERE sensitivity = 'light' ORDER BY created_at ASC, id ASC"
        ).fetchall()
        assert len(light_rows) == 4
        part1_id = light_rows[0]["id"]
        part3_id = light_rows[2]["id"]
        conn.execute(
            "UPDATE parts SET cues_json = ? WHERE id = ?",
            (json.dumps(["手冲咖啡风味", "早起日常"], ensure_ascii=False), part1_id),
        )
        conn.execute(
            "UPDATE parts SET cues_json = ? WHERE id = ?",
            (json.dumps(["向量补建测试"], ensure_ascii=False), part3_id),
        )

    # First pass with max_parts=2: embeds ONLY first 2 missing parts + part1's 2 cues
    res1 = reindex_missing_embeddings(svc, provider, batch_size=2, max_parts=2)
    assert res1 == {
        "model_name": "embed-v2",
        "indexed_parts": 2,
        "indexed_cues": 2,
        "remaining_missing_parts": 2,
        "batches": 2,  # 1 part batch (2 items) + 1 cue batch (2 items)
    }
    embedded_pass1 = list(provider.all_embedded_texts)
    assert texts[0] in embedded_pass1
    assert texts[1] in embedded_pass1
    assert texts[2] not in embedded_pass1
    assert texts[3] not in embedded_pass1
    assert "手冲咖啡风味" in embedded_pass1
    assert "早起日常" in embedded_pass1
    assert "DARK_MUST_NEVER_BE_EMBEDDED" not in embedded_pass1

    # Second pass: MUST NOT re-embed parts 1 & 2! Only embeds parts 3 & 4 + part3's cue
    provider.calls.clear()
    res2 = reindex_missing_embeddings(svc, provider, batch_size=2, max_parts=10)
    assert res2 == {
        "model_name": "embed-v2",
        "indexed_parts": 2,
        "indexed_cues": 1,
        "remaining_missing_parts": 0,
        "batches": 2,
    }
    embedded_pass2 = list(provider.all_embedded_texts)
    assert texts[0] not in embedded_pass2
    assert texts[1] not in embedded_pass2
    assert texts[2] in embedded_pass2
    assert texts[3] in embedded_pass2
    assert "向量补建测试" in embedded_pass2
    assert "DARK_MUST_NEVER_BE_EMBEDDED" not in embedded_pass2

    # Third pass: everything already indexed -> ZERO calls to embed_texts!
    provider.calls.clear()
    res3 = reindex_missing_embeddings(svc, provider, batch_size=2)
    assert res3 == {
        "model_name": "embed-v2",
        "indexed_parts": 0,
        "indexed_cues": 0,
        "remaining_missing_parts": 0,
        "batches": 0,
    }
    assert provider.calls == []

    # Fourth pass: if a cue row is deleted on an already-indexed part, ONLY that missing cue is embedded!
    with svc.db.write_tx() as conn:
        conn.execute(
            "DELETE FROM part_cue_embeddings WHERE part_id = ? AND cue_index = 1 AND model_name = ?",
            (part1_id, "embed-v2"),
        )
    provider.calls.clear()
    res4 = reindex_missing_embeddings(svc, provider, batch_size=2)
    assert res4 == {
        "model_name": "embed-v2",
        "indexed_parts": 0,
        "indexed_cues": 1,
        "remaining_missing_parts": 0,
        "batches": 1,
    }
    assert provider.all_embedded_texts == ["早起日常"]


# ---------------------------------------------------------------------------
# 3. DerivationWorker.drain() for backfill_embeddings
# ---------------------------------------------------------------------------


def test_worker_drain_backfill_embeddings_chunks_and_completes(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, allow_external_dark_derivation=False)
    provider = RecordingEmbedProvider("embed-worker-v1")
    svc.embed_provider = provider

    for idx in range(1, 6):
        svc.ink(
            target_type="diary",
            segments=[{"content": f"待补建向量的第 {idx} 条日记内容。", "sensitivity": "light"}],
            occurred_start=f"2026-12-1{idx}T09:00:00+08:00",
            server_received_at=f"2026-12-1{idx}T09:00:00+08:00",
        )

    # Clear auto-queued derive_entry jobs so we isolate the backfill_embeddings job cleanly
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM jobs")

    assert count_missing_embeddings(svc, include_dark=False)["missing_parts"] == 5

    job_id = _enqueue_backfill_job(
        svc,
        payload={"batch_size": 2, "max_parts_per_job": 2},
        now_str="2026-12-28T10:00:00+08:00",
    )

    worker = DerivationWorker(svc, embed_provider=provider)
    results = worker.drain(max_jobs=20, now="2026-12-28T10:00:00+08:00")

    # 5 parts with max_parts_per_job=2 -> 3 iterations: (2, rem=3) -> (2, rem=1) -> (1, rem=0)
    assert len(results) == 3
    assert results[0]["job_type"] == "backfill_embeddings"
    assert results[0]["status"] == "requeued"
    assert results[0]["outcome"]["indexed_parts"] == 2
    assert results[0]["outcome"]["remaining_missing_parts"] == 3

    assert results[1]["status"] == "requeued"
    assert results[1]["outcome"]["indexed_parts"] == 2
    assert results[1]["outcome"]["remaining_missing_parts"] == 1

    assert results[2]["status"] == "done"
    assert results[2]["outcome"]["indexed_parts"] == 1
    assert results[2]["outcome"]["remaining_missing_parts"] == 0

    # Verify DB job state is cleanly 'done' and no missing parts remain
    with svc.db.read_conn() as conn:
        job_row = conn.execute("SELECT status, last_error FROM jobs WHERE id = ?", (job_id,)).fetchone()
        assert job_row is not None
        assert job_row["status"] == "done"
        assert job_row["last_error"] is None

    final_counts = count_missing_embeddings(svc, include_dark=False)
    assert final_counts["total_parts"] == 5
    assert final_counts["indexed_parts"] == 5
    assert final_counts["missing_parts"] == 0


def test_worker_backfill_embeddings_skips_when_no_embed_provider(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    svc.embed_provider = None
    _enqueue_backfill_job(svc, payload={"batch_size": 8, "max_parts_per_job": 16})

    worker = DerivationWorker(svc, embed_provider=None)
    results = worker.drain(max_jobs=5, now="2026-12-28T10:00:00+08:00")
    assert len(results) == 1
    assert results[0]["status"] == "done"
    assert results[0]["outcome"] == {"skipped": True, "reason": "no_embed_provider"}


# ---------------------------------------------------------------------------
# 4. OpenAICompatibleEmbeddingProvider & LLMProvider HTTP error diagnostics
# ---------------------------------------------------------------------------


def test_openai_compatible_embedding_provider_400_includes_body_snippet_and_redacts_secrets() -> None:
    secret_key = "sk-live-secret-key-9876543210"
    error_body = json.dumps(
        {
            "code": 20012,
            "message": f"Model does not exist. Auth header Bearer {secret_key} rejected for model bad-model.",
            "data": None,
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            text=error_body,
            headers={"X-Secret-Header": "should-not-appear"},
            request=request,
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        provider = OpenAICompatibleEmbeddingProvider(
            base_url="https://api.example.com/v1",
            api_key=secret_key,
            model_name="bad-model",
            client=client,
        )
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            provider.embed_texts(["hello world"])

    err = exc_info.value
    assert err.response.status_code == 400
    msg = str(err)
    assert "Model does not exist" in msg
    assert secret_key not in msg
    assert "[REDACTED]" in msg
    assert "should-not-appear" not in msg


def test_openai_compatible_provider_truncates_long_error_body_snippet() -> None:
    long_body = "Model does not exist: " + ("x" * 600)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=long_body, request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        emb_provider = OpenAICompatibleEmbeddingProvider(
            base_url="https://api.example.com/v1",
            api_key="my-custom-secret-token-xyz",
            model_name="bad-model",
            client=client,
        )
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            emb_provider.embed_texts(["hello"])
        msg = str(exc_info.value)
        assert "| body: " in msg
        body_part = msg.split("| body: ", 1)[1]
        assert len(body_part) <= 300
        assert "Model does not exist" in body_part

        llm_provider = OpenAICompatibleLLMProvider(
            base_url="https://api.example.com/v1",
            api_key="my-custom-secret-token-xyz",
            model_name="bad-llm",
            client=client,
        )
        with pytest.raises(httpx.HTTPStatusError) as llm_exc_info:
            llm_provider.split_segment("hello")
        llm_msg = str(llm_exc_info.value)
        assert "Model does not exist" in llm_msg


def test_old_soft_delete_no_empty_summary_flood_and_backfill_priority_promotion(
    tmp_path: Path,
) -> None:
    """Soft-deleting >35d diary entries without existing summaries must not flood refresh_summary jobs,
    and startup pruning must drop legacy old empty dirty summary jobs & promote backfill_embeddings to priority 0."""
    embed = RecordingEmbedProvider(model_name="qwen3-embedding-8b")
    svc = _make_service(tmp_path)
    svc.embed_provider = embed
    now_str = "2026-12-28T20:00:00+08:00"

    # 1. Seed two entries on an old date (> 35d ago, e.g. July) with NO summaries
    old1 = svc.ink(
        "diary",
        [{"content": "七月普通会话记录", "sensitivity": "light"}],
        occurred_start="2026-07-13T10:00:00+08:00",
        server_received_at="2026-07-13T10:05:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    old2 = svc.ink(
        "diary",
        [{"content": "七月重复OB信件", "sensitivity": "light"}],
        occurred_start="2026-07-13T10:00:00+08:00",
        server_received_at="2026-07-13T10:06:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    _ = old1

    # Soft-deleting the >35d duplicate letter must NOT create empty dirty summaries or refresh_summary jobs
    svc.mend(
        action="soft_delete",
        entry_id=old2["entry_id"],
        reason="cleanup_old_dup",
        now=now_str,
    )
    with svc.db.read_conn() as conn:
        old_sum_cnt = int(
            conn.execute("SELECT COUNT(*) FROM summaries WHERE period_key = '2026-07-13'").fetchone()[0]
        )
        old_job_cnt = int(
            conn.execute("SELECT COUNT(*) FROM jobs WHERE job_type = 'refresh_summary'").fetchone()[0]
        )
    assert old_sum_cnt == 0
    assert old_job_cnt == 0

    # 2. Simulate pre-existing legacy DB pollution (old empty dirty summary + pending job + low-priority backfill)
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO summaries (granularity, period_key, track, fine_text, coarse_text, key_points_json, status, source_hash, entry_count, updated_at)
            VALUES
                ('day', '2026-08-01', 'full', NULL, NULL, NULL, 'dirty', NULL, 1, ?),
                ('day', '2026-08-02', 'full', '已有旧摘要正文', '已有旧粗摘要', '[]', 'dirty', 'hash1', 1, ?),
                ('day', '2026-12-20', 'full', NULL, NULL, NULL, 'dirty', NULL, 1, ?)
            """,
            (now_str, now_str, now_str),
        )
        svc._enqueue_job(
            conn,
            job_type="refresh_summary",
            dedup_key="refresh_summary:day:2026-08-01:full",
            payload={"granularity": "day", "period_key": "2026-08-01", "track": "full"},
            priority=1,
            now_str=now_str,
        )
        svc._enqueue_job(
            conn,
            job_type="refresh_summary",
            dedup_key="refresh_summary:day:2026-12-20:full",
            payload={"granularity": "day", "period_key": "2026-12-20", "track": "full"},
            priority=1,
            now_str=now_str,
        )
        svc._enqueue_job(
            conn,
            job_type="backfill_embeddings",
            dedup_key="backfill_embeddings:all",
            payload={"batch_size": 32, "max_parts_per_job": 128},
            priority=8,
            now_str=now_str,
        )

    worker = DerivationWorker(svc)
    pruned = worker.prune_stale_old_empty_summary_jobs(older_than_days=35, now=now_str)
    assert pruned["removed_summaries"] == 1
    assert pruned["removed_jobs"] == 1
    assert pruned["promoted_backfill"] == 1

    with svc.db.read_conn() as conn:
        # 2026-08-01 empty dirty summary & job removed; 2026-08-02 with content & 2026-12-20 recent kept!
        rem_keys = {
            r["period_key"]
            for r in conn.execute("SELECT period_key FROM summaries").fetchall()
        }
        assert rem_keys == {"2026-08-02", "2026-12-20"}
        bf_row = conn.execute(
            "SELECT priority FROM jobs WHERE dedup_key = 'backfill_embeddings:all'"
        ).fetchone()
        assert bf_row is not None and int(bf_row["priority"]) == 0

    # First job claimed by worker MUST be backfill_embeddings (priority 0 ahead of priority 1 refresh_summary!)
    first_run = worker.run_once(now=now_str)
    assert first_run is not None
    assert first_run["job_type"] == "backfill_embeddings"
    assert first_run["status"] == "done"
