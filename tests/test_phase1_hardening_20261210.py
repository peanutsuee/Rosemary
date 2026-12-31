"""2026-12-10 Phase-1 Hardening Red-Line Tests.

Covers:
1. P0 `summaries.py` `source_hash` stale-write guard across light & full tracks, day & week granularities.
2. `DerivationWorker.run_once()` stale summary requeue semantics.
3. `ink` `dedup_reason` (`"idempotency_key"` | `"recent_window"` | `None`) and `allow_duplicate=True` across service, MCP, and REST API.
4. `ALLOW_EXTERNAL_DARK_DERIVATION=false` strict privacy boundary across config, worker, summaries, wake, and reindex.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import create_app
from rosemary.mcp_server import create_mcp_server
from rosemary.providers import EmbeddingProvider, RuleBasedLLMProvider
from rosemary.reindex import reindex_embeddings
from rosemary.service import RosemaryService
from rosemary.summaries import generate_day_summary, generate_week_summary, seal_overdue_summaries
from rosemary.time_utils import iso_week_key
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker


class _SpyLLMProvider(RuleBasedLLMProvider):
    """Rule-based LLM double that records all calls and optionally fires a mid-flight hook once."""

    def __init__(
        self,
        *,
        on_summarize_day: Callable[[str], None] | None = None,
        on_summarize_week: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self._on_summarize_day = on_summarize_day
        self._on_summarize_week = on_summarize_week
        self._day_hook_fired = False
        self._week_hook_fired = False
        self.split_calls: list[str] = []
        self.day_calls: list[dict[str, Any]] = []
        self.week_calls: list[dict[str, Any]] = []

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        self.split_calls.append(content)
        return super().split_segment(content, context_hint=context_hint)

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        self.day_calls.append(
            {
                "entries_text": entries_text,
                "track": track,
                "diary_date": diary_date,
            }
        )
        if self._on_summarize_day is not None and not self._day_hook_fired:
            self._day_hook_fired = True
            self._on_summarize_day(track)
        return super().summarize_day(
            entries_text,
            keep_longer_items=keep_longer_items,
            track=track,
            diary_date=diary_date,
        )

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        self.week_calls.append(
            {
                "daily_coarses": list(daily_coarses),
                "week_key": week_key,
                "track": track,
            }
        )
        if self._on_summarize_week is not None and not self._week_hook_fired:
            self._week_hook_fired = True
            self._on_summarize_week(track)
        return super().summarize_week(
            daily_coarses,
            keep_longer_items=keep_longer_items,
            week_key=week_key,
            track=track,
        )


class _SpyEmbedProvider(EmbeddingProvider):
    """Zero-network deterministic embedding provider recording every text sent to it."""

    def __init__(self, model_name: str = "spy-embed-v1") -> None:
        self.model_name = model_name
        self.embedded_texts: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return [[1.0, 0.0, float(len(t) % 7 + 1), 0.5] for t in texts]


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "hardening.db",
    allow_external_dark_derivation: bool = True,
    llm_provider: Any = None,
    embed_provider: Any = None,
    auth_tokens: list[str] | None = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        allow_external_dark_derivation=allow_external_dark_derivation,
        auth_tokens=auth_tokens if auth_tokens is not None else ["hardening-token-123"],
        backup_monitor_enabled=False,
    )
    return RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm_provider,
        embed_provider=embed_provider,
    )


# ---------------------------------------------------------------------------
# 1. Day summary source_hash stale-write guard (light track: concurrent light->dark)
# ---------------------------------------------------------------------------


def test_day_summary_source_hash_guard_light_to_dark_race(tmp_path: Path) -> None:
    secret_phrase = "绝密单日并发竞态明改暗防回写测试句子"
    svc = _make_service(tmp_path, db_name="day_light_race.db")
    entry_res = svc.ink(
        "diary",
        [{"content": secret_phrase, "sensitivity": "light"}],
        occurred_start="2026-12-10T20:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    entry_id = entry_res["entry_id"]

    # Mid-flight: during summarize_day(track="light"), reclassify entry light -> dark!
    def _flip_to_dark(_track: str) -> None:
        svc.mend(
            "set_sensitivity",
            entry_id=entry_id,
            sensitivity="dark",
            now="2026-12-12T10:00:00+08:00",
        )

    hook_llm = _SpyLLMProvider(on_summarize_day=_flip_to_dark)
    res = generate_day_summary(
        svc.db,
        diary_date="2026-12-10",
        track="light",
        llm_provider=hook_llm,
        now_str="2026-12-12T10:00:05+08:00",
        status="sealed",
    )

    assert res["stale_discarded"] is True
    assert res["requeued"] is True
    assert res["status"] == "dirty"
    assert res["expected_source_hash"] != res["actual_source_hash"]
    assert res["actual_source_hash"] is None
    assert res["entry_count"] == 0

    # Database summary row MUST be wiped (NULL text, dirty) & refresh job pending
    with svc.db.read_conn() as conn:
        srow = conn.execute(
            "SELECT fine_text, coarse_text, status, source_hash, entry_count FROM summaries "
            "WHERE granularity='day' AND period_key='2026-12-10' AND track='light'"
        ).fetchone()
        assert srow is not None
        assert srow["fine_text"] is None
        assert srow["coarse_text"] is None
        assert srow["status"] == "dirty"
        assert srow["source_hash"] is None

        jrow = conn.execute(
            "SELECT status FROM jobs WHERE dedup_key = 'refresh_summary:day:2026-12-10:light'"
        ).fetchone()
        assert jrow is not None
        assert jrow["status"] == "pending"

    # wake(mode="day") has ZERO trace of the reclassified text!
    w_day = svc.wake(mode="day", now="2026-12-12T10:01:00+08:00", lazy_seal=False)
    assert secret_phrase not in w_day["rendered_text"]

    # Draining worker seals a clean zero-trace light summary (entry_count=0, status='sealed')
    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())
    worker.drain(now="2026-12-12T10:02:00+08:00")

    with svc.db.read_conn() as conn:
        sealed = conn.execute(
            "SELECT fine_text, coarse_text, status, entry_count FROM summaries "
            "WHERE granularity='day' AND period_key='2026-12-10' AND track='light'"
        ).fetchone()
        assert sealed is not None
        assert sealed["status"] == "sealed"
        assert sealed["entry_count"] == 0
        assert sealed["fine_text"] is None
        assert sealed["coarse_text"] is None


# ---------------------------------------------------------------------------
# 2. Day summary source_hash stale-write guard (full track: concurrent new entry)
# ---------------------------------------------------------------------------


def test_day_summary_source_hash_guard_full_track_concurrent_write(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="day_full_race.db")
    svc.ink(
        "diary",
        [{"content": "第一条上午散步记录", "sensitivity": "light"}],
        occurred_start="2026-12-10T09:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )

    def _ink_second_entry(_track: str) -> None:
        svc.ink(
            "diary",
            [{"content": "第二条晚间私密补充", "sensitivity": "dark"}],
            occurred_start="2026-12-10T22:00:00+08:00",
            enqueue_summary=False,
            enqueue_derive=False,
        )

    hook_llm = _SpyLLMProvider(on_summarize_day=_ink_second_entry)
    res = generate_day_summary(
        svc.db,
        diary_date="2026-12-10",
        track="full",
        llm_provider=hook_llm,
        now_str="2026-12-12T10:00:00+08:00",
        status="sealed",
    )
    assert res["stale_discarded"] is True
    assert res["requeued"] is True
    assert res["status"] == "dirty"
    assert res["entry_count"] == 2

    # Worker recomputes with BOTH entries and seals cleanly
    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())
    worker.drain(now="2026-12-12T10:01:00+08:00")

    with svc.db.read_conn() as conn:
        sealed = conn.execute(
            "SELECT fine_text, status, entry_count FROM summaries "
            "WHERE granularity='day' AND period_key='2026-12-10' AND track='full'"
        ).fetchone()
        assert sealed is not None
        assert sealed["status"] == "sealed"
        assert sealed["entry_count"] == 2
        assert "第一条上午散步记录" in sealed["fine_text"]
        assert "第二条晚间私密补充" in sealed["fine_text"]


# ---------------------------------------------------------------------------
# 3. Week summary source_hash stale-write guard (light & full tracks)
# ---------------------------------------------------------------------------


def test_week_summary_source_hash_guard_light_and_full_tracks(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="week_race.db")
    week_key = iso_week_key("2026-11-24")  # 2026-W48 (2026-11-23..2026-11-29)

    e_keep = svc.ink(
        "diary",
        [{"content": "周一保留明区普通事件", "sensitivity": "light"}],
        occurred_start="2026-11-23T10:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )["entry_id"]
    e_flip = svc.ink(
        "diary",
        [{"content": "周二即将改暗的敏感文本TOKEN_WEEK_FLIP", "sensitivity": "light"}],
        occurred_start="2026-11-24T10:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )["entry_id"]

    # Seal day summaries on light & full tracks first
    for d in ("2026-11-23", "2026-11-24"):
        for tr in ("light", "full"):
            generate_day_summary(
                svc.db,
                diary_date=d,
                track=tr,
                llm_provider=RuleBasedLLMProvider(),
                now_str="2026-12-16T09:00:00+08:00",
                status="sealed",
            )

    # A. Light week summary race: mid-summarize_week, e_flip becomes dark!
    def _flip_tuesday_dark(_track: str) -> None:
        svc.mend(
            "set_sensitivity",
            entry_id=e_flip,
            sensitivity="dark",
            now="2026-12-16T09:05:00+08:00",
        )

    hook_light = _SpyLLMProvider(on_summarize_week=_flip_tuesday_dark)
    w_res = generate_week_summary(
        svc.db,
        week_key=week_key,
        track="light",
        llm_provider=hook_light,
        now_str="2026-12-16T09:05:05+08:00",
        current_business_date="2026-12-16",
        auto_seal_days=False,
    )
    assert w_res["stale_discarded"] is True
    assert w_res["requeued"] is True
    assert w_res["status"] == "dirty"

    # Zero leakage in wake(mode="day") right after stale discard!
    wake_mid = svc.wake(mode="day", now="2026-12-16T09:06:00+08:00", lazy_seal=False)
    assert "TOKEN_WEEK_FLIP" not in wake_mid["rendered_text"]

    # Drain worker -> clean updated light week summary containing ONLY Monday entry
    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())
    worker.drain(now="2026-12-16T09:07:00+08:00")

    with svc.db.read_conn() as conn:
        light_wk = conn.execute(
            "SELECT coarse_text, status, entry_count FROM summaries "
            "WHERE granularity='week' AND period_key=? AND track='light'",
            (week_key,),
        ).fetchone()
        assert light_wk is not None
        assert light_wk["status"] == "sealed"
        assert light_wk["entry_count"] == 1
        assert "TOKEN_WEEK_FLIP" not in (light_wk["coarse_text"] or "")
        assert "周一保留明区普通事件" in (light_wk["coarse_text"] or "")

    # B. Full week summary race: mid-summarize_week, Wednesday entry is inked & day-sealed!
    def _add_wednesday_full(_track: str) -> None:
        svc.ink(
            "diary",
            [{"content": "周三新增完整轨内容TOKEN_WED_FULL", "sensitivity": "dark"}],
            occurred_start="2026-11-25T15:00:00+08:00",
            enqueue_summary=False,
            enqueue_derive=False,
        )
        generate_day_summary(
            svc.db,
            diary_date="2026-11-25",
            track="full",
            llm_provider=RuleBasedLLMProvider(),
            now_str="2026-12-16T09:10:00+08:00",
            status="sealed",
        )

    hook_full = _SpyLLMProvider(on_summarize_week=_add_wednesday_full)
    w_full_res = generate_week_summary(
        svc.db,
        week_key=week_key,
        track="full",
        llm_provider=hook_full,
        now_str="2026-12-16T09:10:05+08:00",
        current_business_date="2026-12-16",
        auto_seal_days=False,
    )
    assert w_full_res["stale_discarded"] is True
    assert w_full_res["requeued"] is True
    assert w_full_res["status"] == "dirty"

    worker.drain(now="2026-12-16T09:11:00+08:00")
    with svc.db.read_conn() as conn:
        full_wk = conn.execute(
            "SELECT coarse_text, status, entry_count FROM summaries "
            "WHERE granularity='week' AND period_key=? AND track='full'",
            (week_key,),
        ).fetchone()
        assert full_wk is not None
        assert full_wk["status"] == "sealed"
        assert full_wk["entry_count"] == 3
        assert "TOKEN_WED_FULL" in (full_wk["coarse_text"] or "")
    assert e_keep  # referenced cleanly


# ---------------------------------------------------------------------------
# 4. DerivationWorker.run_once() stale requeue behavior
# ---------------------------------------------------------------------------


def test_worker_run_once_stale_summary_requeue_and_retry(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="worker_requeue.db")
    entry_id = svc.ink(
        "diary",
        [{"content": "原始明区条目准备被竞态修改", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
        server_received_at="2026-12-10T10:00:00+08:00",
        enqueue_summary=True,
        enqueue_derive=False,
    )["entry_id"]

    # Keep only the light day summary job pending for deterministic single-step run_once
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM jobs WHERE dedup_key != 'refresh_summary:day:2026-12-10:light'")

    def _mutate_during_worker(_track: str) -> None:
        svc.mend(
            "patch_entry",
            entry_id=entry_id,
            expected_version=1,
            patches=[{"old_text": "原始明区条目准备被竞态修改", "new_text": "更新后的安全明区正文"}],
            now="2026-12-12T10:00:00+08:00",
        )
        # Remove derive/full jobs enqueued by patch_entry so we observe purely the day:light job
        with svc.db.write_tx() as c2:
            c2.execute("DELETE FROM jobs WHERE dedup_key != 'refresh_summary:day:2026-12-10:light'")

    hook_llm = _SpyLLMProvider(on_summarize_day=_mutate_during_worker)
    worker = DerivationWorker(svc, llm_provider=hook_llm)

    # First run_once hits stale source_hash -> returns status == "requeued" and leaves job pending!
    r1 = worker.run_once(now="2026-12-12T10:00:05+08:00")
    assert r1 is not None
    assert r1["status"] == "requeued"
    assert r1["outcome"]["stale_discarded"] is True
    assert r1["outcome"]["requeued"] is True

    with svc.db.read_conn() as conn:
        job_after_r1 = conn.execute(
            "SELECT status, attempts FROM jobs WHERE dedup_key = 'refresh_summary:day:2026-12-10:light'"
        ).fetchone()
        assert job_after_r1 is not None
        assert job_after_r1["status"] == "pending"
        assert job_after_r1["attempts"] == 0

    # Second run_once recomputes with updated text and reaches status == "done"
    r2 = worker.run_once(now="2026-12-12T10:00:10+08:00")
    assert r2 is not None
    assert r2["status"] == "done"
    assert r2["outcome"]["stale_discarded"] is False
    assert "更新后的安全明区正文" in r2["outcome"]["fine_text"]


# ---------------------------------------------------------------------------
# 5. ink dedup_reason & allow_duplicate across service, MCP, and REST API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ink_dedup_reason_and_allow_duplicate_across_service_mcp_rest(tmp_path: Path) -> None:
    token = "ink-dedup-test-token-456"
    svc = _make_service(tmp_path, db_name="ink_dedup.db", auth_tokens=[token])
    mcp = create_mcp_server(svc)
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    seg = [{"content": "五分钟窗口去重与强写验证正文", "sensitivity": "light"}]

    # 1) Normal initial write -> deduplicated=False, dedup_reason=None
    first = svc.ink(
        "diary",
        seg,
        idempotency_key="ink-k-1",
        occurred_start="2026-12-10T10:00:00+08:00",
        server_received_at="2026-12-10T10:00:00+08:00",
    )
    assert first["deduplicated"] is False
    assert first["dedup_reason"] is None
    assert first["seq"] == 1

    # 2) Repeat with same idempotency_key -> dedup_reason="idempotency_key"
    dup_idem = svc.ink(
        "diary",
        seg,
        idempotency_key="ink-k-1",
        occurred_start="2026-12-10T10:01:00+08:00",
        server_received_at="2026-12-10T10:01:00+08:00",
    )
    assert dup_idem["deduplicated"] is True
    assert dup_idem["dedup_reason"] == "idempotency_key"
    assert dup_idem["entry_id"] == first["entry_id"]

    # 3) Repeat with SAME idempotency_key AND allow_duplicate=True -> STILL honors idempotency_key!
    dup_idem_force = svc.ink(
        "diary",
        seg,
        idempotency_key="ink-k-1",
        allow_duplicate=True,
        occurred_start="2026-12-10T10:01:30+08:00",
        server_received_at="2026-12-10T10:01:30+08:00",
    )
    assert dup_idem_force["deduplicated"] is True
    assert dup_idem_force["dedup_reason"] == "idempotency_key"
    assert dup_idem_force["entry_id"] == first["entry_id"]

    # 4) Repeat within 5 minutes WITHOUT idempotency_key & allow_duplicate=False -> dedup_reason="recent_window"
    dup_win = svc.ink(
        "diary",
        seg,
        occurred_start="2026-12-10T10:02:00+08:00",
        server_received_at="2026-12-10T10:02:00+08:00",
    )
    assert dup_win["deduplicated"] is True
    assert dup_win["dedup_reason"] == "recent_window"
    assert dup_win["entry_id"] == first["entry_id"]

    # 5) Repeat within 5 minutes WITH allow_duplicate=True -> writes new entry (seq == 2)
    forced = svc.ink(
        "diary",
        seg,
        allow_duplicate=True,
        occurred_start="2026-12-10T10:02:30+08:00",
        server_received_at="2026-12-10T10:02:30+08:00",
    )
    assert forced["deduplicated"] is False
    assert forced["dedup_reason"] is None
    assert forced["entry_id"] != first["entry_id"]
    assert forced["seq"] == 2

    # 6) MCP tool `ink` exposes `allow_duplicate` and returns `dedup_reason`
    mcp_dup = await mcp.call_tool(
        "ink",
        {
            "target_type": "diary",
            "segments": [{"content": "MCP强写测试", "sensitivity": "light"}],
            "occurred_start": "2026-12-11T10:00:00+08:00",
        },
    )
    mcp_d1 = json.loads(mcp_dup.content[0].text)
    assert mcp_d1["deduplicated"] is False
    assert mcp_d1["dedup_reason"] is None

    mcp_dup2 = await mcp.call_tool(
        "ink",
        {
            "target_type": "diary",
            "segments": [{"content": "MCP强写测试", "sensitivity": "light"}],
            "occurred_start": "2026-12-11T10:00:00+08:00",
        },
    )
    mcp_d2 = json.loads(mcp_dup2.content[0].text)
    assert mcp_d2["deduplicated"] is True
    assert mcp_d2["dedup_reason"] == "recent_window"

    mcp_forced = await mcp.call_tool(
        "ink",
        {
            "target_type": "diary",
            "segments": [{"content": "MCP强写测试", "sensitivity": "light"}],
            "occurred_start": "2026-12-11T10:00:00+08:00",
            "allow_duplicate": True,
        },
    )
    mcp_d3 = json.loads(mcp_forced.content[0].text)
    assert mcp_d3["deduplicated"] is False
    assert mcp_d3["dedup_reason"] is None
    assert mcp_d3["entry_id"] != mcp_d1["entry_id"]

    # 7) REST POST /api/v1/ink exposes `allow_duplicate` and returns `dedup_reason`
    orig_resolve_now = svc._resolve_now
    clock = {"now": "2026-12-12T10:00:00+08:00"}
    svc._resolve_now = lambda now=None: orig_resolve_now(clock["now"] if now in (None, "") else now)
    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/api/v1/ink",
                json={
                    "target_type": "diary",
                    "segments": [{"content": "REST强写测试", "sensitivity": "light"}],
                    "occurred_start": "2026-12-12T10:00:00+08:00",
                },
                headers=headers,
            )
            assert r1.status_code == 200
            assert r1.json()["deduplicated"] is False
            assert r1.json()["dedup_reason"] is None

            clock["now"] = "2026-12-12T10:01:00+08:00"
            r2 = client.post(
                "/api/v1/ink",
                json={
                    "target_type": "diary",
                    "segments": [{"content": "REST强写测试", "sensitivity": "light"}],
                    "occurred_start": "2026-12-12T10:01:00+08:00",
                },
                headers=headers,
            )
            assert r2.status_code == 200
            assert r2.json()["deduplicated"] is True
            assert r2.json()["dedup_reason"] == "recent_window"

            clock["now"] = "2026-12-12T10:01:30+08:00"
            r3 = client.post(
                "/api/v1/ink",
                json={
                    "target_type": "diary",
                    "segments": [{"content": "REST强写测试", "sensitivity": "light"}],
                    "occurred_start": "2026-12-12T10:01:30+08:00",
                    "allow_duplicate": True,
                },
                headers=headers,
            )
            assert r3.status_code == 200
            assert r3.json()["deduplicated"] is False
            assert r3.json()["dedup_reason"] is None
            assert r3.json()["entry_id"] != r1.json()["entry_id"]
    finally:
        svc._resolve_now = orig_resolve_now


# ---------------------------------------------------------------------------
# 6. ALLOW_EXTERNAL_DARK_DERIVATION=false strict privacy boundary
# ---------------------------------------------------------------------------


def test_allow_external_dark_derivation_config_and_strict_boundary(tmp_path: Path) -> None:
    # A. Config env loading & default
    assert RosemaryConfig.from_env({}).allow_external_dark_derivation is True
    assert (
        RosemaryConfig.from_env({"ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION": "false"}).allow_external_dark_derivation
        is False
    )
    assert (
        RosemaryConfig.from_env({"ALLOW_EXTERNAL_DARK_DERIVATION": "false"}).allow_external_dark_derivation
        is False
    )

    # B. Mixed entry (1 light + 1 dark) through DerivationWorker
    spy_llm = _SpyLLMProvider()
    spy_embed = _SpyEmbedProvider("spy-embed-priv-v1")
    svc = _make_service(
        tmp_path,
        db_name="dark_boundary.db",
        allow_external_dark_derivation=False,
        llm_provider=spy_llm,
        embed_provider=spy_embed,
    )

    light_text = "明区散步买桂花拿铁LIGHT_ONLY_OK"
    dark_text = "暗区私密文本DARK_MUST_STAY_LOCAL"

    entry_id = svc.ink(
        "diary",
        [
            {"content": light_text, "sensitivity": "light"},
            {"content": dark_text, "sensitivity": "dark"},
        ],
        occurred_start="2026-11-24T21:00:00+08:00",
        server_received_at="2026-12-16T09:50:00+08:00",
        enqueue_summary=False,
        enqueue_derive=True,
    )["entry_id"]

    worker = DerivationWorker(svc, llm_provider=spy_llm, embed_provider=spy_embed)
    worker.drain(now="2026-12-16T10:00:00+08:00")

    # Spy LLM saw ONLY light_text, NEVER dark_text!
    assert any(light_text in c for c in spy_llm.split_calls)
    assert all(dark_text not in c for c in spy_llm.split_calls)

    # Spy Embedder saw ONLY light part, NEVER dark part!
    assert any(light_text in t for t in spy_embed.embedded_texts)
    assert all(dark_text not in t for t in spy_embed.embedded_texts)

    # Verify DB parts & embeddings: dark part uses source='rule_split' & has 0 embeddings
    with svc.db.read_conn() as conn:
        parts = conn.execute(
            "SELECT id, sensitivity, source FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (entry_id,),
        ).fetchall()
        assert len(parts) == 2
        by_sens = {p["sensitivity"]: p for p in parts}
        assert by_sens["light"]["source"] == "llm_split"
        assert by_sens["dark"]["source"] == "rule_split"

        light_emb = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings WHERE part_id = ?",
            (by_sens["light"]["id"],),
        ).fetchone()[0]
        dark_emb = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings WHERE part_id = ?",
            (by_sens["dark"]["id"],),
        ).fetchone()[0]
        assert light_emb == 1
        assert dark_emb == 0

    # Dark part is still searchable locally via FTS5 + LIKE recall(include_dark=True)!
    rec = svc.recall(query="DARK_MUST_STAY_LOCAL", include_dark=True)
    assert rec["total"] >= 1
    assert any(dark_text in hit["content"] for hit in rec["results"])

    # C. Summaries & seal_overdue_summaries & wake(mode="night") NEVER send full track to external LLM!
    spy_llm.day_calls.clear()
    spy_llm.week_calls.clear()

    # Light track calls spy LLM; full track uses local RuleBasedLLMProvider (0 spy calls)
    generate_day_summary(
        svc.db,
        diary_date="2026-11-24",
        track="light",
        llm_provider=spy_llm,
        now_str="2026-12-16T10:00:00+08:00",
        allow_external_dark_derivation=False,
    )
    assert len(spy_llm.day_calls) == 1
    assert spy_llm.day_calls[0]["track"] == "light"
    assert dark_text not in spy_llm.day_calls[0]["entries_text"]

    full_day = generate_day_summary(
        svc.db,
        diary_date="2026-11-24",
        track="full",
        llm_provider=spy_llm,
        now_str="2026-12-16T10:00:00+08:00",
        allow_external_dark_derivation=False,
    )
    assert len(spy_llm.day_calls) == 1  # Still 1: full track NEVER hit spy_llm!
    assert dark_text in (full_day["fine_text"] or "")

    wk_key = iso_week_key("2026-11-24")
    generate_week_summary(
        svc.db,
        week_key=wk_key,
        track="light",
        llm_provider=spy_llm,
        now_str="2026-12-16T10:00:00+08:00",
        current_business_date="2026-12-16",
        allow_external_dark_derivation=False,
    )
    assert len(spy_llm.week_calls) == 1
    assert spy_llm.week_calls[0]["track"] == "light"

    full_wk = generate_week_summary(
        svc.db,
        week_key=wk_key,
        track="full",
        llm_provider=spy_llm,
        now_str="2026-12-16T10:00:00+08:00",
        current_business_date="2026-12-16",
        allow_external_dark_derivation=False,
    )
    assert len(spy_llm.week_calls) == 1  # Full week NEVER hit spy_llm!
    assert full_wk["status"] == "sealed"

    # Also test seal_overdue_summaries + wake(mode="night") with another unsealed dark day
    svc.ink(
        "diary",
        [{"content": "另一天暗区内容ANOTHER_DARK_LOCAL", "sensitivity": "dark"}],
        occurred_start="2026-12-14T22:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    spy_llm.day_calls.clear()
    spy_llm.week_calls.clear()

    seal_overdue_summaries(
        svc.db,
        config=svc.config,
        llm_provider=spy_llm,
        now="2026-12-16T10:00:00+08:00",
        tracks=("full",),
    )
    assert spy_llm.day_calls == []
    assert spy_llm.week_calls == []

    w_night = svc.wake(mode="night", now="2026-12-16T10:00:00+08:00", lazy_seal=True)
    assert spy_llm.day_calls == []
    assert spy_llm.week_calls == []
    assert "ANOTHER_DARK_LOCAL" in w_night["rendered_text"]

    # D. reindex_embeddings skips dark parts completely
    reindex_embed = _SpyEmbedProvider("spy-embed-v2")
    reindex_res = reindex_embeddings(svc, reindex_embed, batch_size=16)
    assert reindex_res["indexed_parts"] == 1
    assert any(light_text in t for t in reindex_embed.embedded_texts)
    assert all(dark_text not in t for t in reindex_embed.embedded_texts)
    assert all("ANOTHER_DARK_LOCAL" not in t for t in reindex_embed.embedded_texts)
