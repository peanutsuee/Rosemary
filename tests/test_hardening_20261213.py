"""Comprehensive regression suite for Rosemary 2026-12-13 P0 (1-7) & P1 (1-6) hardening."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sqlite3
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import rosemary.conflicts as conflicts_mod
import rosemary.worker as worker_mod
from rosemary.auth import get_client_ip_from_scope
from rosemary.backup import (
    HotBackupManager,
    cleanup_stale_temp_snapshots,
    iter_snapshot_and_cleanup,
)
from rosemary.cli import _cmd_serve
from rosemary.config import RosemaryConfig
from rosemary.conflicts import detect_and_record_conflicts
from rosemary.date_hints import extract_explicit_past_date
from rosemary.db import CURRENT_SCHEMA_VERSION, Database
from rosemary.errors import ConflictError, NotFoundError, PermissionDeniedError, ValidationError
from rosemary.exporter import export_markdown
from rosemary.http_app import RECALL_HOOK_NOTICE, create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.migrate_ob import (
    OB_UNDATED_FALLBACK_DATE,
    _parse_ob_timestamp,
    dry_run_ob_migration,
    run_ob_migration,
)
from rosemary.providers import (
    RuleBasedLLMProvider,
    _extract_json_payload,
    cosine_similarity,
    pack_vector,
    rule_split_segment,
)
from rosemary.retrieval import extract_custom_terms_from_text, load_light_boot_custom_terms
from rosemary.service import RosemaryService
from rosemary.summaries import generate_week_summary
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DEFAULT_STALE_JOB_TIMEOUT_SECONDS, DerivationWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
CC_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "claude_code_recall_hook.py"
TG_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "telegram_bridge_recall_hook.py"
DATE_HINTS_PATH = REPO_ROOT / "src" / "rosemary" / "date_hints.py"
EVAL_SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_retrieval.py"


def _load_script_module(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "rosemary.db",
    **cfg_overrides: Any,
) -> RosemaryService:
    defaults: dict[str, Any] = {
        "db_path": tmp_path / db_name,
        "user_tz": "Asia/Shanghai",
        "day_cutoff": "00:00",
        "backup_monitor_enabled": False,
    }
    defaults.update(cfg_overrides)
    cfg = RosemaryConfig(**defaults)
    return RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))


# ---------------------------------------------------------------------------
# 0. Invariants: Schema v2 untouched, MCP strictly 8 tools, date_hints < 60 lines
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_global_hardening_invariants(tmp_path: Path) -> None:
    assert CURRENT_SCHEMA_VERSION == 6
    svc = _make_service(tmp_path)
    with svc.db.read_conn() as conn:
        uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
    assert uv == 6

    mcp = create_mcp_server(svc)
    tools = await mcp.list_tools()
    assert len(tools) == 8
    assert set(t.name for t in tools) == set(MCP_TOOL_NAMES)
    assert "purge" not in {t.name for t in tools}

    date_hints_lines = DATE_HINTS_PATH.read_text(encoding="utf-8").splitlines()
    assert len(date_hints_lines) < 60


# ---------------------------------------------------------------------------
# P0-1 & P0-2: Embedded worker, zombie recovery (>=900s), conflict isolation, db WAL-once
# ---------------------------------------------------------------------------


def test_db_wal_only_in_init_db_and_read_conn_zero_write_pragmas(tmp_path: Path) -> None:
    db_file = tmp_path / "wal_check.db"
    db = Database(db_file)
    db.init_db()

    with db.read_conn() as conn:
        jm = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        qo = int(conn.execute("PRAGMA query_only").fetchone()[0])
        assert jm == "wal"
        assert qo == 1
        # query_only=ON rejects any write-class statement
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO system_meta(key, value, updated_at) VALUES ('k', 'v', '2026-12-13')")

    # Spy SQLite connection to confirm read_conn() never executes journal_mode=WAL or synchronous=NORMAL
    executed_pragmas: list[str] = []

    class _SpyConn(sqlite3.Connection):
        def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
            if isinstance(sql, str) and sql.strip().upper().startswith("PRAGMA"):
                executed_pragmas.append(sql.strip().upper())
            return super().execute(sql, *args, **kwargs)

    orig_connect = sqlite3.connect

    def _spy_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs["factory"] = _SpyConn
        return orig_connect(*args, **kwargs)

    mp = pytest.MonkeyPatch()
    mp.setattr(sqlite3, "connect", _spy_connect)
    try:
        with db.read_conn() as conn:
            conn.execute("SELECT 1").fetchone()
    finally:
        mp.undo()

    assert not any("JOURNAL_MODE" in p for p in executed_pragmas)
    assert not any("SYNCHRONOUS" in p for p in executed_pragmas)
    assert any("QUERY_ONLY" in p for p in executed_pragmas)


def test_zombie_running_job_recovery_900s_threshold(tmp_path: Path) -> None:
    assert DEFAULT_STALE_JOB_TIMEOUT_SECONDS >= 900
    svc = _make_service(tmp_path)
    e_stale = svc.ink(
        "diary",
        [{"content": "被崩溃卡住超过15分钟的任务", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
        server_received_at="2026-12-10T10:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    e_fresh = svc.ink(
        "diary",
        [{"content": "正在运行中的10k长任务不应被误杀", "sensitivity": "light"}],
        occurred_start="2026-12-10T11:00:00+08:00",
        server_received_at="2026-12-10T11:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]

    # Mark e_stale job running 1000s ago (>= 900s), e_fresh job running 600s ago (< 900s)
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE jobs SET status = 'running', updated_at = '2026-12-13T10:00:00+08:00' WHERE dedup_key = ?",
            (f"derive_entry:{e_stale}",),
        )
        conn.execute(
            "UPDATE entries SET derivation_status = 'running' WHERE id = ?",
            (e_stale,),
        )
        conn.execute(
            "UPDATE jobs SET status = 'running', updated_at = '2026-12-13T10:06:40+08:00' WHERE dedup_key = ?",
            (f"derive_entry:{e_fresh}",),
        )
        conn.execute(
            "UPDATE entries SET derivation_status = 'running' WHERE id = ?",
            (e_fresh,),
        )

    worker = DerivationWorker(svc)
    rec = worker.recover_stale_running_jobs(now="2026-12-13T10:16:40+08:00")
    assert rec["stale_after_seconds"] == 900
    assert rec["recovered_count"] == 1

    with svc.db.read_conn() as conn:
        stale_job = conn.execute(
            "SELECT status FROM jobs WHERE dedup_key = ?", (f"derive_entry:{e_stale}",)
        ).fetchone()
        fresh_job = conn.execute(
            "SELECT status FROM jobs WHERE dedup_key = ?", (f"derive_entry:{e_fresh}",)
        ).fetchone()
        stale_ent = conn.execute("SELECT derivation_status FROM entries WHERE id = ?", (e_stale,)).fetchone()
        fresh_ent = conn.execute("SELECT derivation_status FROM entries WHERE id = ?", (e_fresh,)).fetchone()
    assert stale_job["status"] == "pending"
    assert stale_ent["derivation_status"] == "pending"
    assert fresh_job["status"] == "running"
    assert fresh_ent["derivation_status"] == "running"


def test_worker_conflict_detection_exception_isolated_from_derive_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _make_service(tmp_path)
    eid = svc.ink(
        "diary",
        [{"content": "冲突检测抛异常时绝不能连坐已成功落盘的派生。", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
        server_received_at="2026-12-10T10:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated conflict LLM outage")

    monkeypatch.setattr(worker_mod, "detect_and_record_conflicts", _boom)

    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())
    res = worker.run_once(now="2026-12-10T10:05:00+08:00")
    assert res is not None
    assert res["status"] == "done"
    assert res["outcome"]["action"] == "derived"
    assert "RuntimeError" in res["outcome"]["conflict_error"]

    with svc.db.read_conn() as conn:
        ent = conn.execute("SELECT derivation_status FROM entries WHERE id = ?", (eid,)).fetchone()
        job = conn.execute("SELECT status FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid}",)).fetchone()
    assert ent["derivation_status"] == "ready"
    assert job["status"] == "done"


def test_embedded_worker_daemon_thread_drains_and_shuts_down_cleanly(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, auth_tokens=["emb-tok-123"])
    eid = svc.ink(
        "diary",
        [{"content": "内置后台线程自动拉取并完成派生任务。", "sensitivity": "light"}],
        occurred_start="2026-12-10T09:00:00+08:00",
        server_received_at="2026-12-10T09:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]

    # Default create_app keeps embedded worker OFF for unit tests
    app_default = create_app(svc)
    with TestClient(app_default):
        assert app_default.state.embedded_worker_thread is None

    # Enabled embedded worker runs in a daemon thread, drains queue, and joins cleanly on shutdown
    app_enabled = create_app(
        svc,
        enable_embedded_worker=True,
        embedded_worker_poll_interval=0.05,
        embedded_worker_maintenance_interval=60.0,
    )
    with TestClient(app_enabled):
        thread = app_enabled.state.embedded_worker_thread
        assert thread is not None
        assert thread.daemon is True
        deadline = time.monotonic() + 5.0
        status = "pending"
        while time.monotonic() < deadline:
            with svc.db.read_conn() as conn:
                status = conn.execute(
                    "SELECT derivation_status FROM entries WHERE id = ?", (eid,)
                ).fetchone()["derivation_status"]
            if status == "ready":
                break
            time.sleep(0.05)
        assert status == "ready"

    assert not thread.is_alive()


# ---------------------------------------------------------------------------
# P0-3: wake MCP slimming, Prompt Cache key order, fallback cap, lazy_seal=False default
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wake_mcp_slim_prompt_cache_key_order_fallback_cap_and_lazy_seal_default(
    tmp_path: Path,
) -> None:
    svc = _make_service(tmp_path)
    # Seed overdue past day (2026-12-08) AND 14 un-derived today entries (2026-12-10)
    svc.ink(
        "diary",
        [{"content": "前天未封账日记：验证默认 lazy_seal=False 绝不阻塞封账。", "sensitivity": "light"}],
        occurred_start="2026-12-08T10:00:00+08:00",
        server_received_at="2026-12-08T10:00:00+08:00",
        enqueue_summary=False,
    )
    for i in range(14):
        svc.ink(
            "diary",
            [{"content": f"今日未派生兜底片段编号_{i:02d}", "sensitivity": "light"}],
            occurred_start=f"2026-12-10T{8 + (i // 2):02d}:{(i % 2) * 30:02d}:00+08:00",
            server_received_at=f"2026-12-10T{8 + (i // 2):02d}:{(i % 2) * 30:02d}:00+08:00",
            enqueue_summary=False,
        )

    now_str = "2026-12-10T22:00:00+08:00"
    w = svc.wake(mode="day", now=now_str)

    # 1. Default lazy_seal=False did NOT synchronously seal 2026-12-08
    with svc.db.read_conn() as conn:
        sealed_row = conn.execute(
            "SELECT status FROM summaries WHERE granularity='day' AND period_key='2026-12-08' AND track='light'"
        ).fetchone()
    assert sealed_row is None or sealed_row["status"] != "sealed"

    # 2. Prompt Cache key order: static_text & rendered_text strictly precede current_time & current_business_date
    keys = list(w.keys())
    assert keys.index("static_text") < keys.index("current_time")
    assert keys.index("rendered_text") < keys.index("current_time")
    assert keys.index("rendered_text") < keys.index("current_business_date")

    # 3. today's fallback_snippets capped to latest 10 entries (separate from unsealed past day 2026-12-08)
    today_fallbacks = [fb for fb in w["fallback_snippets"] if fb["date"] == "2026-12-10"]
    assert len(today_fallbacks) == 10
    contents = [fb["snippet"] for fb in today_fallbacks]
    assert any("编号_13" in c for c in contents)
    assert not any("编号_00" in c for c in contents)

    # 4. MCP wake strictly slimmed to ["mode", "rendered_text", "truncated"]
    mcp = create_mcp_server(svc)
    mcp_res = await mcp.call_tool("wake", {"mode": "day", "now": now_str})
    raw_text = mcp_res.content[0].text
    parsed = json.loads(raw_text)
    assert list(parsed.keys()) == ["mode", "rendered_text", "truncated"]
    assert raw_text.index('"rendered_text"') < raw_text.index('"truncated"')
    assert "static_text" not in parsed and "dynamic_text" not in parsed


# ---------------------------------------------------------------------------
# P0-4: undo_entry guard/wordlist/tokenizer, 1.5-phase idempotency 409, exporter cleanup & Win names
# ---------------------------------------------------------------------------


def test_undo_entry_dark_guards_wordlist_and_light_boot_tokenizer_sync(tmp_path: Path) -> None:
    wl_path = tmp_path / "wordlist.json"
    wl_path.write_text(
        json.dumps({"terms": ["禁忌暗词测试"], "whitelist": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    svc = _make_service(tmp_path, sensitive_wordlist_path=wl_path)

    # A. Declassify guard on undo_entry (v1 light -> set_sensitivity dark v2 -> undo back to v1)
    e1 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "最初普通文本内容", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
    )
    svc.mend("set_sensitivity", entry_id=e1["entry_id"], sensitivity="dark")
    # Without include_dark=True -> hidden as 404 (zero dark existence leak)
    with pytest.raises(NotFoundError) as exc_nf:
        svc.mend("undo_entry", entry_id=e1["entry_id"], expected_version=2, target_version=1)
    assert exc_nf.value.code == "entry_not_found"
    # With include_dark=True but without reason -> rejected before preview
    with pytest.raises(ValidationError) as exc_r:
        svc.mend(
            "undo_entry",
            entry_id=e1["entry_id"],
            expected_version=2,
            target_version=1,
            confirm_declassify=True,
            include_dark=True,
        )
    assert exc_r.value.code == "reason_required"
    # Stage 1 preview + Stage 2 confirm_token -> succeeds
    undo_s1 = svc.mend(
        "undo_entry",
        entry_id=e1["entry_id"],
        expected_version=2,
        target_version=1,
        confirm_declassify=True,
        reason="confirmed safe",
        include_dark=True,
    )
    assert undo_s1["requires_confirmation"] is True
    ok_undo = svc.mend(
        "undo_entry",
        entry_id=e1["entry_id"],
        expected_version=2,
        target_version=1,
        reason="confirmed safe",
        confirm_token=undo_s1["confirm_token"],
        include_dark=True,
    )
    assert ok_undo["has_dark"] is False

    # B. Remove dark guard on undo_entry (v1 light -> edit adds dark seg_2 -> undo to v1)
    e2 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "第一段明区", "sensitivity": "light"}],
        occurred_start="2026-12-10T11:00:00+08:00",
    )
    svc.mend(
        "edit_entry",
        entry_id=e2["entry_id"],
        expected_version=1,
        segments=[
            {"seg_id": "s1", "content": "第一段明区", "sensitivity": "light"},
            {"seg_id": "s2", "content": "新增暗区片段", "sensitivity": "dark"},
        ],
    )
    with pytest.raises(PermissionDeniedError) as exc_rm_dark:
        svc.mend("undo_entry", entry_id=e2["entry_id"], expected_version=2, target_version=1)
    assert exc_rm_dark.value.code == "dark_access_required"
    rm_s1 = svc.mend(
        "undo_entry",
        entry_id=e2["entry_id"],
        expected_version=2,
        target_version=1,
        confirm_remove_dark=True,
        include_dark=True,
    )
    assert rm_s1["requires_confirmation"] is True
    ok_rm = svc.mend(
        "undo_entry",
        entry_id=e2["entry_id"],
        expected_version=2,
        target_version=1,
        confirm_token=rm_s1["confirm_token"],
        include_dark=True,
    )
    assert ok_rm["has_dark"] is False

    # C. Explicit wordlist re-runs during undo_entry even if old revision was marked light
    e3 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "旧版含敏感词", "sensitivity": "light"}],
        occurred_start="2026-12-10T12:00:00+08:00",
    )
    svc.mend(
        "edit_entry",
        entry_id=e3["entry_id"],
        expected_version=1,
        segments=[{"seg_id": "s1", "content": "新版已改写", "sensitivity": "light"}],
    )
    # Simulate v1 revision predating wordlist addition
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entry_revisions SET raw_segments_json = ? WHERE entry_id = ? AND version = 1",
            (
                json.dumps(
                    [
                        {
                            "seg_id": "s1",
                            "content": "这里包含禁忌暗词测试需要强制升暗",
                            "sensitivity": "light",
                            "verbatim": False,
                            "playful": False,
                            "keep_longer": False,
                        }
                    ],
                    ensure_ascii=False,
                ),
                e3["entry_id"],
            ),
        )
    wl_res = svc.mend("undo_entry", entry_id=e3["entry_id"], expected_version=2, target_version=1)
    assert wl_res["has_dark"] is True
    assert any(item["seg_id"] == "s1" for item in wl_res["auto_upgraded_segments"])

    # D. Restoring light boot calls sync_light_boot_tokenizer()
    b_res = svc.ink(
        "boot",
        target_id="boot:profile",
        segments=[{"seg_id": "s1", "content": "专名：「星渊航标」", "sensitivity": "light"}],
        occurred_start="2026-12-01T10:00:00+08:00",
    )
    svc.mend(
        "edit_entry",
        entry_id=b_res["entry_id"],
        expected_version=1,
        segments=[{"seg_id": "s1", "content": "已清空专名", "sensitivity": "light"}],
    )
    called = {"count": 0}
    orig_sync = svc.sync_light_boot_tokenizer

    def _spy_sync() -> list[str]:
        called["count"] += 1
        return orig_sync()

    svc.sync_light_boot_tokenizer = _spy_sync  # type: ignore[method-assign]
    svc.mend("undo_entry", entry_id=b_res["entry_id"], expected_version=2, target_version=1)
    assert called["count"] == 1


def test_phase15_four_idempotency_keys_dark_to_light_409_zero_leak(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    now_str = "2026-12-10T10:00:00+08:00"

    # 1. bookmark(upsert)
    bm = svc.bookmark(
        "upsert",
        title="暗区书签秘密",
        kind="since",
        sensitivity="dark",
        idempotency_key="idem-bm-dark",
        now=now_str,
    )
    bm_id = bm["bookmark"]["id"]
    with pytest.raises(ConflictError) as e_bm:
        svc.bookmark(
            "upsert",
            title="暗区书签秘密",
            kind="since",
            sensitivity="light",
            idempotency_key="idem-bm-dark",
            now=now_str,
        )
    assert e_bm.value.status_code == 409
    assert "existing_bookmark_id" not in e_bm.value.details
    assert bm_id not in str(e_bm.value.details)

    # 2. bookmark(append_log)
    log_res = svc.bookmark(
        "append_log",
        bookmark_id=bm_id,
        content="暗区打卡日志",
        sensitivity="dark",
        idempotency_key="idem-log-dark",
        include_dark=True,
        now=now_str,
    )
    log_id = log_res["appended_log"]["id"]
    with pytest.raises(ConflictError) as e_log:
        svc.bookmark(
            "append_log",
            bookmark_id=bm_id,
            content="暗区打卡日志",
            sensitivity="light",
            idempotency_key="idem-log-dark",
            now=now_str,
        )
    assert e_log.value.status_code == 409
    assert "existing_log_id" not in e_log.value.details
    assert log_id not in str(e_log.value.details)

    # 3. remind(upsert)
    rem = svc.remind(
        "upsert",
        title="暗区提醒秘密",
        due_at="2026-12-12T10:00:00+08:00",
        sensitivity="dark",
        idempotency_key="idem-rem-dark",
        now=now_str,
    )
    rem_id = rem["reminder"]["id"]
    with pytest.raises(ConflictError) as e_rem:
        svc.remind(
            "upsert",
            title="暗区提醒秘密",
            due_at="2026-12-12T10:00:00+08:00",
            sensitivity="light",
            idempotency_key="idem-rem-dark",
            now=now_str,
        )
    assert e_rem.value.status_code == 409
    assert "existing_reminder_id" not in e_rem.value.details
    assert rem_id not in str(e_rem.value.details)

    # 4. postcard(write)
    pc = svc.postcard(
        "write",
        channel="talk",
        content="暗区明信片秘密",
        sensitivity="dark",
        idempotency_key="idem-pc-dark",
        now=now_str,
    )
    pc_id = pc["postcard"]["id"]
    with pytest.raises(ConflictError) as e_pc:
        svc.postcard(
            "write",
            channel="talk",
            content="暗区明信片秘密",
            sensitivity="light",
            idempotency_key="idem-pc-dark",
            now=now_str,
        )
    assert e_pc.value.status_code == 409
    assert "existing_postcard_id" not in e_pc.value.details
    assert pc_id not in str(e_pc.value.details)


def test_exporter_cleans_stale_md_and_escapes_windows_reserved_names(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    e_day = svc.ink(
        "diary",
        [{"content": "即将改暗的明区日记内容", "sensitivity": "light"}],
        occurred_start="2026-12-09T10:00:00+08:00",
    )
    for reserved in ("CON", "nul", "COM1", "lpt9.notes"):
        svc.ink(
            "topic",
            target_id=f"topic:{reserved}",
            segments=[{"content": f"Windows 保留名测试 {reserved}", "sensitivity": "light"}],
            occurred_start="2026-12-09T11:00:00+08:00",
        )

    out_dir = tmp_path / "md_export"
    res1 = export_markdown(svc, out_dir, include_dark=True)
    assert (out_dir / "light" / "diary" / "2026-12-09.md").exists()
    topic_names = {Path(p).name for p in res1["light"]["topic_files"]}
    assert "_CON.md" in topic_names
    assert "_nul.md" in topic_names
    assert "_COM1.md" in topic_names
    assert "_lpt9.notes.md" in topic_names

    # Reclassify diary to dark -> re-export MUST delete stale light/diary/2026-12-09.md!
    svc.mend("set_sensitivity", entry_id=e_day["entry_id"], sensitivity="dark", now="2026-12-15T10:00:00+08:00")
    res2 = export_markdown(svc, out_dir, include_dark=True)
    assert not (out_dir / "light" / "diary" / "2026-12-09.md").exists()
    assert any("2026-12-09.md" in p for p in res2["light"]["removed_stale_files"])
    assert (out_dir / "dark" / "diary" / "2026-12-09.md").exists()


# ---------------------------------------------------------------------------
# P0-5: Unfinished natural week never sealed + stale day aborts week seal + <think> strip
# ---------------------------------------------------------------------------


def test_unfinished_week_never_sealed_and_stale_day_aborts_week_seal(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    # 2026-12-10 is Thursday of 2026-W50 (ends Sunday 2026-12-13)
    svc.ink(
        "diary",
        [{"content": "未完结自然周日记内容", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
        server_received_at="2026-12-10T10:00:00+08:00",
    )

    # Writing on 2026-12-10 must NOT enqueue a weekly summary job for ongoing 2026-W50
    with svc.db.read_conn() as conn:
        w50_jobs = conn.execute(
            "SELECT * FROM jobs WHERE dedup_key LIKE 'refresh_summary:week:2026-W50:%'"
        ).fetchall()
        w50_rows = conn.execute(
            "SELECT * FROM summaries WHERE granularity='week' AND period_key='2026-W50'"
        ).fetchall()
    assert w50_jobs == []
    assert w50_rows == []

    # Calling generate_week_summary while current_business_date <= 2026-12-13 skips without LLM
    llm_calls = {"count": 0}

    class _CountingLLM(RuleBasedLLMProvider):
        def summarize_week(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            llm_calls["count"] += 1
            return super().summarize_week(*args, **kwargs)

    skip_res = generate_week_summary(
        svc.db,
        week_key="2026-W50",
        track="light",
        llm_provider=_CountingLLM(),
        current_business_date="2026-12-13",
        now_str="2026-12-13T18:00:00+08:00",
    )
    assert skip_res["status"] == "skipped"
    assert skip_res["skipped"] is True
    assert skip_res["reason"] == "week_not_finished"
    assert llm_calls["count"] == 0

    # Finished week (2026-W49: 2026-11-30..2026-12-06) with a concurrent stale day mutation aborts week seal
    e_w49 = svc.ink(
        "diary",
        [{"content": "W49周二原始内容", "sensitivity": "light"}],
        occurred_start="2026-12-01T10:00:00+08:00",
        server_received_at="2026-12-01T10:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]

    mutated = {"done": False}

    class _StaleDayLLM(RuleBasedLLMProvider):
        def summarize_day(self, entries_text: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            diary_date = kwargs.get("diary_date")
            if diary_date == "2026-12-01" and not mutated["done"]:
                mutated["done"] = True
                svc.mend(
                    "patch_entry",
                    entry_id=e_w49,
                    expected_version=1,
                    patches=[{"old_text": "W49周二原始内容", "new_text": "W49周二并发改写内容"}],
                    now="2026-12-10T10:00:00+08:00",
                )
            return super().summarize_day(entries_text, *args, **kwargs)

    aborted = generate_week_summary(
        svc.db,
        week_key="2026-W49",
        track="light",
        llm_provider=_StaleDayLLM(),
        auto_seal_days=True,
        current_business_date="2026-12-10",
        now_str="2026-12-10T10:00:05+08:00",
    )
    assert aborted["stale_discarded"] is True
    assert aborted["requeued"] is True
    assert aborted["aborted_on_day"] == "2026-12-01"
    with svc.db.read_conn() as conn:
        w49 = conn.execute(
            "SELECT status FROM summaries WHERE granularity='week' AND period_key='2026-W49' AND track='light'"
        ).fetchone()
    assert w49 is not None and w49["status"] == "dirty"


def test_providers_think_stripping_sumprod_and_700_char_split() -> None:
    raw = '<think>\nLet me reason about {"fake": 1}...\n</think>\n```json\n{"parts": ["真正结果"]}\n```'
    assert _extract_json_payload(raw) == {"parts": ["真正结果"]}

    sim = cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert math.isclose(sim, 1.0, rel_tol=1e-6)
    assert hasattr(math, "sumprod")

    # 620-char single block stays in 1 chunk with new 700-char default (previously split at 400)
    text_620 = "这是一句完整场景记录用于测试七百字切片粒度。" * 28  # 22 * 28 = 616 chars
    chunks = rule_split_segment(text_620)
    assert len(chunks) == 1
    assert RuleBasedLLMProvider().split_max_chars == 700


# ---------------------------------------------------------------------------
# P0-6: FTS stopwords & long colloquial OR, boot custom dict hygiene, vector 0-recall & outside read_conn
# ---------------------------------------------------------------------------


def test_fts_stopwords_long_or_custom_dict_hygiene_and_vector_outside_read_conn(tmp_path: Path) -> None:
    tok = ChineseTokenizer(isolated=True)
    # Long colloquial query (>= 4 content terms) filters stopwords and joins with OR
    q = "我还记得我们上次在杭州西湖旁边买桂花拿铁咖啡的时候聊了开源记忆库"
    fts_expr = tok.escape_fts_query(q)
    assert " OR " in fts_expr
    assert '"我们"' not in fts_expr
    assert '"还记得"' not in fts_expr

    # Custom term extractor rejects prose rules & long clauses after colons
    boot_text = (
        "相处规矩：直接说人话不写套话总结，绝不编造工具调用结果。\n"
        "昵称：小晴、星河\n"
        "常用项目：「Rosemary」"
    )
    extracted = extract_custom_terms_from_text(boot_text)
    assert "Rosemary" in extracted
    assert "小晴" in extracted
    assert not any("直接说人话" in t for t in extracted)

    # Vector min_vector_similarity 0-recall gate & embed_texts strictly outside db.read_conn()
    svc = _make_service(tmp_path, min_vector_similarity=0.80)
    e = svc.ink(
        "diary",
        [{"content": "量子力学与黑洞热力学笔记", "sensitivity": "light"}],
        occurred_start="2026-12-01T10:00:00+08:00",
        enqueue_summary=False,
    )
    pid = e["part_ids"][0]
    with svc.db.write_tx() as conn:
        conn.execute(
            "INSERT INTO part_embeddings(part_id, model_name, dim, vector) VALUES (?, ?, ?, ?)",
            (pid, "test-vec-m", 2, pack_vector([1.0, 0.0])),
        )

    read_conn_depth = {"active": 0}
    orig_read_conn = svc.db.read_conn

    from contextlib import contextmanager

    @contextmanager
    def _tracked_read_conn() -> Any:
        read_conn_depth["active"] += 1
        try:
            with orig_read_conn() as c:
                yield c
        finally:
            read_conn_depth["active"] -= 1

    svc.db.read_conn = _tracked_read_conn  # type: ignore[method-assign]

    class _CheckingEmbedder:
        model_name = "test-vec-m"
        depth_seen: int | None = None

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.depth_seen = read_conn_depth["active"]
            # Low similarity (~0.20) to [1.0, 0.0]
            return [[0.2, 0.98] for _ in texts]

    emb = _CheckingEmbedder()
    svc.embed_provider = emb  # type: ignore[assignment]

    # Below 0.80 floor + zero lexical overlap -> strictly 0 recall!
    zero_res = svc.recall("今天晚饭吃什么好呢", mode="hybrid", limit=5)
    assert emb.depth_seen == 0, "embed_texts MUST execute outside db.read_conn()"
    assert zero_res["used_vector"] is True
    assert zero_res["total"] == 0
    assert zero_res["results"] == []

    # Lowering min_vector_similarity to 0.15 surfaces the part
    hit_res = svc.recall("今天晚饭吃什么好呢", mode="hybrid", limit=5, min_vector_similarity=0.15)
    assert hit_res["total"] == 1
    assert hit_res["results"][0]["part_id"] == pid

    # Watermark cache avoids reparsing unchanged light boot
    with svc.db.read_conn() as conn:
        first_terms = load_light_boot_custom_terms(conn, svc.tokenizer)
        second_terms = load_light_boot_custom_terms(conn, svc.tokenizer)
    assert first_terms == second_terms


# ---------------------------------------------------------------------------
# P0-7: migrate_ob 4 high-risk fixes
# ---------------------------------------------------------------------------


def test_migrate_ob_four_hardening_fixes(tmp_path: Path) -> None:
    # 1. Unix sec/ms timestamp parsing
    assert _parse_ob_timestamp(1765353600, user_tz="Asia/Shanghai") is not None
    assert _parse_ob_timestamp(1765353600000, user_tz="Asia/Shanghai") == _parse_ob_timestamp(
        1765353600, user_tz="Asia/Shanghai"
    )
    assert _parse_ob_timestamp("1765353600000", user_tz="Asia/Shanghai") is not None
    assert _parse_ob_timestamp(True, user_tz="Asia/Shanghai") is None

    buckets = [
        # Identical content with DIFFERENT ob_ids -> allow_duplicate=True must keep BOTH!
        {
            "id": "ob_dup_a",
            "kind": "diary",
            "content": "完全相同的一句话，用于验证迁移不被5分钟窗口误吞。",
            "sensitivity": "light",
            "created_at": 1765353600,  # Unix seconds -> 2025-12-10
        },
        {
            "id": "ob_dup_b",
            "kind": "diary",
            "content": "完全相同的一句话，用于验证迁移不被5分钟窗口误吞。",
            "sensitivity": "light",
            "created_at": 1765353600000,  # Unix ms -> same day
        },
        # Undated bucket -> 1970-01-01 fallback, NOT today's diary, skips recent 35d summary
        {
            "id": "ob_undated",
            "kind": "diary",
            "content": "缺失时间戳的旧桶内容",
            "sensitivity": "light",
        },
        # Soft-deleted buckets -> MUST be skipped
        {
            "id": "ob_del_1",
            "kind": "diary",
            "content": "软删记录1不应复活",
            "deleted_at": "2026-11-01T10:00:00+08:00",
        },
        {
            "id": "ob_del_2",
            "kind": "diary",
            "content": "软删记录2不应复活",
            "is_deleted": True,
        },
        {
            "id": "ob_del_3",
            "kind": "diary",
            "content": "软删记录3不应复活",
            "status": "deleted",
        },
        # Unmarked pinned bucket -> dry-run highlights boot_intimate_conservative_dark_ids warning
        {
            "id": "ob_pin_unmarked",
            "kind": "pinned",
            "title": "未标密级的置顶桶",
            "content": "请人工核对是否应进 boot:intimate",
        },
    ]
    src = tmp_path / "ob_hardening.json"
    src.write_text(json.dumps(buckets, ensure_ascii=False), encoding="utf-8")

    now_str = "2026-12-13T12:00:00+08:00"
    cfg = RosemaryConfig(db_path=tmp_path / "mig.db", user_tz="Asia/Shanghai", day_cutoff="00:00")
    dry = dry_run_ob_migration(src, cfg, now=now_str)
    assert dry["undated_fallback_date"] == OB_UNDATED_FALLBACK_DATE
    assert len(dry["anomalies"]["soft_deleted_skipped"]) == 3
    assert dry["routing_counts"]["skipped"] == 3
    assert dry["estimated_derivation"]["recent_35d_summary_days"] == 0
    highlights = dry["manual_review_highlights"]
    assert highlights["requires_review"] is True
    assert "ob_pin_unmarked" in highlights["boot_merge_plan"]["boot_intimate_conservative_dark_ids"]
    assert highlights["conservative_dark"]["count"] >= 1

    # Resumable vector backfill: fail on 2nd batch first run, succeed on re-run filling only remaining parts
    svc = RosemaryService(cfg)

    class _FlakyEmbedder:
        model_name = "resume-embed-v1"

        def __init__(self) -> None:
            self.calls = 0
            self.should_fail_second = True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            if self.should_fail_second and self.calls == 2:
                raise RuntimeError("429 Too Many Requests")
            return [[1.0, 0.5] for _ in texts]

    flaky = _FlakyEmbedder()
    with pytest.raises(RuntimeError, match="429"):
        run_ob_migration(svc, src, split_mode="rule", embed_provider=flaky, embed_batch_size=1, now=now_str)

    # First batch (1 part) already committed; verify both duplicate ob_ids exist and undated went to 1970-01-01
    with svc.db.read_conn() as conn:
        emb_before = int(
            conn.execute("SELECT COUNT(*) FROM part_embeddings WHERE model_name='resume-embed-v1'").fetchone()[0]
        )
        dup_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM entries WHERE idempotency_key IN ('ob_migrate:ob_dup_a', 'ob_migrate:ob_dup_b')"
            ).fetchone()[0]
        )
        undated_doc = conn.execute(
            """
            SELECT d.diary_date FROM entries e JOIN documents d ON d.id = e.doc_id
            WHERE e.idempotency_key = 'ob_migrate:ob_undated'
            """
        ).fetchone()
        del_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM entries WHERE idempotency_key LIKE 'ob_migrate:ob_del_%'"
            ).fetchone()[0]
        )
    assert emb_before == 1
    assert dup_cnt == 2
    assert undated_doc is not None and undated_doc["diary_date"] == OB_UNDATED_FALLBACK_DATE
    assert del_cnt == 0

    # Resume migration: 0 newly imported, 4 deduplicated, ONLY remaining 3 parts embedded!
    flaky.should_fail_second = False
    calls_before_resume = flaky.calls
    res2 = run_ob_migration(svc, src, split_mode="rule", embed_provider=flaky, embed_batch_size=1, now=now_str)
    assert res2["imported"] == 0
    assert res2["deduplicated"] == 4
    assert res2["embedded_parts"] == 3
    assert flaky.calls - calls_before_resume == 3


# ---------------------------------------------------------------------------
# P1-1: Conflicts config switch, vector threshold, and FTS fallback
# ---------------------------------------------------------------------------


def test_conflicts_config_switch_vector_threshold_and_fts_fallback(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, conflict_detection_enabled=False, conflict_min_similarity=0.80)
    e_old = svc.ink(
        "diary",
        [{"content": "我目前住在上海浦东新区。", "sensitivity": "light"}],
        occurred_start="2026-11-01T10:00:00+08:00",
        enqueue_summary=False,
    )
    e_new = svc.ink(
        "diary",
        [{"content": "我现在已经搬到杭州西湖区居住了。", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
        enqueue_summary=False,
    )
    p_old = e_old["part_ids"][0]
    p_new = e_new["part_ids"][0]

    # 1. Switch disabled -> 0 conflicts
    disabled_res = detect_and_record_conflicts(
        svc.db,
        tokenizer=svc.tokenizer,
        entry_id=e_new["entry_id"],
        new_part_ids=[p_new],
        llm_provider=RuleBasedLLMProvider(),
        allow_external_dark_derivation=True,
        now_str="2026-12-10T10:05:00+08:00",
        config=svc.config,
    )
    assert disabled_res == []

    # 2. Vector primary channel: low similarity (< 0.80) produces 0 conflicts; high similarity (>= 0.80) triggers!
    with svc.db.write_tx() as conn:
        conn.execute(
            "INSERT INTO part_embeddings(part_id, model_name, dim, vector) VALUES (?, ?, ?, ?)",
            (p_old, "cfl-m", 2, pack_vector([1.0, 0.0])),
        )
        conn.execute(
            "INSERT INTO part_embeddings(part_id, model_name, dim, vector) VALUES (?, ?, ?, ?)",
            (p_new, "cfl-m", 2, pack_vector([0.2, 0.98])),  # sim ~ 0.20 < 0.80
        )

    low_res = detect_and_record_conflicts(
        svc.db,
        tokenizer=svc.tokenizer,
        entry_id=e_new["entry_id"],
        new_part_ids=[p_new],
        llm_provider=RuleBasedLLMProvider(),
        allow_external_dark_derivation=True,
        now_str="2026-12-10T10:05:00+08:00",
        embed_model_name="cfl-m",
        conflict_min_similarity=0.80,
        conflict_detection_enabled=True,
    )
    assert low_res == []

    # Raise vector similarity >= 0.80 -> detects conflict
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE part_embeddings SET vector = ? WHERE part_id = ? AND model_name = ?",
            (pack_vector([0.99, 0.14]), p_new, "cfl-m"),
        )
    high_res = detect_and_record_conflicts(
        svc.db,
        tokenizer=svc.tokenizer,
        entry_id=e_new["entry_id"],
        new_part_ids=[p_new],
        llm_provider=RuleBasedLLMProvider(),
        allow_external_dark_derivation=True,
        now_str="2026-12-10T10:05:00+08:00",
        embed_model_name="cfl-m",
        conflict_min_similarity=0.80,
        conflict_detection_enabled=True,
    )
    assert len(high_res) == 1

    # 3. No vectors (embed_model_name=None) -> falls back to stopword-filtered FTS Top 2
    e_old2 = svc.ink(
        "diary",
        [{"content": "平时习惯喝拿铁咖啡提神。", "sensitivity": "light"}],
        occurred_start="2026-11-05T10:00:00+08:00",
        enqueue_summary=False,
    )
    e_new2 = svc.ink(
        "diary",
        [{"content": "现在完全不喝拿铁咖啡了，改喝乌龙茶。", "sensitivity": "light"}],
        occurred_start="2026-12-11T10:00:00+08:00",
        enqueue_summary=False,
    )
    fts_res = detect_and_record_conflicts(
        svc.db,
        tokenizer=svc.tokenizer,
        entry_id=e_new2["entry_id"],
        new_part_ids=e_new2["part_ids"],
        llm_provider=RuleBasedLLMProvider(),
        allow_external_dark_derivation=True,
        now_str="2026-12-11T10:05:00+08:00",
        embed_model_name=None,
        conflict_detection_enabled=True,
    )
    assert len(fts_res) >= 1
    assert fts_res[0]["existing_part_id"] == e_old2["part_ids"][0]


# ---------------------------------------------------------------------------
# P1-3: Flashback diary-only default & empty pool returns []
# ---------------------------------------------------------------------------


def test_flashback_diary_only_default_and_empty_pool_returns_empty(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    # Only an old topic and a recent diary (within 7 days) exist -> flashback MUST return []!
    svc.ink(
        "topic",
        target_id="topic:python-notes",
        segments=[{"content": "旧代码主题笔记绝对不能被默认闪回抽到。", "sensitivity": "light"}],
        occurred_start="2026-10-01T10:00:00+08:00",
        enqueue_summary=False,
    )
    svc.ink(
        "diary",
        [{"content": "近3天内的日记不能在空池时被硬抽。", "sensitivity": "light"}],
        occurred_start="2026-12-11T10:00:00+08:00",
        enqueue_summary=False,
    )

    empty_fb = svc.recall(mode="flashback", limit=3, flashback_seed=42, now="2026-12-13T10:00:00+08:00")
    assert empty_fb["total"] == 0
    assert empty_fb["results"] == []

    # Add an old diary (>7d ago) -> flashback returns ONLY the diary, still excluding topic
    old_diary = svc.ink(
        "diary",
        [{"content": "十一月一起看银杏的老日记。", "sensitivity": "light"}],
        occurred_start="2026-11-15T10:00:00+08:00",
        enqueue_summary=False,
    )
    fb = svc.recall(mode="flashback", limit=5, flashback_seed=42, now="2026-12-13T10:00:00+08:00")
    assert fb["total"] == 1
    assert fb["results"][0]["entry_id"] == old_diary["entry_id"]
    assert fb["results"][0]["doc_type"] == "diary"


# ---------------------------------------------------------------------------
# P1-2, P1-3, P1-5: /recall-hook notice, date_hints supplement, CC/TG hooks & TG flashback
# ---------------------------------------------------------------------------


def test_recall_hook_notice_and_explicit_past_date_supplement(tmp_path: Path) -> None:
    assert "合适就自然提起，不合适可直接忽略" in RECALL_HOOK_NOTICE
    assert "追问旧事若本轮未查到，坦诚翻不到，不要硬编" in RECALL_HOOK_NOTICE

    # Pure-regex date_hints unit tests (ref = Sunday 2026-12-13, cutoff = 2026-12-09)
    assert extract_explicit_past_date("看下 2026-11-20 的记录", reference_date=date(2026, 12, 13), cutoff_date=date(2026, 12, 9)) == "2026-11-20"
    assert extract_explicit_past_date("11月5号发生了啥", reference_date=date(2026, 12, 13), cutoff_date=date(2026, 12, 9)) == "2026-11-05"
    assert extract_explicit_past_date("上周三去哪了", reference_date=date(2026, 12, 13), cutoff_date=date(2026, 12, 9)) == "2026-12-02"
    # Date <= cutoff_date (and < ref) matches; date > cutoff_date returns None
    assert extract_explicit_past_date("2026-12-09 的事", reference_date=date(2026, 12, 13), cutoff_date=date(2026, 12, 9)) == "2026-12-09"
    assert extract_explicit_past_date("2026-12-10 的事", reference_date=date(2026, 12, 13), cutoff_date=date(2026, 12, 9)) is None
    assert extract_explicit_past_date("2026-12-12 的事", reference_date=date(2026, 12, 13), cutoff_date=date(2026, 12, 9)) is None

    # /recall-hook integration: supplements <= 1 legal snippet obeying light/dark & exclude_entry_ids without hard-filtering main results
    svc = _make_service(tmp_path, auth_tokens=["rh-tok-1"])
    e_date_light = svc.ink(
        "diary",
        [{"content": "十一月二十日去了海边散步吹风。", "sensitivity": "light"}],
        occurred_start="2026-11-20T18:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    e_date_dark = svc.ink(
        "diary",
        [{"content": "暗区日期补充隔离测试内容。", "sensitivity": "dark"}],
        occurred_start="2026-11-18T22:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    e_main = svc.ink(
        "diary",
        [{"content": "十月我们在书店买了手冲咖啡滤纸。", "sensitivity": "light"}],
        occurred_start="2026-10-15T15:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]

    app = create_app(svc)
    headers = {"Authorization": "Bearer rh-tok-1"}
    with TestClient(app) as client:
        # Query mentions both main keyword ("滤纸") and 2026-11-20 -> keeps main hit AND supplements <=1 snippet from 2026-11-20
        r1 = client.post(
            "/recall-hook",
            json={"query": "2026-11-20 那天顺便问下手冲咖啡滤纸", "mode": "light", "limit": 2, "now": "2026-12-13T12:00:00+08:00"},
            headers=headers,
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["date_hint"] == "2026-11-20"
        ids1 = [h["entry_id"] for h in b1["results"]]
        assert e_main in ids1
        assert e_date_light in ids1
        assert sum(1 for h in b1["results"] if "date_hint" in h["matched_via"]) == 1

        # Light mode MUST NOT leak dark-only date 2026-11-18; dark mode CAN surface it
        r_light_dark_date = client.post(
            "/recall-hook",
            json={"query": "2026-11-18 发生了什么", "mode": "light", "now": "2026-12-13T12:00:00+08:00"},
            headers=headers,
        ).json()
        assert r_light_dark_date["results"] == []

        r_dark_date = client.post(
            "/recall-hook",
            json={"query": "2026-11-18 发生了什么", "mode": "dark", "now": "2026-12-13T12:00:00+08:00"},
            headers=headers,
        ).json()
        assert [h["entry_id"] for h in r_dark_date["results"]] == [e_date_dark]

        # exclude_entry_ids suppresses date-hint supplement too
        r_excl = client.post(
            "/recall-hook",
            json={
                "query": "2026-11-20 有什么记录",
                "mode": "light",
                "exclude_entry_ids": [e_date_light],
                "now": "2026-12-13T12:00:00+08:00",
            },
            headers=headers,
        ).json()
        assert r_excl["results"] == []


def test_cc_and_tg_hooks_greeting_filter_bypass_short_concat_ttls_and_tg_flashback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cc_hook = _load_script_module("rosemary_hardening_cc_hook", CC_HOOK_PATH)
    tg_hook = _load_script_module("rosemary_hardening_tg_hook", TG_HOOK_PATH)

    # Default TTLs: CC = 12h, TG = 2h
    assert cc_hook.DEFAULT_SEEN_TTL_SECONDS == 12 * 3600
    assert tg_hook.DEFAULT_SEEN_TTL_SECONDS == 2 * 3600

    # Exact-sentence greeting/action/emotion filter vs recall keyword bypass
    for g in ("早安", "晚安！", "好累", "抱抱", "贴贴", "哈哈", "嗯嗯"):
        assert cc_hook.should_skip_message(g) is True
        assert tg_hook.should_skip_telegram_message(g) is True
        assert tg_hook.is_pure_greeting_or_emotion(g) is True

    # Non-exact sentence or explicit recall keyword MUST bypass
    assert cc_hook.should_skip_message("早安，还记得上次去杭州吗？") is False
    assert tg_hook.should_skip_telegram_message("好累啊，之前说过要早睡") is False
    assert tg_hook.should_skip_telegram_message("上次那个咖啡馆") is False

    # <20 char context concatenation strictly isolated by (chat_id, mode)
    recent_cc = cc_hook.RecentUtteranceCache(tmp_path / "cc_recent.json")
    q_dark_1 = recent_cc.build_query_and_record("暗区私密话题绝对不能串台", chat_id="c1", mode="dark")
    assert q_dark_1 == "暗区私密话题绝对不能串台"
    q_light_1 = recent_cc.build_query_and_record("我们在聊开源记忆库设计", chat_id="c1", mode="light")
    assert q_light_1 == "我们在聊开源记忆库设计"
    q_light_short = recent_cc.build_query_and_record("那个方案后来呢", chat_id="c1", mode="light")
    assert "开源记忆库设计" in q_light_short
    assert "暗区私密话题" not in q_light_short

    # TG greeting flashback: local (chat_id, mode) 24h cooldown + low probability calling POST /api/v1/recall
    captured_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeResp:
        status = 200

        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body, ensure_ascii=False).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 1.5) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8"))
        captured_calls.append((req.full_url, body))
        return _FakeResp(
            {
                "results": [
                    {
                        "entry_id": "ent_fb_1",
                        "doc_slug": "diary:2026-11-01",
                        "content": "十一月在京都散步",
                        "occurred_start": "2026-11-01T18:00:00+08:00",
                        "recorded_tz": "Asia/Shanghai",
                        "created_at": "2026-11-01T18:00:00+08:00",
                    }
                ]
            }
        )

    monkeypatch.setattr(tg_hook.urllib.request, "urlopen", _fake_urlopen)

    t0 = 1_750_000_000.0
    seen_file = tmp_path / "tg_fb_seen.json"
    fb_state = tmp_path / "tg_fb_state.json"

    # Trigger once on greeting with prob=1.0
    out_fb = tg_hook.recall_for_telegram_message(
        "晚安",
        mode="light",
        chat_id=99,
        base_url="http://127.0.0.1:8000",
        token="tok",
        seen_path=seen_file,
        flashback_state_path=fb_state,
        flashback_probability=1.0,
        flashback_rng=random.Random(1),
        now=t0,
    )
    assert "十一月在京都散步" in out_fb
    assert captured_calls[-1][0].endswith("/api/v1/recall")
    assert captured_calls[-1][1]["mode"] == "flashback"
    assert captured_calls[-1][1]["limit"] == 1
    assert captured_calls[-1][1]["include_dark"] is False

    # Within 24h cooldown for (99, light) -> suppressed (0 extra HTTP calls)
    before_n = len(captured_calls)
    out_cd = tg_hook.recall_for_telegram_message(
        "早安",
        mode="light",
        chat_id=99,
        base_url="http://127.0.0.1:8000",
        token="tok",
        seen_path=seen_file,
        flashback_state_path=fb_state,
        flashback_probability=1.0,
        now=t0 + 3600,
    )
    assert out_cd == ""
    assert len(captured_calls) == before_n

    # Separate mode (99, dark) has independent cooldown and sets include_dark=True
    out_dark = tg_hook.recall_for_telegram_message(
        "晚安",
        mode="dark",
        chat_id=99,
        base_url="http://127.0.0.1:8000",
        token="tok",
        seen_path=seen_file,
        flashback_state_path=fb_state,
        flashback_probability=1.0,
        now=t0 + 3600,
    )
    assert "十一月在京都散步" in out_dark
    assert captured_calls[-1][1]["include_dark"] is True


# ---------------------------------------------------------------------------
# P1-6 & P0-4 CLI: Hot backup startup cleanup, streaming completion gate, trusted proxies, serve log redaction
# ---------------------------------------------------------------------------


def test_backup_startup_cleanup_aborted_stream_and_trusted_proxy_ip(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    # 1. Startup cleanup removes residual plaintext temp files under .backup_tmp/
    stale_dir = tmp_path / ".backup_tmp"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_file = stale_dir / "rosemary_crash_leftover.db"
    stale_file.write_bytes(b"stale-plaintext-snapshot")

    app = create_app(svc)
    with TestClient(app):
        assert not stale_file.exists()

    # Helper directly cleans specified temp_dir too
    leftover2 = stale_dir / "leftover2.db"
    leftover2.write_bytes(b"abc")
    removed = cleanup_stale_temp_snapshots(svc.db)
    assert leftover2 in removed
    assert not leftover2.exists()

    # 2. Aborted stream unlinks temp file and NEVER triggers record_backup_success()
    mgr = HotBackupManager(temp_dir=stale_dir)
    art_abort = mgr.create_snapshot_file(svc.db, record_success=False)
    gen = iter_snapshot_and_cleanup(art_abort.path, chunk_size=64, on_complete=svc.record_backup_success)
    first_chunk = next(gen)
    assert len(first_chunk) > 0
    gen.close()  # Simulate client disconnect mid-stream
    assert not art_abort.path.exists()
    assert svc.get_backup_status()["last_backup_at"] is None

    # Full stream completion DOES unlink temp file AND call record_backup_success()
    art_ok = mgr.create_snapshot_file(svc.db, record_success=False)
    chunks = list(iter_snapshot_and_cleanup(art_ok.path, chunk_size=4096, on_complete=svc.record_backup_success))
    assert sum(len(c) for c in chunks) > 0
    assert not art_ok.path.exists()
    assert svc.get_backup_status()["last_backup_at"] is not None

    # 3. auth.py direct client IP vs trusted_proxies
    spoofed_scope: dict[str, Any] = {
        "type": "http",
        "client": ("203.0.113.5", 54321),
        "headers": [(b"x-forwarded-for", b"1.2.3.4, 5.6.7.8")],
    }
    # No trusted_proxies -> ignores spoofed XFF, uses direct IP
    assert get_client_ip_from_scope(spoofed_scope) == "203.0.113.5"
    # Direct IP not in trusted_proxies -> ignores spoofed XFF
    assert get_client_ip_from_scope(spoofed_scope, trusted_proxies=["127.0.0.1"]) == "203.0.113.5"
    # Direct IP IS trusted proxy -> right-to-left skips trusted proxies
    proxied_scope: dict[str, Any] = {
        "type": "http",
        "client": ("127.0.0.1", 54321),
        "headers": [(b"x-forwarded-for", b"9.9.9.9, 198.51.100.77, 10.0.0.2")],
    }
    assert get_client_ip_from_scope(proxied_scope, trusted_proxies=["127.0.0.1", "10.0.0.0/8"]) == "198.51.100.77"


def test_cli_serve_installs_log_redaction_and_passes_embedded_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse
    import logging
    import rosemary.cli as cli_mod
    import rosemary.http_app as http_app_mod
    import uvicorn

    recorded: dict[str, Any] = {}

    def _fake_create_app(service: Any, **kwargs: Any) -> str:
        recorded["enable_embedded_worker"] = kwargs.get("enable_embedded_worker")
        return "fake-app"

    def _fake_uvicorn_run(app: Any, **kwargs: Any) -> None:
        recorded["uvicorn_kwargs"] = kwargs

    monkeypatch.setattr(http_app_mod, "create_app", _fake_create_app)
    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)
    monkeypatch.setenv("ROSEMARY_AUTH_TOKENS", "cli-serve-secret-token-xyz")
    monkeypatch.setenv("ROSEMARY_EMBEDDED_WORKER", "true")

    args = argparse.Namespace(db=str(tmp_path / "cli_serve.db"), host="127.0.0.1", port=8765, log_level="info")
    rc = _cmd_serve(args)
    assert rc == 0
    assert recorded["enable_embedded_worker"] is True
    assert "workers" not in recorded["uvicorn_kwargs"]

    for lname in ("uvicorn.access", "uvicorn.error", "rosemary.access"):
        lgr = logging.getLogger(lname)
        rec = logging.LogRecord(lname, logging.INFO, "f", 1, "GET /mcp?token=cli-serve-secret-token-xyz", (), None)
        for flt in lgr.filters:
            flt.filter(rec)
        assert "cli-serve-secret-token-xyz" not in rec.getMessage()
        assert "token=***" in rec.getMessage()


# ---------------------------------------------------------------------------
# P1-4: scripts/eval_retrieval.py smoke check
# ---------------------------------------------------------------------------


def test_eval_retrieval_script_smoke() -> None:
    proc_bm25 = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT_PATH), "--mode", "bm25", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc_bm25.returncode == 0, proc_bm25.stderr
    bm25_data = json.loads(proc_bm25.stdout)
    assert bm25_data["summary"]["total_queries"] >= 20
    assert bm25_data["summary"]["positive_total"] >= 10
    assert bm25_data["summary"]["negative_total"] >= 5

    proc_mock = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT_PATH), "--mode", "mock-embed", "--thresholds", "0.25,0.45", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc_mock.returncode == 0, proc_mock.stderr
    mock_data = json.loads(proc_mock.stdout)
    assert "reports" in mock_data and len(mock_data["reports"]) == 2
    assert "similarity_percentiles" in mock_data["reports"][0]
    assert mock_data["reports"][0]["similarity_percentiles"] is not None


def test_migrate_ob_plain_tar_and_dir_native_support(tmp_path: Path) -> None:
    """Native `ob-backup-plain-v1` (.obplain.tar & extracted dir) parsing, routing, and safety."""
    import io
    import tarfile

    bundle_dir = tmp_path / "ob_plain"
    (bundle_dir / "data" / "permanent" / "人际").mkdir(parents=True)
    (bundle_dir / "data" / "dynamic" / "编程").mkdir(parents=True)
    (bundle_dir / "data" / "feel" / "沉淀物").mkdir(parents=True)
    (bundle_dir / "data" / "archive" / "数字").mkdir(parents=True)

    # 1. Pinned light rule -> boot:rules
    (bundle_dir / "data" / "permanent" / "人际" / "核心协议_p1.md").write_text(
        "---\n"
        "id: p1\n"
        "name: 核心关系与底线协议\n"
        "pinned: true\n"
        "sealed: 0\n"
        "created: '2026-07-11T14:05:17'\n"
        "domain:\n"
        "- 人际\n"
        "tags:\n"
        "- 规则\n"
        "---\n"
        "始终坦诚沟通，不冷暴力。\n",
        encoding="utf-8",
    )
    # 2. Pinned sealed -> boot:intimate
    (bundle_dir / "data" / "permanent" / "人际" / "亲密规则_p2.md").write_text(
        "---\n"
        "id: p2\n"
        "name: 安全词约定\n"
        "pinned: true\n"
        "sealed: 1\n"
        "created: '2026-06-14T06:04:49'\n"
        "---\n"
        "安全词是橙子。\n",
        encoding="utf-8",
    )
    # 3. Dynamic topic with omitted sealed (legacy light, code domain) -> topic (light)
    (bundle_dir / "data" / "dynamic" / "编程" / "记忆库_d1.md").write_text(
        "---\n"
        "id: d1\n"
        "name: Rosemary项目推进\n"
        "created: '2026-12-01T10:00:00'\n"
        "domain:\n"
        "- 编程\n"
        "---\n"
        "继续优化本地检索与迁移脚本。\n",
        encoding="utf-8",
    )
    # 4. Feel reflection -> diary
    (bundle_dir / "data" / "feel" / "沉淀物" / "心情_f1.md").write_text(
        "---\n"
        "id: f1\n"
        "name: 秋日散步\n"
        "sealed: 0\n"
        "created: '2026-11-20T18:00:00'\n"
        "---\n"
        "傍晚的风很舒服。\n",
        encoding="utf-8",
    )
    # 5. Archive item with pinned=false BUT tag='pinned' -> MUST stay diary, NOT boot!
    (bundle_dir / "data" / "archive" / "数字" / "验收_a1.md").write_text(
        "---\n"
        "id: a1\n"
        "name: OB保护机制验收\n"
        "pinned: false\n"
        "sealed: 0\n"
        "created: '2026-11-10T09:00:00'\n"
        "tags:\n"
        "- pinned\n"
        "---\n"
        "修复了 pinned 保护逻辑的归档记录。\n",
        encoding="utf-8",
    )

    # 6. bucket_history.sqlite3 with 1 sealed letter + 1 light note
    hist_db = bundle_dir / "data" / "bucket_history.sqlite3"
    conn = sqlite3.connect(str(hist_db))
    conn.execute("CREATE TABLE letters (id INTEGER PRIMARY KEY, content TEXT, created_at TEXT, session_id TEXT, sealed INTEGER)")
    conn.execute("CREATE TABLE notes (note_id INTEGER PRIMARY KEY, created_at TEXT, author TEXT, via TEXT, text TEXT, sealed INTEGER, open_at TEXT, read_at TEXT, dismissed_at TEXT)")
    conn.execute("INSERT INTO letters VALUES (1, '写给你的加密信。', '2026-12-05T20:00:00', 'sess1', 1)")
    conn.execute("INSERT INTO notes VALUES (1, '2026-12-06T09:00:00', '婷', 'mcp', '记得喝温水。', 0, NULL, NULL, NULL)")
    conn.commit()
    conn.close()

    # Package as .obplain.tar
    tar_path = tmp_path / "sample.obplain.tar"
    with tarfile.open(tar_path, "w") as tf:
        for fp in sorted(bundle_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=fp.relative_to(bundle_dir).as_posix())

    cfg = RosemaryConfig(db_path=tmp_path / "obplain.db")
    # Default skips duplicate `letters` from bucket_history.sqlite3 while still loading `notes`.
    rep_default = dry_run_ob_migration(tar_path, cfg, split_mode="rule", now="2026-12-13T12:00:00+08:00")
    assert rep_default["include_letters"] is False
    assert rep_default["total_buckets"] == 6
    assert rep_default["routing_counts"]["boot"] == 2
    assert rep_default["routing_counts"]["topic"] == 1
    assert rep_default["routing_counts"]["diary"] == 3  # f1 + a1 + note_1 (letter_1 skipped)
    assert rep_default["sensitivity_counts"]["dark"] == 1  # p2 only
    assert rep_default["sensitivity_counts"]["light"] == 5

    rep_tar = dry_run_ob_migration(
        tar_path, cfg, split_mode="rule", include_letters=True, now="2026-12-13T12:00:00+08:00"
    )
    rep_dir = dry_run_ob_migration(
        bundle_dir, cfg, split_mode="rule", include_letters=True, now="2026-12-13T12:00:00+08:00"
    )
    for rep in (rep_tar, rep_dir):
        assert rep["include_letters"] is True
        assert rep["total_buckets"] == 7
        assert rep["routing_counts"]["boot"] == 2
        assert rep["routing_counts"]["topic"] == 1
        assert rep["routing_counts"]["diary"] == 4  # f1 + a1 + letter_1 + note_1
        assert rep["boot_merge_plan"] == {"boot:rules": ["p1"], "boot:intimate": ["p2"]}
        assert rep["sensitivity_counts"]["dark"] == 2  # p2 + letter_1
        assert rep["sensitivity_counts"]["light"] == 5
        assert rep["anomalies"]["missing_timestamps"] == []

    # exclude_ids cleanly skips obsolete boot item (e.g. outdated safeword) and .obplain.tar auto-archives topics so wake() stays clean while recall() finds them!
    svc = _make_service(tmp_path / "exec")
    run_res = run_ob_migration(
        svc,
        tar_path,
        split_mode="rule",
        include_letters=True,
        exclude_ids=["p2"],
        now="2026-12-13T12:00:00+08:00",
    )
    assert run_res["include_letters"] is True
    assert run_res["imported"] == 6
    assert run_res["skipped"] == 1
    assert run_res["archive_topics"] is True
    assert run_res["archived_topics"] == 1

    # Migrated topic is archived -> zero clutter in wake(mode="code"), yet still searchable via recall()!
    wake_code = svc.wake(mode="code", now="2026-12-13T12:00:00+08:00")
    assert wake_code["topics"] == []
    rec = svc.recall(query="本地检索", include_dark=False)
    assert rec["total"] >= 1
    assert any("迁移脚本" in h["content"] for h in rec["results"])

    # Path traversal inside tar MUST be rejected
    evil_tar = tmp_path / "evil.obplain.tar"
    with tarfile.open(evil_tar, "w") as tf:
        info = tarfile.TarInfo(name="../data/permanent/evil.md")
        payload = b"evil"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValidationError) as exc_info:
        dry_run_ob_migration(evil_tar, cfg)
    assert exc_info.value.code == "unsafe_tar_member"

