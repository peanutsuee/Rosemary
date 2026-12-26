"""Phase 4 unit & integration tests: MCP server, unified HTTP API, /recall-hook, hot backup, auth/redaction, and CC/TG hooks."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from rosemary.auth import (
    TokenRedactionFilter,
    is_backup_endpoint_configured,
    redact_query_string,
    redact_text,
)
from rosemary.backup import BackupError, HotBackupManager, verify_sqlite_integrity
from rosemary.config import RosemaryConfig
import rosemary.http_app as http_app_mod
from rosemary.http_app import RECALL_HOOK_NOTICE, create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.service import RosemaryService

REPO_ROOT = Path(__file__).resolve().parent.parent
CC_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "claude_code_recall_hook.py"
TG_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "telegram_bridge_recall_hook.py"


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def _make_logger(name: str) -> tuple[logging.Logger, _ListLogHandler]:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.filters.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _ListLogHandler()
    logger.addHandler(handler)
    return logger, handler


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
    auth_tokens: list[str] | None = None,
    backup_endpoint_enabled: bool = False,
    backup_token: str = "",
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        auth_tokens=auth_tokens if auth_tokens is not None else ["mcp-primary-token-111", "mcp-rotated-token-222"],
        backup_endpoint_enabled=backup_endpoint_enabled,
        backup_token=backup_token,
        backup_monitor_enabled=True,
    )
    return RosemaryService(cfg)


# ---------------------------------------------------------------------------
# 1. MCP tool registry & end-to-end tool calls (direct + Streamable HTTP /mcp)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_tool_registry_and_end_to_end_calls(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    mcp = create_mcp_server(service)

    tools = await mcp.list_tools()
    tool_names = [t.name for t in tools]
    assert set(tool_names) == set(MCP_TOOL_NAMES)
    assert len(tool_names) == 8
    assert "purge" not in tool_names

    # ink via MCP
    ink_res = await mcp.call_tool(
        "ink",
        {
            "target_type": "diary",
            "occurred_start": "2026-12-01T21:00:00+08:00",
            "author": "mixed",
            "segments": [
                {
                    "content": "我们在西湖边买了桂花拿铁，聊起迷迭香记忆库设计。",
                    "sensitivity": "light",
                }
            ],
        },
    )
    assert not ink_res.is_error
    ink_data = json.loads(ink_res.content[0].text)
    entry_id = ink_data["entry_id"]
    assert ink_data["doc_slug"] == "diary:2026-12-01"

    # leaf via MCP
    leaf_res = await mcp.call_tool("leaf", {"action": "get_entry", "entry_id": entry_id})
    leaf_data = json.loads(leaf_res.content[0].text)
    assert leaf_data["entry"]["id"] == entry_id
    assert "Asia/Shanghai" in leaf_data["entry"]["occurred_display"]

    # recall via MCP
    recall_res = await mcp.call_tool("recall", {"query": "桂花拿铁"})
    recall_data = json.loads(recall_res.content[0].text)
    assert recall_data["total"] >= 1
    assert recall_data["results"][0]["entry_id"] == entry_id

    # mend patch_entry via MCP
    mend_res = await mcp.call_tool(
        "mend",
        {
            "action": "patch_entry",
            "entry_id": entry_id,
            "expected_version": 1,
            "patches": [{"old_text": "桂花拿铁", "new_text": "桂花燕麦拿铁"}],
            "reason": "fix drink name",
        },
    )
    mend_data = json.loads(mend_res.content[0].text)
    assert mend_data["version"] == 2

    # mend(action="purge") MUST be rejected on MCP (Pydantic Literal rejects 'purge')
    with pytest.raises(ToolError, match=r"purge_not_allowed|literal_error|validation error"):
        await mcp.call_tool("mend", {"action": "purge", "entry_id": entry_id})

    # wake via MCP (strictly slimmed & Prompt-Cache-ordered)
    wake_res = await mcp.call_tool("wake", {"mode": "day"})
    wake_data = json.loads(wake_res.content[0].text)
    assert list(wake_data.keys()) == ["mode", "rendered_text", "truncated"]
    assert wake_data["mode"] == "day"


def test_mcp_streamable_http_mount_auth_and_tools(tmp_path: Path) -> None:
    service = _make_service(tmp_path, auth_tokens=["mcp-http-secret-aaa"])
    logger, handler = _make_logger("test.mcp.http.access")
    app = create_app(service, access_logger=logger)

    headers_base = {"Accept": "application/json, text/event-stream"}
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest-client", "version": "0.1"},
        },
    }

    with TestClient(app) as client:
        # Unauthenticated /mcp rejected with 401 (no 307 redirect!)
        unauth = client.post("/mcp", json=init_body, headers=headers_base, follow_redirects=False)
        assert unauth.status_code == 401

        # Authenticated via Bearer header directly on /mcp (zero 307 redirect)
        auth_headers = {**headers_base, "Authorization": "Bearer mcp-http-secret-aaa"}
        init_resp = client.post("/mcp", json=init_body, headers=auth_headers, follow_redirects=False)
        assert init_resp.status_code == 200
        session_id = init_resp.headers.get("mcp-session-id")
        assert session_id

        session_headers = {**auth_headers, "Mcp-Session-Id": session_id}
        client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=session_headers,
        )

        # tools/list returns strictly the 8 Rosemary tools
        list_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=session_headers,
        )
        assert list_resp.status_code == 200
        tools_payload = list_resp.json()["result"]["tools"]
        names = [t["name"] for t in tools_payload]
        assert set(names) == set(MCP_TOOL_NAMES)
        assert len(names) == 8
        assert "purge" not in names

        # tools/call mend(action="purge") returns isError=True
        purge_resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "mend", "arguments": {"action": "purge", "entry_id": "ent_fake"}},
            },
            headers=session_headers,
        )
        assert purge_resp.status_code == 200
        call_result = purge_resp.json()["result"]
        assert call_result.get("isError") is True
        err_text = call_result["content"][0]["text"]
        assert ("purge_not_allowed" in err_text) or (
            ("literal_error" in err_text or "validation error" in err_text) and "purge" in err_text
        )

    # Access logs never contain the raw token
    joined_logs = "\n".join(handler.messages)
    assert "mcp-http-secret-aaa" not in joined_logs
    assert "***" in joined_logs


# ---------------------------------------------------------------------------
# 2. HTTP multi-token auth, REST delegation & mandatory log redaction
# ---------------------------------------------------------------------------


def test_http_auth_multitoken_rest_api_and_mandatory_log_redaction(tmp_path: Path) -> None:
    tok_a = "primary-secret-token-AAA"
    tok_b = "rotated-secret-token-BBB"
    service = _make_service(tmp_path, auth_tokens=[tok_a, tok_b])
    logger, handler = _make_logger("test.http.redaction.access")
    app = create_app(service, access_logger=logger)

    with TestClient(app) as client:
        # /health is public and exposes no sensitive info
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        # Missing / invalid token rejected with 401
        r_no_auth = client.post("/api/v1/wake", json={"mode": "day"})
        assert r_no_auth.status_code == 401

        r_bad = client.post(
            "/api/v1/wake",
            json={"mode": "day"},
            headers={"Authorization": "Bearer wrong-token-zzz"},
        )
        assert r_bad.status_code == 401

        # Token A via Authorization: Bearer works for ink
        r_ink = client.post(
            "/api/v1/ink",
            json={
                "target_type": "topic",
                "target_id": "topic:rosemary",
                "title": "Rosemary",
                "occurred_start": "2026-12-02T14:00:00+08:00",
                "segments": [{"content": "REST 接口共享同一套 RosemaryService 事务。", "sensitivity": "light"}],
            },
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert r_ink.status_code == 200
        entry_id = r_ink.json()["entry_id"]

        # Token B (rotation) via ?token=... query param works for leaf & recall
        r_leaf = client.post(
            f"/api/v1/leaf?token={tok_b}&api_key=leak-api-key-999&access_token=leak-at-888",
            json={"action": "get_entry", "entry_id": entry_id},
        )
        assert r_leaf.status_code == 200
        assert r_leaf.json()["entry"]["id"] == entry_id

        r_recall = client.post(
            f"/api/v1/recall?token={tok_b}",
            json={"query": "RosemaryService"},
        )
        assert r_recall.status_code == 200
        assert r_recall.json()["total"] >= 1

        # /api/v1/mend rejects purge with HTTP 403
        r_purge = client.post(
            "/api/v1/mend",
            json={"action": "purge", "entry_id": entry_id},
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert r_purge.status_code == 403
        assert r_purge.json()["error"]["code"] == "purge_not_allowed"

    # Mandatory log redaction verification
    assert len(handler.messages) >= 7
    joined = "\n".join(handler.messages)
    for secret in (tok_a, tok_b, "wrong-token-zzz", "leak-api-key-999", "leak-at-888"):
        assert secret not in joined
    assert "token=***" in joined
    assert "api_key=***" in joined
    assert "access_token=***" in joined
    assert "Bearer ***" in joined

    # Unit check redaction helpers and TokenRedactionFilter directly
    assert redact_query_string("a=1&token=abc123&b=2") == "a=1&token=***&b=2"
    assert redact_text("GET /mcp?token=secret Authorization: Bearer mytok", extra_secrets=["extra999"]) == (
        "GET /mcp?token=*** Authorization: Bearer ***"
    )
    filt = TokenRedactionFilter(extra_secrets=["direct-secret-777"])
    rec = logging.LogRecord("x", logging.INFO, "f", 1, "leaked %s and Bearer %s", ("direct-secret-777", "abc"), None)
    assert filt.filter(rec) is True
    assert "direct-secret-777" not in rec.getMessage()
    assert "Bearer ***" in rec.getMessage()


# ---------------------------------------------------------------------------
# 3. POST /recall-hook strict server-enforced filters & read-only guarantee
# ---------------------------------------------------------------------------


def test_recall_hook_filters_boundaries_limits_and_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _make_service(tmp_path, auth_tokens=["hook-tok-123"])
    app = create_app(service)
    headers = {"Authorization": "Bearer hook-tok-123"}

    # Reference date D = 2026-12-09 (exclude_recent_days=3 excludes D, D-1..D-3 -> keeps <= 2026-12-05)
    now_str = "2026-12-09T18:00:00+08:00"
    orig_resolve_now = service._resolve_now
    monkeypatch.setattr(
        service,
        "_resolve_now",
        lambda now=None: orig_resolve_now(now_str if now in (None, "") else now),
    )
    monkeypatch.setattr(http_app_mod, "now_iso", lambda *_a, **_kw: now_str)

    # 1) Boot doc (MUST be excluded even though it matches keyword)
    service.ink(
        "boot",
        target_id="boot:profile",
        occurred_start="2026-11-01T10:00:00+08:00",
        segments=[{"content": "开机底色：喜欢星云拿铁咖啡。", "sensitivity": "light"}],
    )

    # 2) Old light diary on D-4 (2026-12-05) -> MUST be included!
    e_old_1 = service.ink(
        "diary",
        occurred_start="2026-12-05T20:30:00+08:00",
        segments=[{"content": "D-4 我们一起喝了星云拿铁，聊了很多。", "sensitivity": "light"}],
    )["entry_id"]

    # 3) More old light diaries (D-5, D-6, D-7) to test limit clamping (max 3)
    e_old_2 = service.ink(
        "diary",
        occurred_start="2026-12-04T19:00:00+08:00",
        segments=[{"content": "D-5 下午又去买了星云拿铁。", "sensitivity": "light"}],
    )["entry_id"]
    e_old_3 = service.ink(
        "diary",
        occurred_start="2026-12-03T18:00:00+08:00",
        segments=[{"content": "D-6 书店旁边的星云拿铁很好喝。", "sensitivity": "light"}],
    )["entry_id"]
    e_old_4 = service.ink(
        "diary",
        occurred_start="2026-12-02T17:00:00+08:00",
        segments=[{"content": "D-7 第一次尝到星云拿铁的味道。", "sensitivity": "light"}],
    )["entry_id"]

    # 4) Recent D-3 (2026-12-06) and D (2026-12-09) -> MUST be excluded!
    e_recent_d3 = service.ink(
        "diary",
        occurred_start="2026-12-06T20:00:00+08:00",
        segments=[{"content": "D-3 刚喝的星云拿铁在近3天内。", "sensitivity": "light"}],
    )["entry_id"]
    e_recent_d0 = service.ink(
        "diary",
        occurred_start="2026-12-09T11:00:00+08:00",
        segments=[{"content": "今天上午的星云拿铁。", "sensitivity": "light"}],
    )["entry_id"]

    # 5) Old dark diary -> hidden in light mode, shown in dark mode
    e_dark = service.ink(
        "diary",
        occurred_start="2026-12-01T23:00:00+08:00",
        segments=[{"content": "暗区私密回忆：午夜星云拿铁悄悄话。", "sensitivity": "dark"}],
    )["entry_id"]

    # 6) Old soft-deleted diary -> MUST be excluded
    e_deleted = service.ink(
        "diary",
        occurred_start="2026-11-28T15:00:00+08:00",
        segments=[{"content": "被删除的星云拿铁记录。", "sensitivity": "light"}],
    )["entry_id"]
    service.mend("soft_delete", entry_id=e_deleted, reason="cleanup")

    # 7) Old superseded part -> MUST be excluded
    e_superseded = service.ink(
        "diary",
        occurred_start="2026-11-27T15:00:00+08:00",
        segments=[{"content": "已过期的星云拿铁旧记忆。", "sensitivity": "light"}],
    )["entry_id"]
    with service.db.write_tx() as conn:
        conn.execute(
            "UPDATE parts SET superseded_at = ? WHERE entry_id = ?",
            ("2026-12-01T00:00:00+08:00", e_superseded),
        )

    def _snapshot_db_counts() -> dict[str, int]:
        with service.db.read_conn() as conn:
            return {
                tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                for tbl in ("documents", "entries", "entry_revisions", "parts", "jobs", "system_meta")
            }

    counts_before = _snapshot_db_counts()

    with TestClient(app) as client:
        # Default light mode + limit > 3 clamped to 3
        resp = client.post(
            "/recall-hook",
            json={"query": "星云拿铁", "limit": 9},
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "light"
        assert body["effective_limit"] == 3
        assert body["cutoff_date"] == "2026-12-05"
        assert body["notice"] == RECALL_HOOK_NOTICE
        assert len(body["results"]) == 3

        returned_ids = {r["entry_id"] for r in body["results"]}
        # Excluded: boot, D-3, D, dark, deleted, superseded
        assert e_recent_d3 not in returned_ids
        assert e_recent_d0 not in returned_ids
        assert e_dark not in returned_ids
        assert e_deleted not in returned_ids
        assert e_superseded not in returned_ids
        assert all(r["doc_type"] != "boot" for r in body["results"])
        assert all(r["sensitivity"] == "light" for r in body["results"])
        assert returned_ids.issubset({e_old_1, e_old_2, e_old_3, e_old_4})

        # Primary display occurred_start + recorded_tz + secondary created_at + non-instruction notice
        first = body["results"][0]
        assert first["occurred_start"] in first["occurred_display"]
        assert first["recorded_tz"] in first["occurred_display"]
        assert first["created_at"]
        assert RECALL_HOOK_NOTICE in body["context_text"]
        assert first["occurred_display"] in body["context_text"]

        # exclude_entry_ids removes specified entries
        resp_excl = client.post(
            "/recall-hook",
            json={
                "query": "星云拿铁",
                "limit": 3,
                "exclude_entry_ids": [e_old_1, e_old_2],
            },
            headers=headers,
        )
        assert resp_excl.status_code == 200
        excl_ids = {r["entry_id"] for r in resp_excl.json()["results"]}
        assert e_old_1 not in excl_ids
        assert e_old_2 not in excl_ids
        assert excl_ids.issubset({e_old_3, e_old_4})

        # mode="dark" can surface dark memory while STILL excluding boot/deleted/superseded/recent
        resp_dark = client.post(
            "/recall-hook",
            json={"query": "午夜星云拿铁悄悄话", "mode": "dark", "limit": 2},
            headers=headers,
        )
        assert resp_dark.status_code == 200
        dark_ids = {r["entry_id"] for r in resp_dark.json()["results"]}
        assert e_dark in dark_ids

        # limit < 1 rejected
        resp_bad_limit = client.post(
            "/recall-hook",
            json={"query": "星云拿铁", "limit": 0},
            headers=headers,
        )
        assert resp_bad_limit.status_code == 422

    # Zero side effects on DB
    assert _snapshot_db_counts() == counts_before


# ---------------------------------------------------------------------------
# 4. GET /api/backup/v1/snapshot security, integrity, cleanup & concurrency
# ---------------------------------------------------------------------------


def test_backup_endpoint_default_off_and_misconfiguration_returns_404(tmp_path: Path) -> None:
    mcp_tok = "mcp-token-abcdef0123456789abcdef0123456789"
    long_isolated_tok = "b" * 40

    # Case 1: default off -> 404
    svc_off = _make_service(tmp_path / "off", auth_tokens=[mcp_tok], backup_endpoint_enabled=False, backup_token=long_isolated_tok)
    assert is_backup_endpoint_configured(svc_off.config) is False
    with TestClient(create_app(svc_off)) as c:
        assert c.get("/api/backup/v1/snapshot", headers={"Authorization": f"Bearer {long_isolated_tok}"}).status_code == 404

    # Case 2: enabled but short token (< 32 bytes) -> 404
    svc_short = _make_service(tmp_path / "short", auth_tokens=[mcp_tok], backup_endpoint_enabled=True, backup_token="short-token-31-bytes-0123456789")
    assert is_backup_endpoint_configured(svc_short.config) is False
    with TestClient(create_app(svc_short)) as c:
        assert c.get("/api/backup/v1/snapshot", headers={"Authorization": "Bearer short-token-31-bytes-0123456789"}).status_code == 404

    # Case 3: enabled + >=32B token BUT overlaps MCP auth_tokens -> 404 (strict isolation!)
    svc_overlap = _make_service(tmp_path / "overlap", auth_tokens=[mcp_tok], backup_endpoint_enabled=True, backup_token=mcp_tok)
    assert is_backup_endpoint_configured(svc_overlap.config) is False
    with TestClient(create_app(svc_overlap)) as c:
        assert c.get("/api/backup/v1/snapshot", headers={"Authorization": f"Bearer {mcp_tok}"}).status_code == 404


def test_backup_endpoint_bearer_only_ratelimit_vacuum_integrity_cleanup_and_redaction(tmp_path: Path) -> None:
    mcp_tok = "mcp-main-token-000111222333444555"
    backup_tok = "bk-isolated-secret-token-0123456789abcdef0123456789"
    assert len(backup_tok.encode("utf-8")) >= 32

    service = _make_service(
        tmp_path,
        auth_tokens=[mcp_tok],
        backup_endpoint_enabled=True,
        backup_token=backup_tok,
    )
    # Write a fresh WAL row right before taking snapshot
    written = service.ink(
        "diary",
        occurred_start="2026-12-09T12:00:00+08:00",
        segments=[{"content": "热备份快照里必须包含这条刚刚写入的 WAL 记录。", "sensitivity": "light"}],
    )
    fresh_entry_id = written["entry_id"]

    temp_snap_dir = tmp_path / "snap_tmp"
    temp_snap_dir.mkdir()
    logger, handler = _make_logger("test.backup.access")
    app = create_app(
        service,
        access_logger=logger,
        backup_rate_limit_max_failures=3,
        backup_rate_limit_window_seconds=60.0,
        backup_temp_dir=temp_snap_dir,
    )

    with TestClient(app) as client:
        # 1) Query ?token=... MUST be rejected even when valid Bearer header is also present
        r_query_only = client.get(f"/api/backup/v1/snapshot?token={backup_tok}")
        assert r_query_only.status_code == 401

        r_query_plus_bearer = client.get(
            f"/api/backup/v1/snapshot?token={backup_tok}",
            headers={"Authorization": f"Bearer {backup_tok}"},
        )
        assert r_query_plus_bearer.status_code == 401

        # 2) Valid Bearer succeeds (only 2 failures so far, max_failures=3)
        r_ok = client.get(
            "/api/backup/v1/snapshot",
            headers={"Authorization": f"Bearer {backup_tok}"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers.get("cache-control") == "no-store"
        header_sha = r_ok.headers.get("x-backup-sha256")
        assert header_sha and len(header_sha) == 64

        body_bytes = r_ok.content
        assert hashlib.sha256(body_bytes).hexdigest() == header_sha

        # Temp snapshot directory MUST be completely empty after streaming finishes (`finally` cleanup)
        assert list(temp_snap_dir.iterdir()) == []

        # Verify downloaded bytes are a valid SQLite DB with PRAGMA integrity_check == 'ok' and fresh WAL row
        restored_path = tmp_path / "downloaded_verify.db"
        restored_path.write_bytes(body_bytes)
        assert verify_sqlite_integrity(restored_path) == "ok"

        conn = sqlite3.connect(str(restored_path))
        try:
            row = conn.execute("SELECT id, raw_segments_json FROM entries WHERE id = ?", (fresh_entry_id,)).fetchone()
            assert row is not None
            assert "刚刚写入的 WAL 记录" in row[1]
        finally:
            conn.close()

        # Verify service recorded last_backup_at
        status = service.get_backup_status()
        assert status["last_backup_at"] is not None
        assert status["overdue"] is False

        # 3) One more bad attempt reaches 3 failures -> subsequent attempt returns 429 Too Many Requests
        r_fail_3 = client.get(
            "/api/backup/v1/snapshot",
            headers={"Authorization": "Bearer wrong-backup-attempt"},
        )
        assert r_fail_3.status_code == 401

        r_limited = client.get(
            "/api/backup/v1/snapshot",
            headers={"Authorization": f"Bearer {backup_tok}"},
        )
        assert r_limited.status_code == 429
        assert int(r_limited.headers.get("retry-after", "0")) >= 1

    # Access logs MUST NEVER contain the raw backup token
    joined_logs = "\n".join(handler.messages)
    assert backup_tok not in joined_logs
    assert "wrong-backup-attempt" not in joined_logs
    assert "token=***" in joined_logs
    assert "Bearer ***" in joined_logs


def test_backup_manager_integrity_failure_cleans_up_and_single_concurrency_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _make_service(tmp_path)
    snap_dir = tmp_path / "mgr_tmp"
    mgr = HotBackupManager(temp_dir=snap_dir)

    # 1) Single-concurrency lock serializes overlapping snapshot generation
    overlap_detected = False
    active = 0
    guard = threading.Lock()
    import rosemary.backup as backup_mod

    orig_vacuum = backup_mod._run_vacuum_into

    def _slow_vacuum(db: Any, target: Path) -> None:
        nonlocal active, overlap_detected
        with guard:
            active += 1
            if active > 1:
                overlap_detected = True
        try:
            time.sleep(0.05)
            orig_vacuum(db, target)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(backup_mod, "_run_vacuum_into", _slow_vacuum)

    results: list[Path] = []
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            with mgr.temporary_snapshot(service.db, record_success=False) as art:
                assert art.path.exists()
                results.append(art.path)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert errors == []
    assert len(results) == 2
    assert overlap_detected is False
    assert list(snap_dir.iterdir()) == []

    # 2) If PRAGMA integrity_check fails, temp file is deleted immediately and BackupError raised
    monkeypatch.setattr(backup_mod, "_run_vacuum_into", orig_vacuum)

    def _fail_integrity(_path: Path | str) -> str:
        raise BackupError("corrupted test snapshot", code="backup_integrity_failed")

    monkeypatch.setattr(backup_mod, "verify_sqlite_integrity", _fail_integrity)

    with pytest.raises(BackupError, match="corrupted test snapshot"):
        mgr.create_snapshot_file(service.db, record_success=False)
    assert list(snap_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. Claude Code & Telegram hook example scripts (skip, 12h seen.json, fail-open)
# ---------------------------------------------------------------------------


def test_claude_code_hook_skip_rules_seen_dedup_and_fail_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cc_hook = _load_script_module("rosemary_test_cc_hook", CC_HOOK_PATH)

    # Skip rules: heartbeats, ping, image-only, slash commands, system messages
    for skipped in (
        "",
        "   ",
        "ping",
        "PING",
        "heartbeat",
        "ok",
        "在吗",
        "/clear",
        "/help",
        "[image]",
        "[图片]",
        "[photo] [sticker]",
        "[system] context refreshed",
        "<system-reminder>abc</system-reminder>",
    ):
        assert cc_hook.should_skip_message(skipped) is True, f"Expected skip for {skipped!r}"

    assert cc_hook.should_skip_message("还记得上次我们在西湖边喝的桂花拿铁吗？") is False

    # 12h seen.json deduplication & Authorization: Bearer header
    seen_file = tmp_path / "cc_seen.json"
    captured_requests: list[tuple[dict[str, str], dict[str, Any]]] = []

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

    def _fake_urlopen(req: Any, timeout: float = 8.0) -> _FakeResp:
        assert timeout == 8.0
        headers_dict = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8"))
        captured_requests.append((headers_dict, body))
        if "ent_101" in body["exclude_entry_ids"]:
            return _FakeResp({"results": [], "context_text": ""})
        return _FakeResp(
            {
                "results": [{"entry_id": "ent_101", "content": "桂花拿铁"}],
                "context_text": f"{RECALL_HOOK_NOTICE}\n1. [2026-12-01T21:00:00+08:00 (Asia/Shanghai)] 桂花拿铁",
            }
        )

    monkeypatch.setattr(cc_hook.urllib.request, "urlopen", _fake_urlopen)

    t0 = 1_700_000_000.0
    out1 = cc_hook.handle_hook_payload(
        {"prompt": "还记得上次桂花拿铁吗"},
        base_url="http://127.0.0.1:8000",
        token="cc-secret-tok",
        seen_path=seen_file,
        now=t0,
    )
    assert out1 is not None
    assert out1["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "桂花拿铁" in out1["hookSpecificOutput"]["additionalContext"]
    assert captured_requests[0][0]["authorization"] == "Bearer cc-secret-tok"
    assert captured_requests[0][1]["exclude_entry_ids"] == []

    # Second call 1 hour later -> ent_101 is passed in exclude_entry_ids, so not repeated
    out2 = cc_hook.handle_hook_payload(
        {"prompt": "还记得上次桂花拿铁吗"},
        base_url="http://127.0.0.1:8000",
        token="cc-secret-tok",
        seen_path=seen_file,
        now=t0 + 3600,
    )
    assert out2 is None
    assert captured_requests[1][1]["exclude_entry_ids"] == ["ent_101"]

    # Third call 13 hours later (> 12h TTL) -> ent_101 expired, surfaces again!
    out3 = cc_hook.handle_hook_payload(
        {"prompt": "还记得上次桂花拿铁吗"},
        base_url="http://127.0.0.1:8000",
        token="cc-secret-tok",
        seen_path=seen_file,
        now=t0 + 13 * 3600,
    )
    assert out3 is not None
    assert captured_requests[2][1]["exclude_entry_ids"] == []

    # Silent fail-open on unreachable / timeout error (both function and subprocess CLI exit 0)
    def _raise_timeout(*_args: Any, **_kwargs: Any) -> Any:
        raise urllib.error.URLError(socket.timeout("timed out"))

    monkeypatch.setattr(cc_hook.urllib.request, "urlopen", _raise_timeout)
    out_err = cc_hook.handle_hook_payload(
        {"prompt": "服务器挂了也不能卡消息"},
        base_url="http://127.0.0.1:1",
        token="cc-secret-tok",
        seen_path=seen_file,
        timeout=0.2,
    )
    assert out_err is None

    proc = subprocess.run(
        [sys.executable, str(CC_HOOK_PATH)],
        input=json.dumps({"prompt": "测试断网静默放行"}),
        text=True,
        capture_output=True,
        env={
            "ROSEMARY_URL": "http://127.0.0.1:1",
            "ROSEMARY_TOKEN": "cc-secret-tok",
            "ROSEMARY_RECALL_TIMEOUT": "0.2",
            "ROSEMARY_SEEN_PATH": str(tmp_path / "sub_seen.json"),
        },
        timeout=5,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == ""


def test_telegram_bridge_hook_skip_mode_switch_dedup_and_fail_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tg_hook = _load_script_module("rosemary_test_tg_hook", TG_HOOK_PATH)

    # Skip rules including raw Telegram media-only / bot / slash / heartbeat updates
    assert tg_hook.should_skip_telegram_message("ping") is True
    assert tg_hook.should_skip_telegram_message("/start") is True
    assert tg_hook.should_skip_telegram_message("[图片]") is True
    assert tg_hook.should_skip_telegram_message({"photo": [{"file_id": "abc"}]}) is True
    assert tg_hook.should_skip_telegram_message({"text": "hello", "from": {"is_bot": True}}) is True
    assert tg_hook.should_skip_telegram_message({"photo": [{"file_id": "abc"}], "caption": "这是上次去杭州的照片"}) is False

    seen_file = tmp_path / "tg_seen.json"
    recorded_payloads: list[dict[str, Any]] = []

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
        recorded_payloads.append(body)
        if "ent_tg_1" in body["exclude_entry_ids"]:
            return _FakeResp({"results": [], "context_text": ""})
        return _FakeResp(
            {
                "results": [{"entry_id": "ent_tg_1"}],
                "context_text": f"{RECALL_HOOK_NOTICE}\n1. [2026-12-01] 杭州照片回忆",
            }
        )

    monkeypatch.setattr(tg_hook.urllib.request, "urlopen", _fake_urlopen)

    t0 = 1_700_000_000.0
    # Dark mode switch + chat_id scoped 12h dedup
    ctx1 = tg_hook.recall_for_telegram_message(
        {"chat": {"id": 42}, "photo": [{"file_id": "x"}], "caption": "这是上次去杭州的照片"},
        mode="dark",
        base_url="http://127.0.0.1:8000",
        token="tg-tok",
        seen_path=seen_file,
        now=t0,
    )
    assert "杭州照片回忆" in ctx1
    assert recorded_payloads[0]["mode"] == "dark"
    assert recorded_payloads[0]["exclude_entry_ids"] == []

    # Same chat within 12h -> deduped
    ctx2 = tg_hook.recall_for_telegram_message(
        "再聊聊杭州照片",
        mode="light",
        chat_id=42,
        base_url="http://127.0.0.1:8000",
        token="tg-tok",
        seen_path=seen_file,
        now=t0 + 1800,
    )
    assert ctx2 == ""
    assert recorded_payloads[1]["mode"] == "light"
    assert recorded_payloads[1]["exclude_entry_ids"] == ["ent_tg_1"]

    # Silent fail-open preserves original user text untouched
    def _raise_err(*_args: Any, **_kwargs: Any) -> Any:
        raise TimeoutError("simulated timeout")

    monkeypatch.setattr(tg_hook.urllib.request, "urlopen", _raise_err)
    prompt = tg_hook.build_augmented_prompt(
        "今天晚饭吃什么？",
        mode="light",
        chat_id=42,
        base_url="http://127.0.0.1:1",
        token="tg-tok",
        seen_path=seen_file,
    )
    assert prompt == "今天晚饭吃什么？"
