"""Targeted tests for the 2026-12-25 Rosemary hardening & OB-lesson portability batch (A1-A9, B2, B3, B5, B6)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.db import CURRENT_SCHEMA_VERSION, Database
from rosemary.errors import ConflictError, NotFoundError, PermissionDeniedError, ValidationError
from rosemary.http_app import create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.providers import OpenAICompatibleLLMProvider, RuleBasedLLMProvider, pack_vector
from rosemary.service import RosemaryService
from rosemary.summaries import seal_overdue_summaries
from rosemary.worker import DerivationWorker


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "rosemary.db",
    response_seal: str = "",
    mcp_stateless_http: bool = False,
    auth_tokens: list[str] | None = None,
    embed_provider: Any = None,
    llm_provider: Any = None,
    wake_include_conflicts: bool = False,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        response_seal=response_seal,
        mcp_stateless_http=mcp_stateless_http,
        auth_tokens=auth_tokens or [],
        recall_hook_gate_enabled=False,
        wake_include_conflicts=wake_include_conflicts,
    )
    return RosemaryService(cfg, llm_provider=llm_provider, embed_provider=embed_provider)


class _ConstantEmbedder:
    model_name = "bge-m3"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


# ---------------------------------------------------------------------------
# A1. mend(soft_delete / restore) dual-target guard & boot:* delete protection
# ---------------------------------------------------------------------------


def test_a1_dual_target_guard_and_boot_delete_protection(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    boot_e = svc.ink("boot", [{"content": "核心底色资料", "sensitivity": "light"}], target_id="boot:profile")
    boot_dark = svc.ink("boot", [{"content": "私密亲密偏好", "sensitivity": "dark"}], target_id="boot:intimate")
    diary_e = svc.ink("diary", [{"content": "普通日记条目", "sensitivity": "light"}])

    # Dual-target guard on soft_delete & restore
    with pytest.raises(ValidationError) as exc_sd:
        svc.mend("soft_delete", entry_id=diary_e["entry_id"], doc_id=diary_e["doc_id"], reason="测试双目标")
    assert exc_sd.value.code == "ambiguous_target"

    with pytest.raises(ValidationError) as exc_rs:
        svc.mend("restore", entry_id=diary_e["entry_id"], doc_id=diary_e["doc_id"])
    assert exc_rs.value.code == "ambiguous_target"

    # Boot delete protection via doc_id and entry_id (light boot)
    with pytest.raises(PermissionDeniedError) as exc_boot_doc:
        svc.mend("soft_delete", doc_id="boot:profile", reason="误删开机本")
    assert exc_boot_doc.value.code == "boot_delete_not_allowed"

    with pytest.raises(PermissionDeniedError) as exc_boot_ent:
        svc.mend("soft_delete", entry_id=boot_e["entry_id"], reason="误删开机条目")
    assert exc_boot_ent.value.code == "boot_delete_not_allowed"

    # Dark boot: hidden as 404 when include_dark=False; rejected as boot_delete_not_allowed when include_dark=True
    with pytest.raises(NotFoundError) as exc_dark_hidden:
        svc.mend("soft_delete", doc_id="boot:intimate", reason="探测暗区开机本", include_dark=False)
    assert exc_dark_hidden.value.code == "doc_not_found"

    with pytest.raises(PermissionDeniedError) as exc_dark_boot_doc:
        svc.mend("soft_delete", doc_id="boot:intimate", reason="删暗区开机本", include_dark=True)
    assert exc_dark_boot_doc.value.code == "boot_delete_not_allowed"

    with pytest.raises(PermissionDeniedError) as exc_dark_boot_ent:
        svc.mend("soft_delete", entry_id=boot_dark["entry_id"], reason="删暗区开机条目", include_dark=True)
    assert exc_dark_boot_ent.value.code == "boot_delete_not_allowed"


# ---------------------------------------------------------------------------
# A2. Two-stage preview + 300s one-shot confirm_token for 4 high-risk paths
# ---------------------------------------------------------------------------


def test_a2_two_stage_confirm_token_all_four_paths_and_failure_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _make_service(tmp_path)
    t0 = "2026-12-25T10:00:00+08:00"
    t_valid = "2026-12-25T10:04:00+08:00"
    t_expired = "2026-12-25T10:05:01+08:00"

    # 1) set_sensitivity dark -> light
    e_dark = svc.ink(
        "diary",
        [{"seg_id": "s_d", "content": "深夜暗区记录内容", "sensitivity": "dark"}],
        occurred_start=t0,
        server_received_at=t0,
    )
    # Must validate non-empty reason BEFORE issuing preview token
    with pytest.raises(ValidationError) as exc_reason:
        svc.mend("set_sensitivity", entry_id=e_dark["entry_id"], sensitivity="light", include_dark=True, now=t0)
    assert exc_reason.value.code == "reason_required"

    # Legacy confirm_declassify=True MUST NOT bypass confirm_token
    stage1 = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        confirm_declassify=True,
        reason="已核实可转明区",
        include_dark=True,
        now=t0,
    )
    assert stage1["requires_confirmation"] is True
    assert stage1["action"] == "set_sensitivity"
    assert stage1["expires_in_seconds"] == 300
    assert stage1["preview"]["entry_id"] == e_dark["entry_id"]
    assert stage1["preview"]["affected_seg_ids"] == ["s_d"]
    token1 = stage1["confirm_token"]

    # DB was NOT mutated on Stage 1
    assert svc.leaf("get_entry", entry_id=e_dark["entry_id"], include_dark=True)["entry"]["has_dark"] is True

    # Invalid token fails closed
    with pytest.raises(PermissionDeniedError) as exc_inv:
        svc.mend(
            "set_sensitivity",
            entry_id=e_dark["entry_id"],
            sensitivity="light",
            reason="已核实可转明区",
            confirm_token="cfm_nonexistent",
            include_dark=True,
            now=t_valid,
        )
    assert exc_inv.value.code == "confirm_token_invalid"

    # Payload mismatch fails closed
    with pytest.raises(PermissionDeniedError) as exc_mis:
        svc.mend(
            "set_sensitivity",
            entry_id=e_dark["entry_id"],
            sensitivity="light",
            reason="改了理由导致摘要不匹配",
            confirm_token=token1,
            include_dark=True,
            now=t_valid,
        )
    assert exc_mis.value.code == "confirm_token_mismatch"

    # Stage 2 succeeds with matching token
    done1 = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        reason="已核实可转明区",
        confirm_token=token1,
        include_dark=True,
        now=t_valid,
    )
    assert done1["has_dark"] is False
    assert done1["changed_to_light_seg_ids"] == ["s_d"]

    # Replaying used token fails closed (re-darkening first so declassify path triggers)
    svc.mend("set_sensitivity", entry_id=e_dark["entry_id"], sensitivity="dark", include_dark=True, now=t_valid)
    with pytest.raises(PermissionDeniedError) as exc_used:
        svc.mend(
            "set_sensitivity",
            entry_id=e_dark["entry_id"],
            sensitivity="light",
            reason="已核实可转明区",
            confirm_token=token1,
            include_dark=True,
            now=t_valid,
        )
    assert exc_used.value.code == "confirm_token_used"

    # Expired token fails closed and gets pruned (TTL bound to real server UTC clock)
    utc_clock = [datetime(2026, 12, 25, 2, 0, 0, tzinfo=timezone.utc)]
    monkeypatch.setattr(svc, "_real_now_utc", lambda: utc_clock[0])
    stage1_exp = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        reason="超时测试",
        include_dark=True,
        now=t0,
    )
    utc_clock[0] = utc_clock[0] + timedelta(seconds=301)
    with pytest.raises(PermissionDeniedError) as exc_exp:
        svc.mend(
            "set_sensitivity",
            entry_id=e_dark["entry_id"],
            sensitivity="light",
            reason="超时测试",
            confirm_token=stage1_exp["confirm_token"],
            include_dark=True,
            now=t_expired,
        )
    assert exc_exp.value.code == "confirm_token_expired"
    assert stage1_exp["confirm_token"] not in svc._confirm_tokens

    # 2) edit_entry removing/downgrading existing dark segment
    e_edit = svc.ink(
        "diary",
        [
            {"seg_id": "s1", "content": "日常段", "sensitivity": "light"},
            {"seg_id": "s2", "content": "暗区段原文", "sensitivity": "dark"},
        ],
        occurred_start=t0,
        server_received_at=t0,
    )
    # Keeping dark segment dark requires NO confirm_token
    keep_dark_res = svc.mend(
        "edit_entry",
        entry_id=e_edit["entry_id"],
        expected_version=1,
        segments=[
            {"seg_id": "s1", "content": "日常段更新", "sensitivity": "light"},
            {"seg_id": "s2", "content": "暗区段微调", "sensitivity": "dark"},
        ],
        include_dark=True,
        now=t0,
    )
    assert keep_dark_res["version"] == 2

    # Removing dark segment with confirm_remove_dark=True still requires Stage 1 confirm_token
    edit_stage1 = svc.mend(
        "edit_entry",
        entry_id=e_edit["entry_id"],
        expected_version=2,
        segments=[{"seg_id": "s1", "content": "只留日常段", "sensitivity": "light"}],
        confirm_remove_dark=True,
        include_dark=True,
        now=t0,
    )
    assert edit_stage1["requires_confirmation"] is True
    assert edit_stage1["preview"]["affected_seg_ids"] == ["s2"]
    edit_done = svc.mend(
        "edit_entry",
        entry_id=e_edit["entry_id"],
        expected_version=2,
        segments=[{"seg_id": "s1", "content": "只留日常段", "sensitivity": "light"}],
        confirm_token=edit_stage1["confirm_token"],
        include_dark=True,
        now=t_valid,
    )
    assert edit_done["version"] == 3
    assert edit_done["has_dark"] is False

    # 3) undo_entry declassifying or removing dark segments
    e_undo = svc.ink(
        "diary",
        [{"seg_id": "u1", "content": "最初明区内容", "sensitivity": "light"}],
        occurred_start=t0,
        server_received_at=t0,
    )
    svc.mend("set_sensitivity", entry_id=e_undo["entry_id"], sensitivity="dark", include_dark=True, now=t0)
    # Undo to v1 declassifies -> must require reason first
    with pytest.raises(ValidationError) as exc_u_reason:
        svc.mend("undo_entry", entry_id=e_undo["entry_id"], expected_version=2, include_dark=True, now=t0)
    assert exc_u_reason.value.code == "reason_required"

    undo_s1 = svc.mend(
        "undo_entry",
        entry_id=e_undo["entry_id"],
        expected_version=2,
        confirm_declassify=True,
        reason="误调密级撤回",
        include_dark=True,
        now=t0,
    )
    assert undo_s1["requires_confirmation"] is True
    assert undo_s1["preview"]["would_declassify_dark"] is True
    undo_done = svc.mend(
        "undo_entry",
        entry_id=e_undo["entry_id"],
        expected_version=2,
        reason="误调密级撤回",
        confirm_token=undo_s1["confirm_token"],
        include_dark=True,
        now=t_valid,
    )
    assert undo_done["version"] == 3
    assert undo_done["has_dark"] is False

    # 4) soft_delete(doc_id=...) entire doc requires confirm_token, while single entry does NOT
    t_e1 = svc.ink("topic", [{"content": "主题条目1", "sensitivity": "light"}], target_id="topic:proj-a", server_received_at=t0)
    t_e2 = svc.ink("topic", [{"content": "主题条目2", "sensitivity": "light"}], target_id="topic:proj-a", server_received_at=t0)

    # Single-entry soft_delete executes immediately without confirm_token
    sd_single = svc.mend("soft_delete", entry_id=t_e1["entry_id"], reason="删单条测试", now=t0)
    assert sd_single["soft_deleted"] is True

    # Whole-doc soft_delete requires Stage 1 -> Stage 2
    doc_s1 = svc.mend("soft_delete", doc_id="topic:proj-a", reason="整本清理", now=t0)
    assert doc_s1["requires_confirmation"] is True
    assert doc_s1["preview"]["doc_slug"] == "topic:proj-a"
    assert doc_s1["preview"]["active_entry_count"] == 1
    assert doc_s1["preview"]["entry_ids"] == [t_e2["entry_id"]]

    # Mutating the doc invalidates state_fingerprint -> confirm_token_mismatch
    svc.ink("topic", [{"content": "中途新写入条目", "sensitivity": "light"}], target_id="topic:proj-a", server_received_at=t_valid)
    with pytest.raises(PermissionDeniedError) as exc_fp:
        svc.mend("soft_delete", doc_id="topic:proj-a", reason="整本清理", confirm_token=doc_s1["confirm_token"], now=t_valid)
    assert exc_fp.value.code == "confirm_token_mismatch"

    # Fresh Stage 1 -> Stage 2 succeeds
    doc_s1_fresh = svc.mend("soft_delete", doc_id="topic:proj-a", reason="整本清理", now=t_valid)
    assert doc_s1_fresh["preview"]["active_entry_count"] == 2
    doc_done = svc.mend(
        "soft_delete",
        doc_id="topic:proj-a",
        reason="整本清理",
        confirm_token=doc_s1_fresh["confirm_token"],
        now=t_valid,
    )
    assert doc_done["soft_deleted"] is True
    assert len(doc_done["entry_ids"]) == 2


# ---------------------------------------------------------------------------
# A3. Strict per-action parameter allowlist on all 5 action-multiplexed tools
# ---------------------------------------------------------------------------


def test_a3_strict_per_action_parameter_allowlists(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # leaf
    with pytest.raises(ValidationError) as exc1:
        svc.leaf("get_doc", doc_id="boot:profile", status="pending")
    assert exc1.value.code == "unsupported_parameters"
    assert exc1.value.details == {"action": "get_doc", "unsupported_parameters": ["status"]}

    with pytest.raises(ValidationError) as exc2:
        svc.leaf("get_entry", entry_id="ent_x", doc_type="diary", include_archived=True)
    assert exc2.value.code == "unsupported_parameters"
    assert exc2.value.details["unsupported_parameters"] == ["doc_type", "include_archived"]

    with pytest.raises(ValidationError) as exc3:
        svc.leaf("list_conflicts", doc_id="boot:profile")
    assert exc3.value.code == "unsupported_parameters"
    assert exc3.value.details["unsupported_parameters"] == ["doc_id"]

    # mend
    with pytest.raises(ValidationError) as exc4:
        svc.mend("patch_entry", entry_id="ent_x", expected_version=1, patches=[{"old_text": "a", "new_text": "b"}], status="archived")
    assert exc4.value.code == "unsupported_parameters"
    assert exc4.value.details["unsupported_parameters"] == ["status"]

    with pytest.raises(ValidationError) as exc5:
        svc.mend("dismiss_conflict", conflict_id="cfl_x", sensitivity="dark", target_version=1)
    assert exc5.value.code == "unsupported_parameters"
    assert exc5.value.details["unsupported_parameters"] == ["sensitivity", "target_version"]

    # bookmark
    with pytest.raises(ValidationError) as exc6:
        svc.bookmark("close", bookmark_id="bm_x", title="不该传标题")
    assert exc6.value.code == "unsupported_parameters"
    assert exc6.value.details["unsupported_parameters"] == ["title"]

    with pytest.raises(ValidationError) as exc7:
        svc.bookmark("list", content="不该传正文")
    assert exc7.value.code == "unsupported_parameters"
    assert exc7.value.details["unsupported_parameters"] == ["content"]

    # remind
    with pytest.raises(ValidationError) as exc8:
        svc.remind("complete", reminder_id="rem_x", snooze_minutes=15)
    assert exc8.value.code == "unsupported_parameters"
    assert exc8.value.details["unsupported_parameters"] == ["snooze_minutes"]

    with pytest.raises(ValidationError) as exc9:
        svc.remind("delete", reminder_id="rem_x", only_due=True)
    assert exc9.value.code == "unsupported_parameters"
    assert exc9.value.details["unsupported_parameters"] == ["only_due"]

    # postcard
    with pytest.raises(ValidationError) as exc10:
        svc.postcard("archive", postcard_id="pc_x", content="不应传内容")
    assert exc10.value.code == "unsupported_parameters"
    assert exc10.value.details["unsupported_parameters"] == ["content"]

    with pytest.raises(ValidationError) as exc11:
        svc.postcard("list", postcard_id="pc_x")
    assert exc11.value.code == "unsupported_parameters"
    assert exc11.value.details["unsupported_parameters"] == ["postcard_id"]

    # Default MCP/REST params (limit=50, offset=0, False booleans) pass cleanly
    assert svc.leaf("list_conflicts", limit=50, offset=0, include_dark=False, include_archived=False)["total"] == 0


# ---------------------------------------------------------------------------
# A4. ink dark ID leak fix & Phase-1.5 auto-upgraded / inherited retry fix
# ---------------------------------------------------------------------------


def test_a4_ink_dark_id_leak_and_phase15_auto_upgraded_retry(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    explicit_term = svc.scanner._terms[0]

    # 1) ink idempotency_key conflict: dark existing + light incoming MUST omit existing_entry_id
    e_dark = svc.ink(
        "diary",
        [{"content": "暗区原记录", "sensitivity": "dark"}],
        idempotency_key="idem-ink-dark",
    )
    with pytest.raises(ConflictError) as exc_dark_leak:
        svc.ink(
            "diary",
            [{"content": "明区碰撞探测", "sensitivity": "light"}],
            idempotency_key="idem-ink-dark",
        )
    assert exc_dark_leak.value.code == "idempotency_conflict"
    assert "existing_entry_id" not in exc_dark_leak.value.details

    # Dark incoming vs dark existing still includes existing_entry_id
    with pytest.raises(ConflictError) as exc_dark_dark:
        svc.ink(
            "diary",
            [{"content": "暗区不同内容", "sensitivity": "dark"}],
            idempotency_key="idem-ink-dark",
        )
    assert exc_dark_dark.value.details["existing_entry_id"] == e_dark["entry_id"]

    # Light vs light includes existing_entry_id
    e_light = svc.ink("diary", [{"content": "明区原记录", "sensitivity": "light"}], idempotency_key="idem-ink-light")
    with pytest.raises(ConflictError) as exc_light_light:
        svc.ink("diary", [{"content": "明区不同内容", "sensitivity": "light"}], idempotency_key="idem-ink-light")
    assert exc_light_light.value.details["existing_entry_id"] == e_light["entry_id"]

    # 2) Phase-1.5 auto-upgraded by wordlist or dark source_entry_id -> genuine retry succeeds idempotently!
    bm1 = svc.bookmark(
        "upsert",
        idempotency_key="idem-bm-wl",
        title=f"记录 {explicit_term} 状态",
        kind="ongoing",
        sensitivity="light",
    )
    assert bm1["auto_upgraded"] is True
    assert bm1["bookmark"]["sensitivity"] == "dark"
    bm1_retry = svc.bookmark(
        "upsert",
        idempotency_key="idem-bm-wl",
        title=f"记录 {explicit_term} 状态",
        kind="ongoing",
        sensitivity="light",
    )
    assert bm1_retry["deduplicated"] is True
    assert bm1_retry["dedup_reason"] == "idempotency_key"
    assert bm1_retry["bookmark"]["id"] == bm1["bookmark"]["id"]

    # Mismatch on that key from light caller hides existing_bookmark_id
    with pytest.raises(ConflictError) as exc_bm_mis:
        svc.bookmark("upsert", idempotency_key="idem-bm-wl", title="换个普通标题", kind="ongoing", sensitivity="light")
    assert "existing_bookmark_id" not in exc_bm_mis.value.details

    # bookmark(append_log) auto-upgraded retry succeeds idempotently
    bm_light = svc.bookmark("upsert", title="普通书签", kind="ongoing")
    log1 = svc.bookmark(
        "append_log",
        bookmark_id=bm_light["bookmark"]["id"],
        idempotency_key="idem-log-wl",
        content=f"打卡 {explicit_term}",
        sensitivity="light",
    )
    assert log1["auto_upgraded"] is True
    log1_retry = svc.bookmark(
        "append_log",
        bookmark_id=bm_light["bookmark"]["id"],
        idempotency_key="idem-log-wl",
        content=f"打卡 {explicit_term}",
        sensitivity="light",
    )
    assert log1_retry["deduplicated"] is True
    assert log1_retry["dedup_reason"] == "idempotency_key"
    assert log1_retry["appended_log"]["id"] == log1["appended_log"]["id"]

    # remind(upsert) inheriting dark from source_entry_id -> retry succeeds idempotently
    rem1 = svc.remind(
        "upsert",
        idempotency_key="idem-rem-src",
        title="关联暗条目的提醒",
        source_entry_id=e_dark["entry_id"],
        sensitivity="light",
    )
    assert rem1["inherited_dark"] is True
    assert rem1["reminder"]["sensitivity"] == "dark"
    rem1_retry = svc.remind(
        "upsert",
        idempotency_key="idem-rem-src",
        title="关联暗条目的提醒",
        source_entry_id=e_dark["entry_id"],
        sensitivity="light",
    )
    assert rem1_retry["deduplicated"] is True
    assert rem1_retry["dedup_reason"] == "idempotency_key"

    with pytest.raises(ConflictError) as exc_rem_mis:
        svc.remind("upsert", idempotency_key="idem-rem-src", title="不同标题", sensitivity="light")
    assert "existing_reminder_id" not in exc_rem_mis.value.details

    # postcard(write) auto-upgraded retry succeeds idempotently
    pc1 = svc.postcard(
        "write",
        idempotency_key="idem-pc-wl",
        channel="talk",
        content=f"留话 {explicit_term}",
        sensitivity="light",
    )
    assert pc1["auto_upgraded"] is True
    pc1_retry = svc.postcard(
        "write",
        idempotency_key="idem-pc-wl",
        channel="talk",
        content=f"留话 {explicit_term}",
        sensitivity="light",
    )
    assert pc1_retry["deduplicated"] is True
    assert pc1_retry["dedup_reason"] == "idempotency_key"

    with pytest.raises(ConflictError) as exc_pc_mis:
        svc.postcard("write", idempotency_key="idem-pc-wl", channel="talk", content="不同明区内容", sensitivity="light")
    assert "existing_postcard_id" not in exc_pc_mis.value.details


# ---------------------------------------------------------------------------
# A5. remind(complete) idempotency + anchor preservation + real v3 -> v4 migration
# ---------------------------------------------------------------------------


def test_a5_v3_to_v4_migration_zero_data_loss_and_anchor_backfill(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v3.db"
    # Build a real v3 SQLite database first, then downgrade schema of reminders to v3 layout
    db = Database(db_path, user_tz="Asia/Shanghai")
    db.init_db()
    with db.write_tx() as conn:
        conn.execute("DROP INDEX IF EXISTS idx_reminders_last_complete_key")
        conn.execute("DROP TABLE reminders")
        conn.execute(
            """
            CREATE TABLE reminders (
                id                  TEXT PRIMARY KEY,
                idempotency_key     TEXT UNIQUE,
                title               TEXT NOT NULL,
                notes               TEXT,
                due_at              TEXT,
                recurrence          TEXT CHECK (recurrence IN ('daily', 'weekly', 'monthly', 'yearly', 'every_n_days')),
                recurrence_interval INTEGER,
                sensitivity         TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
                source_entry_id     TEXT REFERENCES entries(id),
                completed_at        TEXT,
                snoozed_until       TEXT,
                deleted_at          TEXT,
                updated_at          TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO reminders (id, title, due_at, recurrence, recurrence_interval, sensitivity, updated_at)
            VALUES
                ('rem_rec_v3', '每月31号缴费', '2026-01-31T09:00:00+08:00', 'monthly', 1, 'light', '2026-01-01T09:00:00+08:00'),
                ('rem_once_v3', '一次性待办', '2026-01-15T09:00:00+08:00', NULL, NULL, 'light', '2026-01-01T09:00:00+08:00')
            """
        )
        conn.execute("PRAGMA user_version = 3")

    # Re-run init_db() -> real v3 -> v4 -> v5 -> v6 migration
    db2 = Database(db_path, user_tz="Asia/Shanghai")
    db2.init_db()
    with db2.read_conn() as conn:
        ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        assert ver == CURRENT_SCHEMA_VERSION == 6
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(reminders)").fetchall()}
        assert {"anchor_due_at", "last_complete_key", "last_complete_result_json"} <= cols
        idx_names = {r["name"] for r in conn.execute("PRAGMA index_list(reminders)").fetchall()}
        assert "idx_reminders_last_complete_key" in idx_names

        rec_row = conn.execute("SELECT * FROM reminders WHERE id = 'rem_rec_v3'").fetchone()
        once_row = conn.execute("SELECT * FROM reminders WHERE id = 'rem_once_v3'").fetchone()
        assert rec_row["anchor_due_at"] == "2026-01-31T09:00:00+08:00"
        assert once_row["anchor_due_at"] is None


def test_a5_remind_complete_idempotency_and_month_end_leap_day_anchor(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # 1) One-shot reminder: idempotent repeat complete (no 409)
    once = svc.remind("upsert", title="买牛奶", now="2026-01-10T09:00:00+08:00")["reminder"]
    c1 = svc.remind("complete", reminder_id=once["id"], idempotency_key="once-k1", now="2026-01-10T10:00:00+08:00")
    assert c1["recurred"] is False
    assert c1["already_completed"] is False
    assert c1["deduplicated"] is False

    c1_key_retry = svc.remind("complete", reminder_id=once["id"], idempotency_key="once-k1", now="2026-01-10T10:01:00+08:00")
    assert c1_key_retry["deduplicated"] is True
    assert c1_key_retry["dedup_reason"] == "idempotency_key"

    c1_again = svc.remind("complete", reminder_id=once["id"], now="2026-01-10T10:02:00+08:00")
    assert c1_again["recurred"] is False
    assert c1_again["already_completed"] is True
    assert c1_again["deduplicated"] is True
    assert c1_again["dedup_reason"] == "already_completed"

    # 2) Monthly Jan 31 -> Feb 28 -> Mar 31 (plus retry never double-advances!)
    m_rem = svc.remind(
        "upsert",
        title="月末对账",
        due_at="2026-01-31T09:00:00+08:00",
        recurrence="monthly",
        now="2026-01-01T09:00:00+08:00",
    )["reminder"]
    assert m_rem["anchor_due_at"] == "2026-01-31T09:00:00+08:00"

    mc1 = svc.remind("complete", reminder_id=m_rem["id"], idempotency_key="m-k1", now="2026-01-31T10:00:00+08:00")
    assert mc1["recurred"] is True
    assert mc1["deduplicated"] is False
    assert mc1["next_due_at"] == "2026-02-28T09:00:00+08:00"
    assert mc1["reminder"]["anchor_due_at"] == "2026-01-31T09:00:00+08:00"

    # Network retry with same idempotency_key -> does NOT advance to March!
    mc1_retry = svc.remind("complete", reminder_id=m_rem["id"], idempotency_key="m-k1", now="2026-01-31T10:00:05+08:00")
    assert mc1_retry["deduplicated"] is True
    assert mc1_retry["dedup_reason"] == "idempotency_key"
    assert mc1_retry["next_due_at"] == "2026-02-28T09:00:00+08:00"
    assert mc1_retry["reminder"]["due_at"] == "2026-02-28T09:00:00+08:00"

    # Complete Feb occurrence (even early at 08:00 before 09:00) -> advances strictly > max(now, due_at) to Mar 31!
    mc2 = svc.remind("complete", reminder_id=m_rem["id"], idempotency_key="m-k2", now="2026-02-28T08:00:00+08:00")
    assert mc2["next_due_at"] == "2026-03-31T09:00:00+08:00"
    assert mc2["reminder"]["anchor_due_at"] == "2026-01-31T09:00:00+08:00"

    # Reusing key on another reminder raises idempotency_conflict
    other = svc.remind("upsert", title="另一个提醒", now="2026-01-10T09:00:00+08:00")["reminder"]
    with pytest.raises(ConflictError) as exc_cross:
        svc.remind("complete", reminder_id=other["id"], idempotency_key="m-k2", now="2026-03-01T09:00:00+08:00")
    assert exc_cross.value.code == "idempotency_conflict"
    assert exc_cross.value.details["existing_reminder_id"] == m_rem["id"]

    # Dark completion key conflict hides existing_reminder_id when include_dark=False
    dark_rem = svc.remind("upsert", title="暗提醒", sensitivity="dark", now="2026-01-10T09:00:00+08:00")["reminder"]
    svc.remind("complete", reminder_id=dark_rem["id"], idempotency_key="dark-ck", include_dark=True, now="2026-01-10T11:00:00+08:00")
    with pytest.raises(ConflictError) as exc_dark_ck:
        svc.remind("complete", reminder_id=other["id"], idempotency_key="dark-ck", include_dark=False, now="2026-01-10T11:05:00+08:00")
    assert exc_dark_ck.value.code == "idempotency_conflict"
    assert "existing_reminder_id" not in exc_dark_ck.value.details

    # 3) Yearly leap day: 2024-02-29 -> 2025-02-28 -> 2026-02-28 -> 2027-02-28 -> 2028-02-29
    leap = svc.remind(
        "upsert",
        title="闰日纪念",
        due_at="2024-02-29T09:00:00+08:00",
        recurrence="yearly",
        now="2024-02-01T09:00:00+08:00",
    )["reminder"]
    r25 = svc.remind("complete", reminder_id=leap["id"], now="2024-02-29T10:00:00+08:00")
    assert r25["next_due_at"] == "2025-02-28T09:00:00+08:00"
    r26 = svc.remind("complete", reminder_id=leap["id"], now="2025-02-28T10:00:00+08:00")
    assert r26["next_due_at"] == "2026-02-28T09:00:00+08:00"
    r27 = svc.remind("complete", reminder_id=leap["id"], now="2026-02-28T10:00:00+08:00")
    assert r27["next_due_at"] == "2027-02-28T09:00:00+08:00"
    r28 = svc.remind("complete", reminder_id=leap["id"], now="2027-02-28T10:00:00+08:00")
    assert r28["next_due_at"] == "2028-02-29T09:00:00+08:00"


# ---------------------------------------------------------------------------
# A6. Dark-existence isolation (include_dark=False) on write paths
# ---------------------------------------------------------------------------


def test_a6_dark_existence_isolation_on_write_paths(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Phase 1.5 dark objects hidden with identical 404 as nonexistent ID
    bm_dark = svc.bookmark("upsert", title="暗书签", kind="ongoing", sensitivity="dark")["bookmark"]["id"]
    for call in (
        lambda: svc.bookmark("upsert", bookmark_id=bm_dark, title="改暗书签"),
        lambda: svc.bookmark("append_log", bookmark_id=bm_dark, content="打卡"),
        lambda: svc.bookmark("close", bookmark_id=bm_dark),
        lambda: svc.bookmark("list", bookmark_id=bm_dark),
    ):
        with pytest.raises(NotFoundError) as exc:
            call()
        assert exc.value.code == "bookmark_not_found"
        assert exc.value.message == f"Bookmark not found: {bm_dark}"

    rem_dark = svc.remind("upsert", title="暗提醒", sensitivity="dark")["reminder"]["id"]
    for call in (
        lambda: svc.remind("upsert", reminder_id=rem_dark, title="改暗提醒"),
        lambda: svc.remind("complete", reminder_id=rem_dark),
        lambda: svc.remind("snooze", reminder_id=rem_dark, snooze_minutes=30),
        lambda: svc.remind("delete", reminder_id=rem_dark),
    ):
        with pytest.raises(NotFoundError) as exc:
            call()
        assert exc.value.code == "reminder_not_found"
        assert exc.value.message == f"Reminder not found: {rem_dark}"

    pc_dark = svc.postcard("write", channel="talk", content="暗明信片", sensitivity="dark")["postcard"]["id"]
    with pytest.raises(NotFoundError) as exc_pc:
        svc.postcard("archive", postcard_id=pc_dark)
    assert exc_pc.value.code == "postcard_not_found"
    assert exc_pc.value.message == f"Postcard not found: {pc_dark}"

    # Pure-dark entry & dark topic hidden with 404 on mend
    dark_topic = svc.ink(
        "topic",
        [{"content": "暗主题内容", "sensitivity": "dark"}],
        target_id="topic:secret-vault",
        fixed_sensitivity="dark",
    )
    with pytest.raises(NotFoundError) as exc_dt:
        svc.mend("set_doc_status", doc_id="topic:secret-vault", status="archived")
    assert exc_dt.value.code == "doc_not_found"

    pure_dark = svc.ink("diary", [{"seg_id": "d1", "content": "纯暗区秘密", "sensitivity": "dark"}])
    with pytest.raises(NotFoundError) as exc_pd:
        svc.mend("patch_entry", entry_id=pure_dark["entry_id"], expected_version=1, patches=[{"old_text": "纯暗区", "new_text": "x"}])
    assert exc_pd.value.code == "entry_not_found"
    with pytest.raises(NotFoundError) as exc_pd2:
        svc.mend("soft_delete", entry_id=pure_dark["entry_id"], reason="测试")
    assert exc_pd2.value.code == "entry_not_found"

    # Dark part & dark conflict hidden with 404 on supersede_part / dismiss_conflict / set_resurface
    dark_part_id = pure_dark["part_ids"][0]
    with pytest.raises(NotFoundError) as exc_dp:
        svc.mend("set_resurface", part_id=dark_part_id, allow_resurface=False)
    assert exc_dp.value.code == "part_not_found"

    e_old_d = svc.ink("diary", [{"content": "我住在杭州", "sensitivity": "dark"}], occurred_start="2026-12-01T10:00:00+08:00")
    e_new_d = svc.ink("diary", [{"content": "我搬到上海了", "sensitivity": "dark"}], occurred_start="2026-12-02T10:00:00+08:00")
    worker = DerivationWorker(svc)
    worker.drain()
    dark_conflicts = svc.list_conflicts(include_dark=True)["conflicts"]
    assert len(dark_conflicts) >= 1
    cfl_id = dark_conflicts[0]["id"]
    with pytest.raises(NotFoundError) as exc_cfl1:
        svc.mend("dismiss_conflict", conflict_id=cfl_id)
    assert exc_cfl1.value.code == "conflict_not_found"
    with pytest.raises(NotFoundError) as exc_cfl2:
        svc.mend("supersede_part", conflict_id=cfl_id)
    assert exc_cfl2.value.code == "conflict_not_found"

    # Mixed entry behavior when include_dark=False
    mixed = svc.ink(
        "diary",
        [
            {"seg_id": "m_light", "content": "白天去公园散步", "sensitivity": "light"},
            {"seg_id": "m_dark", "content": "深夜秘密暗号XYZ", "sensitivity": "dark"},
        ],
    )
    # patch_entry on mixed entry with include_dark=False -> dark_access_required (matches other mend write ops)
    with pytest.raises(PermissionDeniedError) as exc_patch_dark:
        svc.mend(
            "patch_entry",
            entry_id=mixed["entry_id"],
            expected_version=1,
            patches=[{"old_text": "秘密暗号XYZ", "new_text": "改掉"}],
            include_dark=False,
        )
    assert exc_patch_dark.value.code == "dark_access_required"

    with pytest.raises(PermissionDeniedError) as exc_patch_light_in_mixed:
        svc.mend(
            "patch_entry",
            entry_id=mixed["entry_id"],
            expected_version=1,
            patches=[{"old_text": "去公园散步", "new_text": "去湖边散步"}],
            include_dark=False,
        )
    assert exc_patch_light_in_mixed.value.code == "dark_access_required"

    # Dark segment remains intact in DB
    full_entry = svc.leaf("get_entry", entry_id=mixed["entry_id"], include_dark=True)["entry"]
    assert full_entry["has_dark"] is True
    assert full_entry["segments"][1]["content"] == "深夜秘密暗号XYZ"

    # set_sensitivity(dark) on dark seg_id in light mode -> segment_not_found
    with pytest.raises(NotFoundError) as exc_seg_nf:
        svc.mend("set_sensitivity", entry_id=mixed["entry_id"], sensitivity="dark", seg_ids=["m_dark"], include_dark=False)
    assert exc_seg_nf.value.code == "segment_not_found"

    # Mixed entry write ops requiring include_dark=True -> dark_access_required
    for call in (
        lambda: svc.mend("set_sensitivity", entry_id=mixed["entry_id"], sensitivity="light", reason="降密"),
        lambda: svc.mend("edit_entry", entry_id=mixed["entry_id"], expected_version=1, segments=[{"seg_id": "m_light", "content": "重编", "sensitivity": "light"}]),
        lambda: svc.mend("undo_entry", entry_id=mixed["entry_id"], expected_version=1),
        lambda: svc.mend("soft_delete", entry_id=mixed["entry_id"], reason="删混合条目"),
    ):
        with pytest.raises(PermissionDeniedError) as exc_dar:
            call()
        assert exc_dar.value.code == "dark_access_required"

    # Soft-delete mixed entry with include_dark=True, then restore without include_dark -> dark_access_required
    svc.mend("soft_delete", entry_id=mixed["entry_id"], reason="测试软删混合条目", include_dark=True)
    with pytest.raises(PermissionDeniedError) as exc_restore_dar:
        svc.mend("restore", entry_id=mixed["entry_id"], include_dark=False)
    assert exc_restore_dar.value.code == "dark_access_required"
    assert svc.mend("restore", entry_id=mixed["entry_id"], include_dark=True)["restored"] is True


# ---------------------------------------------------------------------------
# A7. wake truncation transparency + actionable IDs + full bookmark logs
# ---------------------------------------------------------------------------


def test_a7_wake_truncation_transparency_ids_and_full_bookmark_logs(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, wake_include_conflicts=True)
    today = "2026-12-25"
    yesterday = "2026-12-24"
    now_str = f"{today}T12:00:00+08:00"

    # 12 today fallbacks -> capped at 10 with explicit notice & entry_id tags
    today_ids: list[str] = []
    for i in range(12):
        res = svc.ink(
            "diary",
            [{"content": f"今日事件第{i:02d}条内容", "sensitivity": "light"}],
            occurred_start=f"{today}T09:{i:02d}:00+08:00",
            server_received_at=f"{today}T09:{i:02d}:00+08:00",
            enqueue_summary=False,
            enqueue_derive=False,
        )
        today_ids.append(res["entry_id"])

    # 7 dirty-day fallbacks on yesterday, including one >160 chars
    long_text = "昨天发生了一件非常长非常详细的事情" * 15  # > 160 chars
    svc.ink(
        "diary",
        [{"content": long_text, "sensitivity": "light"}],
        occurred_start=f"{yesterday}T08:00:00+08:00",
        server_received_at=f"{yesterday}T08:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    for i in range(6):
        svc.ink(
            "diary",
            [{"content": f"昨日补充记录_{i}", "sensitivity": "light"}],
            occurred_start=f"{yesterday}T09:{i:02d}:00+08:00",
            server_received_at=f"{yesterday}T09:{i:02d}:00+08:00",
            enqueue_summary=False,
            enqueue_derive=False,
        )

    # Bookmark with 7 logs -> wake shows recent 5 + older-logs hint + bookmark ID
    bm = svc.bookmark("upsert", title="筹备跨年旅行", kind="ongoing", scope="talk", now=now_str)["bookmark"]
    for i in range(7):
        svc.bookmark(
            "append_log",
            bookmark_id=bm["id"],
            content=f"旅行进度第{i + 1}步",
            now=f"{today}T10:{i:02d}:00+08:00",
        )

    # Full bookmark logs via bookmark(list, bookmark_id=...)
    full_bm = svc.bookmark("list", bookmark_id=bm["id"], now=now_str)
    assert full_bm["total"] == 1
    assert len(full_bm["bookmarks"][0]["logs"]) == 7
    assert len(full_bm["bookmarks"][0]["recent_logs"]) == 5
    assert full_bm["bookmarks"][0]["log_count"] == 7

    # Reminder & Postcard IDs in wake
    rem = svc.remind("upsert", title="给猫换水", now=now_str)["reminder"]
    pc = svc.postcard("write", channel="talk", content="下个窗口记得看书签", now=now_str)["postcard"]

    # Insert 6 pending light conflicts so conflict_count (6) > expanded limit (5)
    p_rows = []
    for i in range(7):
        e_c = svc.ink(
            "topic",
            [{"content": f"冲突素材_{i}", "sensitivity": "light"}],
            target_id="topic:cfl-src",
            server_received_at=now_str,
            enqueue_derive=False,
        )
        p_rows.append(e_c["part_ids"][0])
    with svc.db.write_tx() as conn:
        for i in range(6):
            conn.execute(
                """
                INSERT INTO conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at)
                VALUES (?, ?, ?, ?, 'light', 'pending', ?)
                """,
                (f"cfl_test_{i}", p_rows[i + 1], p_rows[0], f"冲突依据{i}", now_str),
            )

    w = svc.wake(mode="day", now=now_str)
    dyn = w["dynamic_text"]

    # Today omission notice + entry_id shown
    assert f'今日兜底共 12 条，仅显示最近 10 条，完整原文请用 leaf(action="get_doc", doc_id="diary:{today}") 读取' in dyn
    assert f"[{today_ids[-1]}]" in dyn
    assert any(om["kind"] == "today_fallback" and om["omitted"] == 2 for om in w["fallback_omissions"])

    # Dirty day omission notice + char-count truncation marker
    assert f"…[已截 160/{len(long_text)}字]" in dyn
    assert f'兜底共 7 条，仅显示前 5 条，完整内容请用 leaf(action="get_doc", doc_id="diary:{yesterday}") 读取' in dyn

    # Actionable IDs & older bookmark logs notice
    assert f"(id: {bm['id']})" in dyn
    assert f'（更早 2 条，用 bookmark(action="list", bookmark_id="{bm["id"]}") 查看全部）' in dyn
    assert f"(id: {rem['id']})" in dyn
    assert f"(id: {pc['id']})" in dyn

    # Unexpanded pending conflicts notice
    assert '（另有 1 条待处理冲突未展开，用 leaf(action="list_conflicts") 查看全部）' in dyn

    # Over-budget notice when token_budget cannot be met after exhausting pruning queue
    w_tiny = svc.wake(mode="day", token_budget=10, now=now_str)
    assert w_tiny["over_budget"] is True
    assert "⚠ 已达裁剪极限：目标预算 10 tokens，当前约 " in w_tiny["dynamic_text"]
    assert "剩余核心区块无法继续裁剪" in w_tiny["dynamic_text"]


# ---------------------------------------------------------------------------
# A8. Fact & provenance boundaries + B6 /recall-hook truncation marker
# ---------------------------------------------------------------------------


def test_a8_and_b6_fact_provenance_quote_reminder_downgrade_and_hook_truncation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, auth_tokens=["tok-a8-test"])

    # 1) quote_reminder on ink (fresh + idempotency replay) vs verbatim=True / no quotes
    q_ink = svc.ink(
        "diary",
        [{"content": "她说「今晚想吃拉面」还补了“不要香菜”", "sensitivity": "light", "verbatim": False}],
        idempotency_key="idem-quote-1",
        author="user_quote",
        occurred_start="2026-12-01T20:00:00+08:00",
        server_received_at="2026-12-01T20:00:00+08:00",
    )
    expected_q_msg = "正文有 2 处引号（「」或 “”）。请确认是不是逐字原话；若确为原话请标 verbatim=True，不是请去掉引号。"
    assert q_ink["quote_reminder"] == expected_q_msg

    q_ink_replay = svc.ink(
        "diary",
        [{"content": "她说「今晚想吃拉面」还补了“不要香菜”", "sensitivity": "light", "verbatim": False}],
        idempotency_key="idem-quote-1",
        author="user_quote",
        occurred_start="2026-12-01T20:00:00+08:00",
        server_received_at="2026-12-01T20:00:00+08:00",
    )
    assert q_ink_replay["deduplicated"] is True
    assert q_ink_replay["quote_reminder"] == expected_q_msg

    # 5-min recent_window dedup on ink also preserves quote_reminder
    q_ink_win = svc.ink(
        "diary",
        [{"content": "她说「今晚想吃拉面」还补了“不要香菜”", "sensitivity": "light", "verbatim": False}],
        author="user_quote",
        occurred_start="2026-12-01T20:00:00+08:00",
        server_received_at="2026-12-01T20:02:00+08:00",
    )
    assert q_ink_win["deduplicated"] is True
    assert q_ink_win["dedup_reason"] == "recent_window"
    assert q_ink_win["quote_reminder"] == expected_q_msg

    v_ink = svc.ink(
        "diary",
        [{"content": "原话「绝不改写这一句」", "sensitivity": "light", "verbatim": True}],
        author="user_quote",
        occurred_start="2026-12-02T20:00:00+08:00",
        server_received_at="2026-12-02T20:00:00+08:00",
    )
    assert "quote_reminder" not in v_ink

    plain_ink = svc.ink(
        "diary",
        [{"content": "普通的日常散步记录，没有任何中文引号", "sensitivity": "light", "keep_longer": True}],
        author="assistant",
        occurred_start="2026-12-03T20:00:00+08:00",
        server_received_at="2026-12-03T20:00:00+08:00",
    )
    assert "quote_reminder" not in plain_ink

    # author="assistant" and author="mixed" with quotes do NOT trigger quote_reminder
    assistant_q_ink = svc.ink(
        "diary",
        [{"content": "助手总结提到「早点休息」这句话", "sensitivity": "light", "verbatim": False}],
        author="assistant",
        occurred_start="2026-12-03T20:10:00+08:00",
        server_received_at="2026-12-03T20:10:00+08:00",
    )
    assert "quote_reminder" not in assistant_q_ink

    mixed_q_ink = svc.ink(
        "diary",
        [{"content": "混合记录提到「晚安」", "sensitivity": "light", "verbatim": False}],
        author="mixed",
        occurred_start="2026-12-03T20:20:00+08:00",
        server_received_at="2026-12-03T20:20:00+08:00",
    )
    assert "quote_reminder" not in mixed_q_ink

    # 2) postcard(write) does NOT trigger quote_reminder (narrowed to ink user_quote + verbatim=False)
    pc_q = svc.postcard("write", channel="talk", content="记得转告「早点休息」", idempotency_key="pc-q1")
    assert "quote_reminder" not in pc_q
    pc_q_rep = svc.postcard("write", channel="talk", content="记得转告「早点休息」", idempotency_key="pc-q1")
    assert pc_q_rep["deduplicated"] is True
    assert "quote_reminder" not in pc_q_rep

    pc_plain = svc.postcard("write", channel="talk", content="普通交接无引号")
    assert "quote_reminder" not in pc_plain

    # 3) patch_entry & edit_entry downgrade author user_quote -> mixed (so no quote_reminder after downgrade)
    p_res = svc.mend(
        "patch_entry",
        entry_id=q_ink["entry_id"],
        expected_version=1,
        patches=[{"old_text": "不要香菜", "new_text": "多加溏心蛋"}],
    )
    assert p_res["author"] == "mixed"
    assert p_res["author_downgraded"] is True
    assert "quote_reminder" not in p_res
    assert svc.leaf("get_entry", entry_id=q_ink["entry_id"])["entry"]["author"] == "mixed"

    e_uq = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "原汁原味的一段话", "sensitivity": "light"}],
        author="user_quote",
        occurred_start="2026-12-04T10:00:00+08:00",
        server_received_at="2026-12-04T10:00:00+08:00",
    )
    ed_res = svc.mend(
        "edit_entry",
        entry_id=e_uq["entry_id"],
        expected_version=1,
        segments=[{"seg_id": "s1", "content": "编辑后带「引号」的正文", "sensitivity": "light"}],
    )
    assert ed_res["author"] == "mixed"
    assert ed_res["author_downgraded"] is True
    assert "quote_reminder" not in ed_res

    # 4) recall includes author across hybrid, exact, only_key, flashback
    r_hyb = svc.recall("绝不改写这一句", mode="hybrid")
    assert r_hyb["results"][0]["author"] == "user_quote"
    r_key = svc.recall(None, only_key=True)
    assert r_key["results"][0]["author"] == "assistant"
    r_fb = svc.recall(mode="flashback", flashback_seed=42, now="2026-12-25T12:00:00+08:00")
    assert r_fb["total"] >= 1
    assert all(h["author"] in ("user_quote", "assistant", "mixed", "human_edit") for h in r_fb["results"])

    # 5) wake static summary boundary declaration line
    seal_overdue_summaries(
        svc.db,
        config=svc.config,
        llm_provider=RuleBasedLLMProvider(),
        now="2026-12-25T12:00:00+08:00",
    )
    w_static = svc.wake(mode="day", now="2026-12-25T12:00:00+08:00")
    boundary_line = "> 以下日/周摘要仅为压缩概览，不是逐字原话；核对原话或细节请调 leaf 读取原文。"
    assert boundary_line in w_static["static_text"]

    # 6) /recall-hook provenance tags + B6 explicit char-count truncation marker
    long_recall_body = "关于去年冬天去北海道滑雪的详细记忆" + "，风景极美雪质松软" * 15
    svc.ink(
        "diary",
        [{"content": long_recall_body, "sensitivity": "light"}],
        author="assistant",
        occurred_start="2026-12-05T14:00:00+08:00",
        server_received_at="2026-12-05T14:00:00+08:00",
    )

    app = create_app(svc)
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer tok-a8-test"}
        # Truncated non-verbatim hit
        resp_long = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "北海道滑雪",
                "mode": "light",
                "max_chars_per_item": 40,
                "now": "2026-12-25T12:00:00+08:00",
            },
        )
        assert resp_long.status_code == 200
        body_long = resp_long.json()
        hit = body_long["results"][0]
        assert hit["author"] == "assistant"
        assert hit["is_verbatim"] is False
        assert hit["source"] == "raw_fallback"
        assert hit["truncated"] is True
        assert hit["original_chars"] == len(long_recall_body)
        assert hit["shown_chars"] == len(hit["content"])
        assert "[raw_fallback/assistant]" in body_long["context_text"]
        assert f"[节选 {hit['shown_chars']}/{hit['original_chars']}字]" in body_long["context_text"]

        # Verbatim short hit (not truncated -> no [节选 ...] marker, has [原话/user_quote])
        resp_verb = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "绝不改写这一句",
                "mode": "light",
                "max_chars_per_item": 120,
                "now": "2026-12-25T12:00:00+08:00",
            },
        )
        assert resp_verb.status_code == 200
        body_verb = resp_verb.json()
        vhit = body_verb["results"][0]
        assert vhit["is_verbatim"] is True
        assert vhit["author"] == "user_quote"
        assert vhit["truncated"] is False
        assert "[原话/user_quote]" in body_verb["context_text"]
        assert "[节选" not in body_verb["context_text"]

        # Regression: author="user_quote" + is_verbatim=False + source="llm_split" MUST NOT be tagged [原话/...]
        llm_split_entry = svc.ink(
            "diary",
            [{"content": "星云观测台夜游记录改写测试", "sensitivity": "light", "verbatim": False}],
            author="user_quote",
            occurred_start="2026-12-06T20:00:00+08:00",
            server_received_at="2026-12-06T20:00:00+08:00",
            enqueue_derive=False,
        )
        with svc.db.write_tx() as conn:
            conn.execute(
                "UPDATE parts SET source = 'llm_split', is_verbatim = 0 WHERE entry_id = ?",
                (llm_split_entry["entry_id"],),
            )
        resp_llm_split = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "星云观测台夜游",
                "mode": "light",
                "max_chars_per_item": 120,
                "now": "2026-12-25T12:00:00+08:00",
            },
        )
        assert resp_llm_split.status_code == 200
        body_llm_split = resp_llm_split.json()
        lhit = body_llm_split["results"][0]
        assert lhit["author"] == "user_quote"
        assert lhit["source"] == "llm_split"
        assert lhit["is_verbatim"] is False
        assert "[llm_split/user_quote]" in body_llm_split["context_text"]
        assert "[原话/user_quote]" not in body_llm_split["context_text"]


# ---------------------------------------------------------------------------
# A9. Short-window dedup (bookmark append_log / postcard write) & MCP stateless HTTP
# ---------------------------------------------------------------------------


def test_a9_aux_short_window_dedup_and_mcp_stateless_http(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    bm = svc.bookmark("upsert", title="开发追踪", kind="ongoing", now="2026-12-25T10:00:00+08:00")["bookmark"]

    # bookmark(append_log) short-window 600s dedup (including interleaved A -> B -> A)
    l1 = svc.bookmark("append_log", bookmark_id=bm["id"], content="完成单测", now="2026-12-25T10:00:00+08:00")
    assert l1["deduplicated"] is False
    l_inter = svc.bookmark("append_log", bookmark_id=bm["id"], content="另一窗口写入B", now="2026-12-25T10:01:00+08:00")
    assert l_inter["deduplicated"] is False
    assert l_inter["log_count"] == 2
    l2 = svc.bookmark("append_log", bookmark_id=bm["id"], content="完成单测", now="2026-12-25T10:09:59+08:00")
    assert l2["deduplicated"] is True
    assert l2["dedup_reason"] == "recent_window"
    assert l2["appended_log"]["id"] == l1["appended_log"]["id"]
    assert l2["log_count"] == 2
    l3 = svc.bookmark("append_log", bookmark_id=bm["id"], content="完成单测", now="2026-12-25T10:10:01+08:00")
    assert l3["deduplicated"] is False
    assert l3["log_count"] == 3

    # postcard(write) short-window 600s dedup (including interleaved A -> B -> A and dark interleaving)
    p1 = svc.postcard("write", channel="code", content="已推送修复分支", now="2026-12-25T10:00:00+08:00")
    assert p1["deduplicated"] is False
    p_inter = svc.postcard("write", channel="code", content="另一条交接B", now="2026-12-25T10:01:00+08:00")
    assert p_inter["deduplicated"] is False
    p_dark_inter = svc.postcard("write", channel="code", content="已推送修复分支", sensitivity="dark", now="2026-12-25T10:02:00+08:00")
    assert p_dark_inter["deduplicated"] is False
    p2 = svc.postcard("write", channel="code", content="已推送修复分支", now="2026-12-25T10:05:00+08:00")
    assert p2["deduplicated"] is True
    assert p2["dedup_reason"] == "recent_window"
    assert p2["postcard"]["id"] == p1["postcard"]["id"]
    p3 = svc.postcard("write", channel="code", content="已推送修复分支", now="2026-12-25T10:10:01+08:00")
    assert p3["deduplicated"] is False
    assert p3["postcard"]["id"] != p1["postcard"]["id"]

    # ROSEMARY_MCP_STATELESS_HTTP env parsing & create_app default
    cfg_stateless = RosemaryConfig.from_env(
        {
            "ROSEMARY_DB_PATH": str(tmp_path / "stateless.db"),
            "ROSEMARY_AUTH_TOKENS": "tok-stateless-test",
            "ROSEMARY_MCP_STATELESS_HTTP": "true",
        }
    )
    assert cfg_stateless.mcp_stateless_http is True
    svc_stateless = RosemaryService(cfg_stateless)
    app = create_app(svc_stateless)  # mcp_stateless_http=None -> reads config.mcp_stateless_http=True
    with TestClient(app) as client:
        # In stateless mode, tools/list works directly without needing a stateful session handshake
        resp = client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer tok-stateless-test",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert resp.status_code == 200
        tool_names = [t["name"] for t in resp.json()["result"]["tools"]]
        assert tuple(tool_names) == MCP_TOOL_NAMES
        assert len(tool_names) == 8


# ---------------------------------------------------------------------------
# B2. recall returns true total_matched & has_more across all branches
# ---------------------------------------------------------------------------


def test_b2_recall_total_matched_and_has_more(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, embed_provider=_ConstantEmbedder())
    # Create 36 matching entries (> default candidate_limit=32) to verify true count isn't capped
    for i in range(36):
        res = svc.ink(
            "diary",
            [{"content": f"蓝莓松饼食谱测试条目_{i:02d}", "sensitivity": "light", "keep_longer": (i < 6)}],
            occurred_start=f"2026-11-{(i % 25) + 1:02d}T10:{i:02d}:00+08:00",
            server_received_at=f"2026-11-{(i % 25) + 1:02d}T10:{i:02d}:00+08:00",
            enqueue_summary=False,
            enqueue_derive=False,
        )
        with svc.db.write_tx() as conn:
            conn.execute(
                "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, ?, 4, ?)",
                (res["part_ids"][0], "bge-m3", pack_vector([1.0, 0.0, 0.0, 0.0])),
            )

    # hybrid (with vectors)
    r_hyb = svc.recall("蓝莓松饼", mode="hybrid", limit=5)
    assert r_hyb["total"] == 5
    assert r_hyb["total_matched"] == 36
    assert r_hyb["has_more"] is True

    # exact
    r_exact = svc.recall("蓝莓松饼", mode="exact", limit=5)
    assert r_exact["total"] == 5
    assert r_exact["total_matched"] == 36
    assert r_exact["has_more"] is True

    # only_key
    r_key = svc.recall(None, only_key=True, limit=3)
    assert r_key["total"] == 3
    assert r_key["total_matched"] == 6
    assert r_key["has_more"] is True

    r_key_all = svc.recall(None, only_key=True, limit=10)
    assert r_key_all["total"] == 6
    assert r_key_all["total_matched"] == 6
    assert r_key_all["has_more"] is False

    # flashback
    r_fb = svc.recall(mode="flashback", limit=2, flashback_seed=7, now="2026-12-25T12:00:00+08:00")
    assert r_fb["total"] == 2
    assert r_fb["total_matched"] == 36
    assert r_fb["has_more"] is True

    # empty result
    r_empty = svc.recall("完全不存在的火星关键词", mode="exact", limit=5)
    assert r_empty["total"] == 0
    assert r_empty["total_matched"] == 0
    assert r_empty["has_more"] is False


# ---------------------------------------------------------------------------
# B3. Conflict detection dual-gate & leaf(action="list_conflicts")
# ---------------------------------------------------------------------------


def test_b3_conflict_dual_gate_and_leaf_list_conflicts(tmp_path: Path) -> None:
    # 1) OpenAICompatibleLLMProvider dual-gate parsing + legacy fallback
    responses = iter(
        [
            {"same_fact": True, "conflict": False, "evidence": "正常时间推进不算冲突"},
            {"same_fact": False, "conflict": True, "evidence": "只是共享年份不是同一事实"},
            {"same_fact": True, "conflict": True, "evidence": "居住地由杭州改为上海"},
            {"is_conflict": True, "evidence": "旧版模型只返回 is_conflict"},
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        assert "same_fact" in sys_prompt and "conflict" in sys_prompt
        payload = next(responses)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    llm = OpenAICompatibleLLMProvider(
        base_url="https://mock.local/v1",
        api_key="dummy-test-key",
        model_name="mock-model",
        client=client,
    )
    v1 = llm.detect_conflict("新文本", "旧文本")
    assert v1["same_fact"] is True and v1["conflict"] is False and v1["is_conflict"] is False

    v2 = llm.detect_conflict("新文本", "旧文本")
    assert v2["same_fact"] is False and v2["conflict"] is True and v2["is_conflict"] is False

    v3 = llm.detect_conflict("新文本", "旧文本")
    assert v3["same_fact"] is True and v3["conflict"] is True and v3["is_conflict"] is True

    v4 = llm.detect_conflict("新文本", "旧文本")
    assert v4["is_conflict"] is True and v4["same_fact"] is True and v4["conflict"] is True

    # RuleBasedLLMProvider also returns same_fact and conflict
    rule_llm = RuleBasedLLMProvider()
    r_yes = rule_llm.detect_conflict("我现在搬到上海住了", "我住在杭州")
    assert r_yes["same_fact"] is True and r_yes["conflict"] is True and r_yes["is_conflict"] is True
    r_no = rule_llm.detect_conflict("今天天气很好", "我住在杭州")
    assert r_no["same_fact"] is False and r_no["conflict"] is False and r_no["is_conflict"] is False

    # 2) leaf(action="list_conflicts") via service & REST
    svc = _make_service(tmp_path, auth_tokens=["tok-b3-test"])
    svc.ink("diary", [{"content": "我一直住在杭州", "sensitivity": "light"}], occurred_start="2026-12-01T10:00:00+08:00")
    svc.ink("diary", [{"content": "我搬到上海定居了", "sensitivity": "light"}], occurred_start="2026-12-02T10:00:00+08:00")
    DerivationWorker(svc).drain()

    pending = svc.leaf("list_conflicts")
    assert pending["total"] == 1
    cid = pending["conflicts"][0]["id"]
    svc.mend("dismiss_conflict", conflict_id=cid, reason="误报测试")

    assert svc.leaf("list_conflicts")["total"] == 0  # default status='pending'
    assert svc.leaf("list_conflicts", status="dismissed")["total"] == 1
    assert svc.leaf("list_conflicts", status="all")["total"] == 1

    app = create_app(svc)
    with TestClient(app) as tc:
        r_api = tc.post(
            "/api/v1/leaf",
            headers={"Authorization": "Bearer tok-b3-test"},
            json={"action": "list_conflicts", "status": "all"},
        )
        assert r_api.status_code == 200
        assert r_api.json()["total"] == 1


# ---------------------------------------------------------------------------
# B5. Optional ROSEMARY_RESPONSE_SEAL (disabled by default)
# ---------------------------------------------------------------------------


def test_b5_optional_response_seal(tmp_path: Path) -> None:
    # Default disabled
    svc_off = _make_service(tmp_path, db_name="off.db")
    svc_off.ink("diary", [{"content": "测试印章关闭状态", "sensitivity": "light"}])
    w_off = svc_off.wake(mode="day")
    assert "seal:" not in w_off["rendered_text"]
    r_off = svc_off.recall("测试印章关闭状态")
    assert "response_seal" not in r_off

    # Enabled via config / env
    cfg_on = RosemaryConfig.from_env(
        {
            "ROSEMARY_DB_PATH": str(tmp_path / "on.db"),
            "ROSEMARY_RESPONSE_SEAL": "rosemary-verified-seal",
        }
    )
    assert cfg_on.response_seal == "rosemary-verified-seal"
    svc_on = RosemaryService(cfg_on)
    svc_on.ink("diary", [{"content": "测试印章开启状态", "sensitivity": "light"}])

    w_on = svc_on.wake(mode="day")
    assert "seal:" not in w_on["static_text"]
    assert w_on["dynamic_text"].endswith("\nseal: rosemary-verified-seal")
    assert w_on["rendered_text"].endswith("\nseal: rosemary-verified-seal")

    r_on = svc_on.recall("测试印章开启状态")
    assert r_on["response_seal"] == "rosemary-verified-seal"
