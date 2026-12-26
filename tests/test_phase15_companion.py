"""Phase 1.5 unit & E2E red-line tests: bookmark, remind, postcard, wake, MCP 8 tools, REST API."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

import rosemary
from rosemary.config import RosemaryConfig
from rosemary.db import CURRENT_SCHEMA_VERSION, Database
from rosemary.errors import (
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    ValidationError,
)
from rosemary.http_app import create_app
from rosemary.mcp_server import (
    MCP_TOOL_NAMES,
    PHASE1_MCP_TOOL_NAMES,
    PHASE15_MCP_TOOL_NAMES,
    create_mcp_server,
)
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "phase15.db",
    user_tz: str = "Asia/Shanghai",
    day_cutoff: str = "00:00",
    auth_tokens: list[str] | None = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz=user_tz,
        day_cutoff=day_cutoff,
        auth_tokens=auth_tokens if auth_tokens is not None else ["phase15-secret-token-abc"],
        backup_monitor_enabled=False,
    )
    return RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))


# ---------------------------------------------------------------------------
# 1. Bookmark core, DAY_CUTOFF +1, stale >30d, concurrency & wake scopes
# ---------------------------------------------------------------------------


def test_bookmark_since_day_cutoff_and_stale_reminder(tmp_path: Path) -> None:
    # A. Default 00:00 cutoff
    svc_midnight = _make_service(tmp_path, db_name="bm_midnight.db", day_cutoff="00:00")
    bm = svc_midnight.bookmark(
        "upsert",
        title="感冒恢复中",
        kind="since",
        scope="global",
        now="2026-12-01T23:50:00+08:00",
    )
    assert bm["created"] is True
    assert bm["bookmark"]["anchor_date"] == "2026-12-01"
    assert bm["bookmark"]["elapsed_days"] == 1
    assert bm["bookmark"]["display"] == "感冒恢复中（第 1 天）"

    # Cross midnight -> Day 2
    list_day2 = svc_midnight.bookmark("list", now="2026-12-02T00:05:00+08:00")
    assert list_day2["bookmarks"][0]["elapsed_days"] == 2
    assert list_day2["bookmarks"][0]["display"] == "感冒恢复中（第 2 天）"

    # B. Custom 03:00 cutoff
    svc_cutoff = _make_service(tmp_path, db_name="bm_cutoff.db", day_cutoff="03:00")
    bm_c = svc_cutoff.bookmark(
        "upsert",
        title="熬夜赶稿",
        kind="since",
        scope="talk",
        now="2026-12-02T02:30:00+08:00",
    )
    bm_id = bm_c["bookmark"]["id"]
    # 02:30 with 03:00 cutoff still belongs to business day 2026-12-01
    assert bm_c["bookmark"]["anchor_date"] == "2026-12-01"
    assert bm_c["bookmark"]["elapsed_days"] == 1

    # At 02:59 still Day 1; at 03:00 jumps to Day 2
    before_cut = svc_cutoff.bookmark("list", now="2026-12-02T02:59:00+08:00")
    assert before_cut["bookmarks"][0]["elapsed_days"] == 1
    after_cut = svc_cutoff.bookmark("list", now="2026-12-02T03:00:00+08:00")
    assert after_cut["bookmarks"][0]["elapsed_days"] == 2

    # C. Stale >30 days triggers gentle reminder in both list and wake
    stale_now = "2027-01-02T10:00:00+08:00"
    stale_list = svc_cutoff.bookmark("list", now=stale_now)
    stale_bm = stale_list["bookmarks"][0]
    assert stale_bm["is_stale"] is True
    assert stale_bm["days_since_update"] >= 31
    assert stale_bm["stale_reminder"] is not None
    assert "未更新" in stale_bm["stale_reminder"]
    assert stale_bm["stale_reminder"] in stale_bm["display"]

    wake_stale = svc_cutoff.wake(mode="day", now=stale_now, lazy_seal=False)
    assert wake_stale["bookmarks"][0]["is_stale"] is True
    assert stale_bm["stale_reminder"] in wake_stale["dynamic_text"]

    # Appending a log refreshes updated_at and clears is_stale immediately
    appended = svc_cutoff.bookmark(
        "append_log",
        bookmark_id=bm_id,
        log_text="还在收尾阶段，继续保留",
        window_id="win-talk-1",
        now=stale_now,
    )
    assert appended["bookmark"]["is_stale"] is False
    assert appended["bookmark"]["stale_reminder"] is None
    assert "未更新" not in appended["bookmark"]["display"]


def test_bookmark_countdown_ongoing_close_and_validation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Countdown without anchor_date -> ValidationError
    with pytest.raises(ValidationError) as exc_missing:
        svc.bookmark("upsert", title="缺少目标日", kind="countdown", now="2026-12-10T10:00:00+08:00")
    assert exc_missing.value.code == "missing_anchor_date"

    # Invalid anchor_date formats -> ValidationError
    for bad_date in ("2026-02-30", "2026-12-10T00:00:00", "not-a-date"):
        with pytest.raises(ValidationError):
            svc.bookmark(
                "upsert",
                title="坏日期",
                kind="countdown",
                anchor_date=bad_date,
                now="2026-12-10T10:00:00+08:00",
            )

    # Valid countdown: days_remaining > 0, == 0, < 0
    cd = svc.bookmark(
        "upsert",
        title="纪念日准备",
        kind="countdown",
        scope="talk",
        anchor_date="2026-12-12",
        now="2026-12-10T10:00:00+08:00",
    )
    cd_id = cd["bookmark"]["id"]
    assert cd["bookmark"]["days_remaining"] == 2
    assert cd["bookmark"]["is_expired"] is False
    assert "目标 2026-12-12，余 2 天" in cd["bookmark"]["display"]

    # On target date (days_remaining == 0): still visible in wake and default list
    on_day_list = svc.bookmark("list", now="2026-12-12T20:00:00+08:00")
    assert len(on_day_list["bookmarks"]) == 1
    assert on_day_list["bookmarks"][0]["days_remaining"] == 0
    assert on_day_list["bookmarks"][0]["is_expired"] is False
    on_day_wake = svc.wake(mode="day", now="2026-12-12T20:00:00+08:00", lazy_seal=False)
    assert any(b["id"] == cd_id for b in on_day_wake["bookmarks"])

    # Past target date (days_remaining < 0): auto-collapsed from wake & default list, visible with include_closed
    past_list = svc.bookmark("list", now="2026-12-13T09:00:00+08:00")
    assert past_list["total"] == 0
    past_wake = svc.wake(mode="day", now="2026-12-13T09:00:00+08:00", lazy_seal=False)
    assert all(b["id"] != cd_id for b in past_wake["bookmarks"])
    past_all = svc.bookmark("list", include_closed=True, now="2026-12-13T09:00:00+08:00")
    assert len(past_all["bookmarks"]) == 1
    assert past_all["bookmarks"][0]["is_expired"] is True
    assert past_all["bookmarks"][0]["days_remaining"] == -1

    # Explicit date-only expires_at normalizes to 23:59:59 user_tz and auto-collapses after
    og = svc.bookmark(
        "upsert",
        bookmark_id="bm_ongoing_exp",
        title="临时出差状态",
        kind="ongoing",
        scope="global",
        expires_at="2026-12-15",
        now="2026-12-10T10:00:00+08:00",
    )
    assert og["created"] is True
    assert og["bookmark"]["expires_at"] == "2026-12-15T23:59:59+08:00"
    assert len(svc.bookmark("list", kind="ongoing", now="2026-12-15T23:59:00+08:00")["bookmarks"]) == 1
    assert len(svc.bookmark("list", kind="ongoing", now="2026-12-16T00:00:01+08:00")["bookmarks"]) == 0

    # Append log then upsert update preserves existing bookmark_logs and omitted optional fields
    svc.bookmark(
        "append_log",
        bookmark_id="bm_ongoing_exp",
        content="已订好高铁票",
        now="2026-12-10T11:00:00+08:00",
    )
    updated = svc.bookmark(
        "upsert",
        bookmark_id="bm_ongoing_exp",
        title="上海出差状态",
        now="2026-12-10T12:00:00+08:00",
    )
    assert updated["created"] is False
    assert updated["bookmark"]["title"] == "上海出差状态"
    assert updated["bookmark"]["scope"] == "global"
    assert updated["bookmark"]["expires_at"] == "2026-12-15T23:59:59+08:00"
    assert updated["bookmark"]["log_count"] == 1
    assert updated["bookmark"]["recent_logs"][0]["content"] == "已订好高铁票"

    # Close is idempotent and blocks subsequent append_log
    c1 = svc.bookmark("close", bookmark_id="bm_ongoing_exp", now="2026-12-10T13:00:00+08:00")
    assert c1["already_closed"] is False
    assert c1["bookmark"]["closed_at"] == "2026-12-10T13:00:00+08:00"
    c2 = svc.bookmark("close", bookmark_id="bm_ongoing_exp", now="2026-12-10T13:05:00+08:00")
    assert c2["already_closed"] is True

    with pytest.raises(ConflictError) as exc_closed:
        svc.bookmark(
            "append_log",
            bookmark_id="bm_ongoing_exp",
            log_text="关了之后不能再追加",
            now="2026-12-10T13:10:00+08:00",
        )
    assert exc_closed.value.code == "bookmark_closed"


def test_bookmark_multi_window_concurrent_append_log(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="concurrent_bm.db")
    created = svc.bookmark(
        "upsert",
        title="多窗接力筹备",
        kind="countdown",
        scope="talk",
        anchor_date="2026-12-20",
        now="2026-12-10T09:00:00+08:00",
    )
    bm_id = created["bookmark"]["id"]

    def _worker(worker_idx: int) -> None:
        for step in range(5):
            # Exercise both `content` and backward-compatible `log_text` alias
            kwargs: dict[str, Any] = (
                {"content": f"progress-w{worker_idx}-s{step}"}
                if step % 2 == 0
                else {"log_text": f"progress-w{worker_idx}-s{step}"}
            )
            svc.bookmark(
                "append_log",
                bookmark_id=bm_id,
                window_id=f"win-{worker_idx}",
                now=f"2026-12-10T10:{worker_idx:02d}:{step:02d}+08:00",
                **kwargs,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_worker, i) for i in range(4)]
        for fut in futures:
            fut.result()

    # Verify all 20 rows persisted in independent bookmark_logs table with zero lost writes
    with svc.db.read_conn() as conn:
        log_rows = conn.execute(
            """
            SELECT id, bookmark_id, content, sensitivity, source_entry_id, window_id, created_at
            FROM bookmark_logs
            WHERE bookmark_id = ?
            ORDER BY created_at ASC, id ASC
            """,
            (bm_id,),
        ).fetchall()
    assert len(log_rows) == 20
    expected_texts = {f"progress-w{w}-s{s}" for w in range(4) for s in range(5)}
    assert {r["content"] for r in log_rows} == expected_texts

    # Wake shows strictly the latest 5 logs cleanly formatted
    wake_res = svc.wake(mode="day", now="2026-12-10T12:00:00+08:00", lazy_seal=False)
    assert len(wake_res["bookmarks"]) == 1
    bm_view = wake_res["bookmarks"][0]
    assert bm_view["log_count"] == 20
    assert len(bm_view["recent_logs"]) == 5
    assert [item["id"] for item in bm_view["recent_logs"]] == [r["id"] for r in log_rows[-5:]]
    for recent in bm_view["recent_logs"]:
        assert f"[2026-12-10] {recent['content']} ({recent['window_id']})" in wake_res["dynamic_text"]


def test_bookmark_scope_and_wake_mode_isolation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    now_str = "2026-12-10T10:00:00+08:00"

    bm_g = svc.bookmark("upsert", title="全局近况", kind="since", scope="global", now=now_str)["bookmark"]["id"]
    svc.bookmark("append_log", bookmark_id=bm_g, log_text="全局详细日志不应该塞满code模式", now=now_str)

    bm_t = svc.bookmark("upsert", title="聊天专属书签", kind="ongoing", scope="talk", now=now_str)["bookmark"]["id"]
    svc.bookmark("append_log", bookmark_id=bm_t, log_text="聊天进度1", now=now_str)

    bm_c = svc.bookmark("upsert", title="代码发版倒计时", kind="countdown", scope="code", anchor_date="2026-12-15", now=now_str)["bookmark"]["id"]
    svc.bookmark("append_log", bookmark_id=bm_c, log_text="已完成单测回归", window_id="cc-1", now=now_str)

    bm_d_global = svc.bookmark("upsert", title="暗区全局书签", kind="since", scope="global", sensitivity="dark", now=now_str)["bookmark"]["id"]
    bm_d_talk = svc.bookmark("upsert", title="暗区聊天书签", kind="ongoing", scope="talk", sensitivity="dark", now=now_str)["bookmark"]["id"]
    bm_d_code = svc.bookmark("upsert", title="暗区代码书签", kind="ongoing", scope="code", sensitivity="dark", now=now_str)["bookmark"]["id"]

    # day: light global + light talk only
    w_day = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert {b["id"] for b in w_day["bookmarks"]} == {bm_g, bm_t}
    assert "代码发版倒计时" not in w_day["rendered_text"]
    assert "暗区全局书签" not in w_day["rendered_text"]
    assert "暗区聊天书签" not in w_day["rendered_text"]
    assert "暗区代码书签" not in w_day["rendered_text"]

    # night: light+dark global + light+dark talk; zero code
    w_night = svc.wake(mode="night", now=now_str, lazy_seal=False)
    assert {b["id"] for b in w_night["bookmarks"]} == {bm_g, bm_t, bm_d_global, bm_d_talk}
    assert "代码发版倒计时" not in w_night["rendered_text"]
    assert "暗区代码书签" not in w_night["rendered_text"]

    # code: light global (concise 1-liner without verbose logs) + light code (with recent logs); zero talk, zero dark
    w_code = svc.wake(mode="code", now=now_str, lazy_seal=False)
    assert {b["id"] for b in w_code["bookmarks"]} == {bm_g, bm_c}
    global_line = f"- [global] 全局近况（第 1 天） (id: {bm_g})"
    assert f"{global_line}\n" in w_code["dynamic_text"] or w_code["dynamic_text"].endswith(global_line)
    assert "全局详细日志不应该塞满code模式" not in w_code["dynamic_text"]
    assert f"- [code] 代码发版倒计时（目标 2026-12-15，余 5 天） (id: {bm_c}) | 近期记录: [2026-12-10] 已完成单测回归 (cc-1)" in w_code["dynamic_text"]
    assert "聊天专属书签" not in w_code["rendered_text"]
    assert "暗区全局书签" not in w_code["rendered_text"]
    assert "暗区代码书签" not in w_code["rendered_text"]


# ---------------------------------------------------------------------------
# 2. Remind core, recurrence clamping, snooze, delete & wake integration
# ---------------------------------------------------------------------------


def test_remind_todos_due_at_cutoff_and_wake_ordering(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, day_cutoff="03:00")

    # Undated todo + date-only future reminder + ISO future reminder
    todo = svc.remind("upsert", title="顺手买滤芯", notes="净水器", now="2026-12-10T10:00:00+08:00")
    date_rem = svc.remind("upsert", title="交物业费", due_at="2026-12-12", now="2026-12-10T10:00:00+08:00")
    iso_rem = svc.remind("upsert", title="下午开会", due_at="2026-12-11T15:00:00+09:00", now="2026-12-10T10:00:00+08:00")

    assert date_rem["reminder"]["due_at"] == "2026-12-12T03:00:00+08:00"
    assert iso_rem["reminder"]["due_at"] == "2026-12-11T15:00:00+09:00"

    # At 2026-12-10 10:00: only undated todo is due; hidden in wake(code)
    w_day_1 = svc.wake(mode="day", now="2026-12-10T10:00:00+08:00", lazy_seal=False)
    assert [r["id"] for r in w_day_1["reminders"]] == [todo["reminder"]["id"]]
    w_code = svc.wake(mode="code", now="2026-12-10T10:00:00+08:00", lazy_seal=False)
    assert w_code["reminders"] == []

    # At 2026-12-12 02:59+08:00: iso_rem (12-11 14:00+08) is due, date_rem (12-12 03:00+08) NOT due yet!
    w_before_cutoff = svc.wake(mode="day", now="2026-12-12T02:59:00+08:00", lazy_seal=False)
    assert [r["id"] for r in w_before_cutoff["reminders"]] == [
        iso_rem["reminder"]["id"],
        todo["reminder"]["id"],
    ]

    # At 2026-12-12 03:00+08:00: both dated reminders sort ahead of undated todo in both wake and remind(list)
    w_after_cutoff = svc.wake(mode="day", now="2026-12-12T03:00:00+08:00", lazy_seal=False)
    expected_order = [
        iso_rem["reminder"]["id"],
        date_rem["reminder"]["id"],
        todo["reminder"]["id"],
    ]
    assert [r["id"] for r in w_after_cutoff["reminders"]] == expected_order

    list_due = svc.remind("list", only_due=True, now="2026-12-12T03:00:00+08:00")
    assert [r["id"] for r in list_due["reminders"]] == expected_order


def test_remind_recurrence_complete_snooze_and_delete(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Validation checks on recurrence_interval
    with pytest.raises(ValidationError):
        svc.remind("upsert", title="缺间隔", recurrence="every_n_days")
    with pytest.raises(ValidationError):
        svc.remind("upsert", title="零间隔", recurrence="every_n_days", recurrence_interval=0)
    with pytest.raises(ValidationError):
        svc.remind("upsert", title="布尔间隔", recurrence="every_n_days", recurrence_interval=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        svc.remind("upsert", title="无周期带间隔", recurrence_interval=2)

    # 1. daily
    r_daily = svc.remind(
        "upsert",
        title="每日维生素",
        due_at="2026-12-10T09:00:00+08:00",
        recurrence="daily",
        now="2026-12-10T08:00:00+08:00",
    )["reminder"]["id"]
    c_daily = svc.remind("complete", reminder_id=r_daily, now="2026-12-10T09:30:00+08:00")
    assert c_daily["recurred"] is True
    assert c_daily["next_due_at"] == "2026-12-11T09:00:00+08:00"

    # 2. weekly
    r_weekly = svc.remind(
        "upsert",
        title="每周大扫除",
        due_at="2026-12-10T10:00:00+08:00",
        recurrence="weekly",
        now="2026-12-10T08:00:00+08:00",
    )["reminder"]["id"]
    c_weekly = svc.remind("complete", reminder_id=r_weekly, now="2026-12-10T11:00:00+08:00")
    assert c_weekly["next_due_at"] == "2026-12-17T10:00:00+08:00"

    # 3. monthly: Jan 31 -> Feb 28 clamping
    r_monthly_1 = svc.remind(
        "upsert",
        title="月底结算A",
        due_at="2026-01-31T09:00:00+08:00",
        recurrence="monthly",
        now="2026-01-15T09:00:00+08:00",
    )["reminder"]["id"]
    c_m1 = svc.remind("complete", reminder_id=r_monthly_1, now="2026-01-31T10:00:00+08:00")
    assert c_m1["next_due_at"] == "2026-02-28T09:00:00+08:00"

    # monthly overdue from Jan 31 completed on Mar 5 -> preserves 31st anchor (Mar 31, not Mar 28!)
    r_monthly_2 = svc.remind(
        "upsert",
        title="月底结算B",
        due_at="2026-01-31T09:00:00+08:00",
        recurrence="monthly",
        now="2026-01-15T09:00:00+08:00",
    )["reminder"]["id"]
    c_m2 = svc.remind("complete", reminder_id=r_monthly_2, now="2026-03-05T10:00:00+08:00")
    assert c_m2["next_due_at"] == "2026-03-31T09:00:00+08:00"

    # 4. yearly: leap day 2024-02-29 -> 2025-02-28 clamping, and overdue to 2028-02-29 anchor preservation
    r_yearly_1 = svc.remind(
        "upsert",
        title="闰年纪念A",
        due_at="2024-02-29T09:00:00+08:00",
        recurrence="yearly",
        now="2024-02-01T09:00:00+08:00",
    )["reminder"]["id"]
    c_y1 = svc.remind("complete", reminder_id=r_yearly_1, now="2024-02-29T10:00:00+08:00")
    assert c_y1["next_due_at"] == "2025-02-28T09:00:00+08:00"

    r_yearly_2 = svc.remind(
        "upsert",
        title="闰年纪念B",
        due_at="2024-02-29T09:00:00+08:00",
        recurrence="yearly",
        now="2024-02-01T09:00:00+08:00",
    )["reminder"]["id"]
    c_y2 = svc.remind("complete", reminder_id=r_yearly_2, now="2027-03-01T10:00:00+08:00")
    assert c_y2["next_due_at"] == "2028-02-29T09:00:00+08:00"

    # 5. every_n_days (overdue advances strictly > now_dt)
    r_ndays = svc.remind(
        "upsert",
        title="换猫砂",
        due_at="2026-12-01T09:00:00+08:00",
        recurrence="every_n_days",
        recurrence_interval=3,
        now="2026-12-01T08:00:00+08:00",
    )["reminder"]["id"]
    c_ndays = svc.remind("complete", reminder_id=r_ndays, now="2026-12-08T10:00:00+08:00")
    # Anchor Dec 1 + 3d = Dec 4, +6d = Dec 7 (<= Dec 8), +9d = Dec 10 (> Dec 8)
    assert c_ndays["next_due_at"] == "2026-12-10T09:00:00+08:00"

    # One-shot reminder: complete, double-complete conflict, snooze & delete
    r_once = svc.remind(
        "upsert",
        title="寄快递",
        due_at="2026-12-10T08:00:00+08:00",
        now="2026-12-10T08:00:00+08:00",
    )["reminder"]["id"]

    # Snooze via relative hours hides from wake, reappears when snoozed_until <= now
    sn = svc.remind("snooze", reminder_id=r_once, snooze_hours=2, now="2026-12-10T09:00:00+08:00")
    assert sn["snoozed_until"] == "2026-12-10T11:00:00+08:00"
    assert all(r["id"] != r_once for r in svc.wake(mode="day", now="2026-12-10T10:59:00+08:00", lazy_seal=False)["reminders"])
    assert any(r["id"] == r_once for r in svc.wake(mode="day", now="2026-12-10T11:00:00+08:00", lazy_seal=False)["reminders"])

    # Snooze via explicit date-only snoozed_until
    sn2 = svc.remind("snooze", reminder_id=r_once, snoozed_until="2026-12-11", now="2026-12-10T11:05:00+08:00")
    assert sn2["snoozed_until"] == "2026-12-11T00:00:00+08:00"

    # Ambiguous snooze (both explicit and relative) -> ValidationError
    with pytest.raises(ValidationError):
        svc.remind(
            "snooze",
            reminder_id=r_once,
            snoozed_until="2026-12-12",
            snooze_minutes=30,
            now="2026-12-10T11:05:00+08:00",
        )

    # Complete one-shot -> hides from wake & default list; second complete & snooze -> ConflictError
    comp = svc.remind("complete", reminder_id=r_once, now="2026-12-11T09:00:00+08:00")
    assert comp["recurred"] is False
    assert comp["completed_at"] == "2026-12-11T09:00:00+08:00"
    assert all(r["id"] != r_once for r in svc.wake(mode="day", now="2026-12-11T09:05:00+08:00", lazy_seal=False)["reminders"])
    assert all(r["id"] != r_once for r in svc.remind("list", now="2026-12-11T09:05:00+08:00")["reminders"])
    assert any(r["id"] == r_once for r in svc.remind("list", include_completed=True, now="2026-12-11T09:05:00+08:00")["reminders"])

    comp_again = svc.remind("complete", reminder_id=r_once, now="2026-12-11T09:10:00+08:00")
    assert comp_again["recurred"] is False
    assert comp_again["already_completed"] is True
    assert comp_again["deduplicated"] is True
    assert comp_again["dedup_reason"] == "already_completed"

    with pytest.raises(ConflictError):
        svc.remind("snooze", reminder_id=r_once, snooze_minutes=15, now="2026-12-11T09:10:00+08:00")

    # Delete soft-deletes, hides from wake/default list, visible with include_deleted, blocks upsert/snooze/delete
    r_del = svc.remind("upsert", title="临时待办", now="2026-12-10T09:00:00+08:00")["reminder"]["id"]
    del_res = svc.remind("delete", reminder_id=r_del, now="2026-12-10T09:30:00+08:00")
    assert del_res["deleted_at"] == "2026-12-10T09:30:00+08:00"
    assert all(r["id"] != r_del for r in svc.wake(mode="day", now="2026-12-10T09:35:00+08:00", lazy_seal=False)["reminders"])
    assert all(r["id"] != r_del for r in svc.remind("list", now="2026-12-10T09:35:00+08:00")["reminders"])
    assert any(r["id"] == r_del for r in svc.remind("list", include_deleted=True, now="2026-12-10T09:35:00+08:00")["reminders"])

    with pytest.raises(ConflictError):
        svc.remind("delete", reminder_id=r_del, now="2026-12-10T09:40:00+08:00")
    with pytest.raises(NotFoundError) as exc_upd_del:
        svc.remind("upsert", reminder_id=r_del, title="复活尝试", now="2026-12-10T09:40:00+08:00")
    assert exc_upd_del.value.code == "reminder_deleted"
    with pytest.raises(NotFoundError):
        svc.remind("snooze", reminder_id=r_del, snooze_days=1, now="2026-12-10T09:40:00+08:00")


# ---------------------------------------------------------------------------
# 3. Postcard core, channel isolation, history preservation & wake budget
# ---------------------------------------------------------------------------


def test_postcard_channels_history_archive_and_wake_budget(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Multiple writes append independently (never clobber), normalizing channel case
    p_talk_1 = svc.postcard("write", content="明信片一：今晚记得早点睡" + "细节" * 20, now="2026-12-10T08:00:00+08:00")["postcard"]
    p_talk_2 = svc.postcard("write", channel="TALK", content="明信片二：买到了好吃的草莓", now="2026-12-10T09:00:00+08:00")["postcard"]
    p_code_1 = svc.postcard("write", channel="CODE", content="代码交接：阶段1已落盘", now="2026-12-10T08:30:00+08:00")["postcard"]
    p_ops_1 = svc.postcard("write", channel="Ops", content="运维交接：检查备份定时任务", now="2026-12-10T08:45:00+08:00")["postcard"]
    p_dark = svc.postcard("write", channel="talk", content="暗区明信片绝不可泄露裁剪ID", sensitivity="dark", now="2026-12-10T08:15:00+08:00")["postcard"]

    assert p_talk_1["id"] != p_talk_2["id"]
    assert p_talk_1["channel"] == "talk"
    assert p_talk_2["channel"] == "talk"
    assert p_code_1["channel"] == "code"
    assert p_ops_1["channel"] == "ops"

    # Repeated list & wake calls NEVER burn/archive postcards
    for _ in range(3):
        listed = svc.postcard("list", channel="Talk")
        assert [p["id"] for p in listed["postcards"]] == [p_talk_1["id"], p_talk_2["id"]]
        assert all(p["archived_at"] is None for p in listed["postcards"])
        w_day = svc.wake(mode="day", now="2026-12-10T10:00:00+08:00", lazy_seal=False)
        assert [p["id"] for p in w_day["postcards"]] == [p_talk_1["id"], p_talk_2["id"]]

    # wake(code, channel="CODE") matches lowercase 'code' channel cleanly; custom channel matches 'ops'
    w_code = svc.wake(mode="code", channel="CODE", now="2026-12-10T10:00:00+08:00", lazy_seal=False)
    assert [p["id"] for p in w_code["postcards"]] == [p_code_1["id"]]
    w_ops = svc.wake(mode="day", channel="OPS", now="2026-12-10T10:00:00+08:00", lazy_seal=False)
    assert [p["id"] for p in w_ops["postcards"]] == [p_ops_1["id"]]

    # Tight token_budget trims older light postcards deterministically & NEVER leaks dark postcard ID
    w_tight = svc.wake(mode="day", now="2026-12-10T10:00:00+08:00", lazy_seal=False, token_budget=5)
    assert f"postcard:{p_talk_1['id']}" in w_tight["truncated"]
    assert p_dark["id"] not in w_tight["rendered_text"]
    assert all(p_dark["id"] not in tid for tid in w_tight["truncated"])

    # Archive hides from active list & wake, preserves history in include_archived=True, idempotent
    a1 = svc.postcard("archive", postcard_id=p_talk_1["id"], now="2026-12-10T11:00:00+08:00")
    assert a1["already_archived"] is False
    assert a1["postcard"]["archived_at"] == "2026-12-10T11:00:00+08:00"
    a2 = svc.postcard("archive", postcard_id=p_talk_1["id"], now="2026-12-10T11:05:00+08:00")
    assert a2["already_archived"] is True

    active_talk = svc.postcard("list", channel="talk")
    assert [p["id"] for p in active_talk["postcards"]] == [p_talk_2["id"]]
    all_talk = svc.postcard("list", channel="talk", include_archived=True)
    assert [p["id"] for p in all_talk["postcards"]] == [p_talk_1["id"], p_talk_2["id"]]


# ---------------------------------------------------------------------------
# 4. Dark-attribute inheritance, hard floor & one-way ratchet red-lines
# ---------------------------------------------------------------------------


def test_phase15_dark_inheritance_hard_floor_and_one_way_ratchet(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    now_str = "2026-12-10T10:00:00+08:00"

    # A. Inheritance from dark diary entry + sensitivity_links lineage
    dark_diary = svc.ink(
        "diary",
        [{"content": "暗区私密日记原文", "sensitivity": "dark"}],
        occurred_start="2026-12-10T08:00:00+08:00",
    )
    dark_eid = dark_diary["entry_id"]

    bm_from_dark = svc.bookmark("upsert", title="跟随暗日记书签", kind="since", source_entry_id=dark_eid, now=now_str)
    rem_from_dark = svc.remind("upsert", title="跟随暗日记提醒", source_entry_id=dark_eid, now=now_str)
    pc_from_dark = svc.postcard("write", content="跟随暗日记明信片", source_entry_id=dark_eid, now=now_str)

    for res, key, t_type in (
        (bm_from_dark, "bookmark", "bookmark"),
        (rem_from_dark, "reminder", "reminder"),
        (pc_from_dark, "postcard", "postcard"),
    ):
        assert res["inherited_dark"] is True
        assert res[key]["sensitivity"] == "dark"
        with svc.db.read_conn() as conn:
            link = conn.execute(
                "SELECT 1 FROM sensitivity_links WHERE source_type='entry' AND source_id=? AND target_type=? AND target_id=?",
                (dark_eid, t_type, res[key]["id"]),
            ).fetchone()
            assert link is not None

    # B. Inheritance from a light-segment entry inside a DARK topic
    dark_topic = svc.ink(
        "topic",
        [{"content": "暗区主题内的纯构思段", "sensitivity": "light"}],
        target_id="secret-topic",
        title="暗区草稿本",
        fixed_sensitivity="dark",
        occurred_start="2026-12-10T08:10:00+08:00",
    )
    bm_from_dtopic = svc.bookmark(
        "upsert",
        title="来自暗区主题本",
        kind="ongoing",
        source_entry_id=dark_topic["entry_id"],
        now=now_str,
    )
    assert bm_from_dtopic["inherited_dark"] is True
    assert bm_from_dtopic["bookmark"]["sensitivity"] == "dark"

    # C. Hard explicit-wordlist floor across all 4 write/update surfaces
    wl_bm = svc.bookmark("upsert", title="昨晚做爱记录", kind="ongoing", now=now_str)
    assert wl_bm["auto_upgraded"] is True
    assert wl_bm["matched_terms"]
    assert wl_bm["bookmark"]["sensitivity"] == "dark"

    light_bm_id = svc.bookmark("upsert", title="普通计划", kind="ongoing", now=now_str)["bookmark"]["id"]
    wl_log = svc.bookmark("append_log", bookmark_id=light_bm_id, log_text="补充BDSM安全词约定", now=now_str)
    assert wl_log["auto_upgraded"] is True
    assert wl_log["matched_terms"]
    assert wl_log["bookmark"]["sensitivity"] == "dark"

    wl_rem_title = svc.remind("upsert", title="整理BDSM清单", now=now_str)
    assert wl_rem_title["auto_upgraded"] is True
    assert wl_rem_title["matched_terms"]
    assert wl_rem_title["reminder"]["sensitivity"] == "dark"

    wl_rem_notes = svc.remind("upsert", title="普通标题", notes="备注里写到做爱偏好", now=now_str)
    assert wl_rem_notes["auto_upgraded"] is True
    assert wl_rem_notes["matched_terms"]
    assert wl_rem_notes["reminder"]["sensitivity"] == "dark"

    wl_pc = svc.postcard("write", content="明信片里出现口交词汇", now=now_str)
    assert wl_pc["auto_upgraded"] is True
    assert wl_pc["matched_terms"]
    assert wl_pc["postcard"]["sensitivity"] == "dark"

    # D. Direct declassification guard on dark bookmark / reminder update (requires include_dark=True to even see dark item)
    with pytest.raises(PermissionDeniedError) as exc_bm_dec:
        svc.bookmark("upsert", bookmark_id=wl_bm["bookmark"]["id"], sensitivity="light", include_dark=True, now=now_str)
    assert exc_bm_dec.value.code == "declassify_not_allowed"

    with pytest.raises(PermissionDeniedError) as exc_rem_dec:
        svc.remind("upsert", reminder_id=wl_rem_title["reminder"]["id"], sensitivity="light", include_dark=True, now=now_str)
    assert exc_rem_dec.value.code == "declassify_not_allowed"

    # E. Retroactive ratchet via mend(set_sensitivity light->dark) + zero leakage + one-way non-declassification
    # Use a fresh isolated DB so total==0 zero-existence leakage is verified strictly!
    svc_r = _make_service(tmp_path, db_name="ratchet_iso.db")
    light_diary = svc_r.ink(
        "diary",
        [{"content": "最初标为明区的日记条目", "sensitivity": "light"}],
        occurred_start="2026-12-10T08:00:00+08:00",
    )
    e_light = light_diary["entry_id"]

    r_bm = svc_r.bookmark("upsert", title="明区关联书签", kind="since", scope="global", source_entry_id=e_light, now=now_str)["bookmark"]["id"]
    r_rem = svc_r.remind("upsert", title="明区关联提醒", due_at="2026-12-10T09:00:00+08:00", source_entry_id=e_light, now=now_str)["reminder"]["id"]
    r_pc = svc_r.postcard("write", channel="talk", content="明区关联明信片", source_entry_id=e_light, now=now_str)["postcard"]["id"]

    # Confirm all 3 start light & visible in day mode
    assert svc_r.bookmark("list", now=now_str)["total"] == 1
    assert svc_r.remind("list", now=now_str)["total"] == 1
    assert svc_r.postcard("list", now=now_str)["total"] == 1

    # Ratchet via set_sensitivity(dark)
    mend_dark = svc_r.mend("set_sensitivity", entry_id=e_light, sensitivity="dark", now=now_str)
    assert r_bm in mend_dark["ratcheted"]["bookmarks"]
    assert r_rem in mend_dark["ratcheted"]["reminders"]
    assert r_pc in mend_dark["ratcheted"]["postcards"]

    # Immediately invisible in wake(day), wake(code), and all default light lists (total == 0!)
    assert svc_r.bookmark("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.remind("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.postcard("list", include_dark=False, now=now_str)["total"] == 0

    w_day = svc_r.wake(mode="day", now=now_str, lazy_seal=False)
    w_code = svc_r.wake(mode="code", now=now_str, lazy_seal=False)
    assert w_day["bookmarks"] == [] and w_day["reminders"] == [] and w_day["postcards"] == []
    assert w_code["bookmarks"] == [] and w_code["reminders"] == [] and w_code["postcards"] == []
    for leak in ("明区关联书签", "明区关联提醒", "明区关联明信片"):
        assert leak not in w_day["rendered_text"]
        assert leak not in w_code["rendered_text"]

    # Visible in wake(night) & include_dark=True lists
    w_night = svc_r.wake(mode="night", now=now_str, lazy_seal=False)
    assert [b["id"] for b in w_night["bookmarks"]] == [r_bm]
    assert [r["id"] for r in w_night["reminders"]] == [r_rem]
    assert [p["id"] for p in w_night["postcards"]] == [r_pc]
    assert svc_r.bookmark("list", include_dark=True, now=now_str)["total"] == 1
    assert svc_r.remind("list", include_dark=True, now=now_str)["total"] == 1
    assert svc_r.postcard("list", include_dark=True, now=now_str)["total"] == 1

    # Confirmed declassification of source entry MUST NOT downgrade linked bookmark/remind/postcard
    decl_s1 = svc_r.mend(
        "set_sensitivity",
        entry_id=e_light,
        sensitivity="light",
        reason="false alarm check",
        include_dark=True,
        now=now_str,
    )
    assert decl_s1["requires_confirmation"] is True
    svc_r.mend(
        "set_sensitivity",
        entry_id=e_light,
        sensitivity="light",
        reason="false alarm check",
        confirm_token=decl_s1["confirm_token"],
        include_dark=True,
        now=now_str,
    )
    assert svc_r.bookmark("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.remind("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.postcard("list", include_dark=False, now=now_str)["total"] == 0

    # F. Retroactive ratchet via mend(patch_entry) wordlist hit
    e_patch = svc_r.ink(
        "diary",
        [{"content": "待补丁的普通日记", "sensitivity": "light"}],
        occurred_start="2026-12-10T08:30:00+08:00",
    )["entry_id"]
    p_bm = svc_r.bookmark("upsert", title="补丁关联书签", kind="ongoing", source_entry_id=e_patch, now=now_str)["bookmark"]["id"]
    p_rem = svc_r.remind("upsert", title="补丁关联提醒", source_entry_id=e_patch, now=now_str)["reminder"]["id"]
    p_pc = svc_r.postcard("write", content="补丁关联明信片", source_entry_id=e_patch, now=now_str)["postcard"]["id"]

    patched = svc_r.mend(
        "patch_entry",
        entry_id=e_patch,
        expected_version=1,
        patches=[{"old_text": "普通日记", "new_text": "BDSM私密日记"}],
        now=now_str,
    )
    assert patched["auto_upgraded_segments"]
    assert p_bm in patched["ratcheted"]["bookmarks"]
    assert p_rem in patched["ratcheted"]["reminders"]
    assert p_pc in patched["ratcheted"]["postcards"]
    assert svc_r.bookmark("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.remind("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.postcard("list", include_dark=False, now=now_str)["total"] == 0

    # G. Retroactive ratchet when a light topic upgrades to dark on a subsequent dark ink!
    t_entry1 = svc_r.ink(
        "topic",
        [{"content": "主题本第一条普通笔记", "sensitivity": "light"}],
        target_id="evolving-topic",
        title="渐进主题本",
        occurred_start="2026-12-10T09:00:00+08:00",
    )["entry_id"]
    t_bm = svc_r.bookmark("upsert", title="主题关联书签", kind="ongoing", source_entry_id=t_entry1, now=now_str)["bookmark"]["id"]
    t_rem = svc_r.remind("upsert", title="主题关联提醒", source_entry_id=t_entry1, now=now_str)["reminder"]["id"]
    t_pc = svc_r.postcard("write", content="主题关联明信片", source_entry_id=t_entry1, now=now_str)["postcard"]["id"]
    assert svc_r.bookmark("list", include_dark=False, now=now_str)["total"] == 1
    assert svc_r.remind("list", include_dark=False, now=now_str)["total"] == 1
    assert svc_r.postcard("list", include_dark=False, now=now_str)["total"] == 1

    # Ink a dark second entry into the same topic -> topic upgrades to dark -> ALL 3 linked to entry1 ratchet to dark!
    t_entry2 = svc_r.ink(
        "topic",
        [{"content": "主题本第二条暗区正文", "sensitivity": "dark"}],
        target_id="evolving-topic",
        occurred_start="2026-12-10T09:15:00+08:00",
    )
    assert t_entry2["fixed_sensitivity"] == "dark"
    assert svc_r.bookmark("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.remind("list", include_dark=False, now=now_str)["total"] == 0
    assert svc_r.postcard("list", include_dark=False, now=now_str)["total"] == 0
    assert any(b["id"] == t_bm and b["sensitivity"] == "dark" for b in svc_r.bookmark("list", include_dark=True, now=now_str)["bookmarks"])
    assert any(r["id"] == t_rem and r["sensitivity"] == "dark" for r in svc_r.remind("list", include_dark=True, now=now_str)["reminders"])
    assert any(p["id"] == t_pc and p["sensitivity"] == "dark" for p in svc_r.postcard("list", include_dark=True, now=now_str)["postcards"])


# ---------------------------------------------------------------------------
# 5. End-to-end MCP (strictly 8 tools) + REST API (/api/v1/bookmark|remind|postcard)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase15_mcp_8_tools_and_rest_api_e2e(tmp_path: Path) -> None:
    token = "phase15-e2e-bearer-token-999"
    svc = _make_service(tmp_path, auth_tokens=[token])
    mcp = create_mcp_server(svc)
    app = create_app(svc)
    auth_headers = {"Authorization": f"Bearer {token}"}
    now_str = "2026-12-10T10:00:00+08:00"

    # Public package exports
    assert rosemary.PHASE1_MCP_TOOL_NAMES == PHASE1_MCP_TOOL_NAMES
    assert rosemary.PHASE15_MCP_TOOL_NAMES == PHASE15_MCP_TOOL_NAMES
    assert rosemary.MCP_TOOL_NAMES == MCP_TOOL_NAMES
    assert len(MCP_TOOL_NAMES) == 8

    # A. Direct MCP registry & calls
    tools = await mcp.list_tools()
    tool_names = [t.name for t in tools]
    assert set(tool_names) == set(MCP_TOOL_NAMES)
    assert len(tool_names) == 8
    assert "purge" not in tool_names

    bm_mcp = await mcp.call_tool(
        "bookmark",
        {
            "action": "upsert",
            "title": "MCP测试书签",
            "kind": "since",
            "scope": "global",
            "now": now_str,
        },
    )
    assert not bm_mcp.is_error
    bm_id = json.loads(bm_mcp.content[0].text)["bookmark"]["id"]

    rem_mcp = await mcp.call_tool(
        "remind",
        {
            "action": "upsert",
            "title": "MCP测试提醒",
            "due_at": "2026-12-10T09:00:00+08:00",
            "now": now_str,
        },
    )
    assert not rem_mcp.is_error
    rem_id = json.loads(rem_mcp.content[0].text)["reminder"]["id"]

    pc_mcp = await mcp.call_tool(
        "postcard",
        {
            "action": "write",
            "channel": "talk",
            "content": "MCP测试明信片",
            "now": now_str,
        },
    )
    assert not pc_mcp.is_error
    pc_id = json.loads(pc_mcp.content[0].text)["postcard"]["id"]

    wake_mcp = await mcp.call_tool("wake", {"mode": "day", "now": now_str})
    assert not wake_mcp.is_error
    wake_data = json.loads(wake_mcp.content[0].text)
    assert list(wake_data.keys()) == ["mode", "rendered_text", "truncated"]
    assert wake_data["mode"] == "day"
    assert "MCP测试书签" in wake_data["rendered_text"]
    assert "MCP测试提醒" in wake_data["rendered_text"]
    assert "MCP测试明信片" in wake_data["rendered_text"]
    # Full structured dict remains available on service.wake() / REST /api/v1/wake
    wake_full = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert any(b["id"] == bm_id for b in wake_full["bookmarks"])
    assert any(r["id"] == rem_id for r in wake_full["reminders"])
    assert any(p["id"] == pc_id for p in wake_full["postcards"])

    # Direct MCP error case raises ToolError with structured code
    with pytest.raises(ToolError, match="missing_anchor_date"):
        await mcp.call_tool(
            "bookmark",
            {"action": "upsert", "title": "坏倒计时", "kind": "countdown", "now": now_str},
        )

    # B. Streamable HTTP /mcp + Unified REST API via FastAPI TestClient
    with TestClient(app) as client:
        # 1) Streamable HTTP /mcp error returns isError=True
        mcp_headers = {
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {token}",
        }
        init_resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "phase15-test", "version": "0.1"},
                },
            },
            headers=mcp_headers,
        )
        assert init_resp.status_code == 200
        session_headers = {**mcp_headers, "Mcp-Session-Id": init_resp.headers["mcp-session-id"]}
        client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=session_headers,
        )

        err_call = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "bookmark",
                    "arguments": {"action": "upsert", "title": "无目标日", "kind": "countdown"},
                },
            },
            headers=session_headers,
        )
        assert err_call.status_code == 200
        err_result = err_call.json()["result"]
        assert err_result.get("isError") is True
        assert "missing_anchor_date" in err_result["content"][0]["text"]

        # 2) REST API requires Bearer auth -> 401 without token
        for ep, body in (
            ("/api/v1/bookmark", {"action": "list"}),
            ("/api/v1/remind", {"action": "list"}),
            ("/api/v1/postcard", {"action": "list"}),
        ):
            unauth = client.post(ep, json=body)
            assert unauth.status_code == 401

        # 3) REST happy paths
        r_bm = client.post(
            "/api/v1/bookmark",
            json={
                "action": "upsert",
                "title": "REST书签",
                "kind": "ongoing",
                "scope": "code",
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert r_bm.status_code == 200
        rest_bm_id = r_bm.json()["bookmark"]["id"]

        r_rem = client.post(
            "/api/v1/remind",
            json={
                "action": "upsert",
                "title": "REST提醒",
                "due_at": "2026-12-10T09:30:00+08:00",
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert r_rem.status_code == 200
        rest_rem_id = r_rem.json()["reminder"]["id"]

        r_pc = client.post(
            "/api/v1/postcard",
            json={
                "action": "write",
                "channel": "CODE",
                "content": "REST代码明信片",
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert r_pc.status_code == 200
        rest_pc_id = r_pc.json()["postcard"]["id"]

        r_wake_code = client.post(
            "/api/v1/wake",
            json={"mode": "code", "now": now_str, "lazy_seal": False},
            headers=auth_headers,
        )
        assert r_wake_code.status_code == 200
        wake_code_data = r_wake_code.json()
        assert any(b["id"] == rest_bm_id for b in wake_code_data["bookmarks"])
        assert any(p["id"] == rest_pc_id for p in wake_code_data["postcards"])

        r_wake_day = client.post(
            "/api/v1/wake",
            json={"mode": "day", "now": now_str, "lazy_seal": False},
            headers=auth_headers,
        )
        assert r_wake_day.status_code == 200
        assert any(r["id"] == rest_rem_id for r in r_wake_day.json()["reminders"])

        # 4) Structured REST error codes: 400, 403, 404, 409
        # 400 ValidationError
        e400 = client.post(
            "/api/v1/bookmark",
            json={"action": "upsert", "title": "缺日期倒计时", "kind": "countdown", "now": now_str},
            headers=auth_headers,
        )
        assert e400.status_code == 400
        assert e400.json()["error"]["code"] == "missing_anchor_date"

        # 403 PermissionDeniedError (dark -> light declassify guard)
        dark_bm = client.post(
            "/api/v1/bookmark",
            json={"action": "upsert", "title": "暗书签", "kind": "ongoing", "sensitivity": "dark", "now": now_str},
            headers=auth_headers,
        ).json()["bookmark"]["id"]
        e403 = client.post(
            "/api/v1/bookmark",
            json={
                "action": "upsert",
                "bookmark_id": dark_bm,
                "sensitivity": "light",
                "include_dark": True,
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert e403.status_code == 403
        assert e403.json()["error"]["code"] == "declassify_not_allowed"

        # 404 NotFoundError
        e404 = client.post(
            "/api/v1/bookmark",
            json={"action": "close", "bookmark_id": "bm_does_not_exist", "now": now_str},
            headers=auth_headers,
        )
        assert e404.status_code == 404
        assert e404.json()["error"]["code"] == "bookmark_not_found"

        # 409 ConflictError (append_log on closed bookmark)
        client.post(
            "/api/v1/bookmark",
            json={"action": "close", "bookmark_id": rest_bm_id, "now": now_str},
            headers=auth_headers,
        )
        e409 = client.post(
            "/api/v1/bookmark",
            json={"action": "append_log", "bookmark_id": rest_bm_id, "content": "已关不能写", "now": now_str},
            headers=auth_headers,
        )
        assert e409.status_code == 409
        assert e409.json()["error"]["code"] == "bookmark_closed"

        # 409 ConflictError on idempotency_key conflict via REST API
        idem_ok = client.post(
            "/api/v1/postcard",
            json={
                "action": "write",
                "idempotency_key": "rest-pc-key-1",
                "channel": "code",
                "content": "幂等测试明信片",
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert idem_ok.status_code == 200
        assert idem_ok.json()["deduplicated"] is False
        idem_dup = client.post(
            "/api/v1/postcard",
            json={
                "action": "write",
                "idempotency_key": "rest-pc-key-1",
                "channel": "code",
                "content": "幂等测试明信片",
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert idem_dup.status_code == 200
        assert idem_dup.json()["deduplicated"] is True
        assert idem_dup.json()["dedup_reason"] == "idempotency_key"
        assert idem_dup.json()["postcard"]["id"] == idem_ok.json()["postcard"]["id"]

        idem_conflict = client.post(
            "/api/v1/postcard",
            json={
                "action": "write",
                "idempotency_key": "rest-pc-key-1",
                "channel": "code",
                "content": "同key不同内容必须409",
                "now": now_str,
            },
            headers=auth_headers,
        )
        assert idem_conflict.status_code == 409
        assert idem_conflict.json()["error"]["code"] == "idempotency_conflict"


# ---------------------------------------------------------------------------
# 6. Phase 1.5 Idempotency Keys, bookmark_logs Ratchet, PRAGMA user_version Migration & FTS5 Probe
# ---------------------------------------------------------------------------


def test_phase15_idempotency_keys_across_all_create_append_ops(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="idem_15.db")
    now_str = "2026-12-10T10:00:00+08:00"

    # 1. bookmark(upsert)
    bm1 = svc.bookmark(
        "upsert",
        idempotency_key="bm-key-1",
        title="买机票倒计时",
        kind="countdown",
        scope="talk",
        anchor_date="2026-12-20",
        now=now_str,
    )
    assert bm1["created"] is True
    assert bm1["deduplicated"] is False
    assert bm1["dedup_reason"] is None

    bm1_retry = svc.bookmark(
        "upsert",
        idempotency_key="bm-key-1",
        title="买机票倒计时",
        kind="countdown",
        scope="talk",
        anchor_date="2026-12-20",
        now="2026-12-10T10:05:00+08:00",
    )
    assert bm1_retry["created"] is False
    assert bm1_retry["deduplicated"] is True
    assert bm1_retry["dedup_reason"] == "idempotency_key"
    assert bm1_retry["bookmark"]["id"] == bm1["bookmark"]["id"]

    with pytest.raises(ConflictError) as exc_bm:
        svc.bookmark(
            "upsert",
            idempotency_key="bm-key-1",
            title="换了标题的内容",
            kind="countdown",
            scope="talk",
            anchor_date="2026-12-20",
            now=now_str,
        )
    assert exc_bm.value.code == "idempotency_conflict"
    assert exc_bm.value.status_code == 409

    # 2. bookmark(append_log)
    bm_id = bm1["bookmark"]["id"]
    log1 = svc.bookmark(
        "append_log",
        bookmark_id=bm_id,
        idempotency_key="bml-key-1",
        content="查好了航班价格",
        window_id="win-1",
        now=now_str,
    )
    assert log1["deduplicated"] is False
    assert log1["dedup_reason"] is None
    assert log1["log_count"] == 1

    log1_retry = svc.bookmark(
        "append_log",
        bookmark_id=bm_id,
        idempotency_key="bml-key-1",
        content="查好了航班价格",
        window_id="win-1",
        now="2026-12-10T10:06:00+08:00",
    )
    assert log1_retry["deduplicated"] is True
    assert log1_retry["dedup_reason"] == "idempotency_key"
    assert log1_retry["appended_log"]["id"] == log1["appended_log"]["id"]
    assert log1_retry["log_count"] == 1

    with pytest.raises(ConflictError) as exc_log:
        svc.bookmark(
            "append_log",
            bookmark_id=bm_id,
            idempotency_key="bml-key-1",
            content="完全不同的日志文本",
            window_id="win-1",
            now=now_str,
        )
    assert exc_log.value.code == "idempotency_conflict"

    # 3. remind(upsert)
    rem1 = svc.remind(
        "upsert",
        idempotency_key="rem-key-1",
        title="体检预约",
        notes="空腹抽血",
        due_at="2026-12-15",
        recurrence="yearly",
        now=now_str,
    )
    assert rem1["created"] is True
    assert rem1["deduplicated"] is False
    assert rem1["dedup_reason"] is None

    rem1_retry = svc.remind(
        "upsert",
        idempotency_key="rem-key-1",
        title="体检预约",
        notes="空腹抽血",
        due_at="2026-12-15",
        recurrence="yearly",
        now="2026-12-10T10:07:00+08:00",
    )
    assert rem1_retry["created"] is False
    assert rem1_retry["deduplicated"] is True
    assert rem1_retry["dedup_reason"] == "idempotency_key"
    assert rem1_retry["reminder"]["id"] == rem1["reminder"]["id"]

    with pytest.raises(ConflictError) as exc_rem:
        svc.remind(
            "upsert",
            idempotency_key="rem-key-1",
            title="改了标题的提醒",
            notes="空腹抽血",
            due_at="2026-12-15",
            recurrence="yearly",
            now=now_str,
        )
    assert exc_rem.value.code == "idempotency_conflict"

    # 4. postcard(write)
    pc1 = svc.postcard(
        "write",
        idempotency_key="pc-key-1",
        channel="code",
        content="阶段2开始推进",
        now=now_str,
    )
    assert pc1["deduplicated"] is False
    assert pc1["dedup_reason"] is None

    pc1_retry = svc.postcard(
        "write",
        idempotency_key="pc-key-1",
        channel="CODE",
        content="阶段2开始推进",
        now="2026-12-10T10:08:00+08:00",
    )
    assert pc1_retry["deduplicated"] is True
    assert pc1_retry["dedup_reason"] == "idempotency_key"
    assert pc1_retry["postcard"]["id"] == pc1["postcard"]["id"]

    with pytest.raises(ConflictError) as exc_pc:
        svc.postcard(
            "write",
            idempotency_key="pc-key-1",
            channel="code",
            content="不一样的内容",
            now=now_str,
        )
    assert exc_pc.value.code == "idempotency_conflict"


def test_bookmark_logs_bidirectional_dark_inheritance_and_ratchet(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="bml_ratchet.db")
    now_str = "2026-12-10T10:00:00+08:00"

    # A. Parent bookmark is dark -> new log inherits dark automatically
    dark_bm = svc.bookmark("upsert", title="暗区书签", kind="ongoing", sensitivity="dark", now=now_str)["bookmark"]["id"]
    log_on_dark = svc.bookmark("append_log", bookmark_id=dark_bm, content="普通措辞日志", include_dark=True, now=now_str)
    assert log_on_dark["inherited_dark"] is True
    assert log_on_dark["appended_log"]["sensitivity"] == "dark"

    # B. Entry -> bookmark -> cascades to ALL bookmark_logs when entry turns dark
    e1 = svc.ink("diary", [{"content": "明区来源1", "sensitivity": "light"}], occurred_start="2026-12-10T08:00:00+08:00")["entry_id"]
    bm_a = svc.bookmark("upsert", title="关联来源1的书签", kind="ongoing", source_entry_id=e1, now=now_str)["bookmark"]["id"]
    log_a = svc.bookmark("append_log", bookmark_id=bm_a, content="书签A的普通日志", now=now_str)["appended_log"]["id"]

    res_a = svc.mend("set_sensitivity", entry_id=e1, sensitivity="dark", now=now_str)
    assert bm_a in res_a["ratcheted"]["bookmarks"]
    assert log_a in res_a["ratcheted"]["bookmark_logs"]
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT sensitivity FROM bookmarks WHERE id = ?", (bm_a,)).fetchone()["sensitivity"] == "dark"
        assert conn.execute("SELECT sensitivity FROM bookmark_logs WHERE id = ?", (log_a,)).fetchone()["sensitivity"] == "dark"

    # C. Entry -> bookmark_log -> cascades to parent bookmark AND sibling bookmark_logs!
    e2 = svc.ink("diary", [{"content": "明区来源2", "sensitivity": "light"}], occurred_start="2026-12-10T08:30:00+08:00")["entry_id"]
    bm_b = svc.bookmark("upsert", title="独立明区书签B", kind="ongoing", now=now_str)["bookmark"]["id"]
    log_b1 = svc.bookmark("append_log", bookmark_id=bm_b, content="无关普通日志", now=now_str)["appended_log"]["id"]
    log_b2 = svc.bookmark("append_log", bookmark_id=bm_b, content="引用来源2的日志", source_entry_id=e2, now=now_str)["appended_log"]["id"]
    assert svc.bookmark("list", include_dark=False, now=now_str)["total"] == 1

    res_b = svc.mend("set_sensitivity", entry_id=e2, sensitivity="dark", now=now_str)
    assert bm_b in res_b["ratcheted"]["bookmarks"]
    assert log_b1 in res_b["ratcheted"]["bookmark_logs"]
    assert log_b2 in res_b["ratcheted"]["bookmark_logs"]
    assert svc.bookmark("list", include_dark=False, now=now_str)["total"] == 0
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT sensitivity FROM bookmarks WHERE id = ?", (bm_b,)).fetchone()["sensitivity"] == "dark"
        for lid in (log_b1, log_b2):
            assert conn.execute("SELECT sensitivity FROM bookmark_logs WHERE id = ?", (lid,)).fetchone()["sensitivity"] == "dark"


def test_schema_user_version_legacy_v0_migration_and_fts5_probe(tmp_path: Path) -> None:
    # A. Fresh DB sets PRAGMA user_version == CURRENT_SCHEMA_VERSION (5)
    fresh_db = Database(tmp_path / "fresh.db")
    fresh_db.init_db()
    with fresh_db.read_conn() as conn:
        ver = conn.execute("PRAGMA user_version").fetchone()[0]
        assert ver == CURRENT_SCHEMA_VERSION == 5
        bm_cols = {r["name"] for r in conn.execute("PRAGMA table_info(bookmarks)").fetchall()}
        assert "logs_json" not in bm_cols
        assert "idempotency_key" in bm_cols

    # B. Legacy v0 DB with bookmarks.logs_json & no idempotency_key columns migrates seamlessly
    legacy_path = tmp_path / "legacy_v0.db"
    raw_conn = sqlite3.connect(str(legacy_path))
    raw_conn.executescript(
        """
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            doc_type TEXT NOT NULL,
            slug TEXT UNIQUE,
            title TEXT NOT NULL,
            summary_hint TEXT,
            boot_profiles_json TEXT,
            fixed_sensitivity TEXT,
            diary_date TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            deleted_at TEXT,
            purge_after TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE entries (
            id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES documents(id),
            seq INTEGER NOT NULL,
            idempotency_key TEXT UNIQUE,
            content_sha256 TEXT NOT NULL,
            window_id TEXT,
            occurred_start TEXT NOT NULL,
            occurred_end TEXT,
            recorded_tz TEXT NOT NULL,
            author TEXT NOT NULL,
            raw_segments_json TEXT NOT NULL,
            has_dark INTEGER NOT NULL DEFAULT 0,
            version INTEGER NOT NULL DEFAULT 1,
            derivation_status TEXT NOT NULL DEFAULT 'pending',
            derivation_attempts INTEGER NOT NULL DEFAULT 0,
            derivation_error TEXT,
            meta_json TEXT,
            deleted_at TEXT,
            purge_after TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE bookmarks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            kind TEXT NOT NULL,
            scope TEXT NOT NULL DEFAULT 'global',
            anchor_date TEXT,
            expires_at TEXT,
            sensitivity TEXT NOT NULL DEFAULT 'light',
            source_entry_id TEXT REFERENCES entries(id),
            logs_json TEXT NOT NULL DEFAULT '[]',
            closed_at TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE reminders (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            notes TEXT,
            due_at TEXT,
            recurrence TEXT,
            recurrence_interval INTEGER,
            sensitivity TEXT NOT NULL DEFAULT 'light',
            source_entry_id TEXT REFERENCES entries(id),
            completed_at TEXT,
            snoozed_until TEXT,
            deleted_at TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE postcards (
            id TEXT PRIMARY KEY,
            channel TEXT NOT NULL,
            content TEXT NOT NULL,
            sensitivity TEXT NOT NULL DEFAULT 'light',
            source_entry_id TEXT REFERENCES entries(id),
            archived_at TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    raw_conn.execute(
        """
        INSERT INTO bookmarks (id, title, kind, scope, anchor_date, sensitivity, logs_json, updated_at)
        VALUES
            ('bm_leg_light', '旧明区书签', 'since', 'talk', '2026-12-01', 'light',
             '[{"ts":"2026-12-02T10:00:00+08:00","text":"旧JSON日志1","window_id":"w1"},"旧纯文本日志2"]',
             '2026-12-02T10:00:00+08:00'),
            ('bm_leg_dark', '旧暗区书签', 'ongoing', 'talk', NULL, 'dark',
             '[{"ts":"2026-12-03T22:00:00+08:00","text":"旧暗区日志"}]',
             '2026-12-03T22:00:00+08:00')
        """
    )
    raw_conn.commit()
    assert raw_conn.execute("PRAGMA user_version").fetchone()[0] == 0
    raw_conn.close()

    # Initialize via RosemaryService -> triggers v0 -> v1 -> v2 -> v3 migration
    migrated_svc = RosemaryService(
        RosemaryConfig(db_path=legacy_path, backup_monitor_enabled=False),
        tokenizer=ChineseTokenizer(isolated=True),
    )
    with migrated_svc.db.read_conn() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5
        bm_cols = {r["name"] for r in conn.execute("PRAGMA table_info(bookmarks)").fetchall()}
        rem_cols = {r["name"] for r in conn.execute("PRAGMA table_info(reminders)").fetchall()}
        pc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(postcards)").fetchall()}
        assert "logs_json" not in bm_cols
        assert "idempotency_key" in bm_cols
        assert "idempotency_key" in rem_cols
        assert "idempotency_key" in pc_cols

        light_logs = conn.execute(
            "SELECT content, sensitivity, window_id FROM bookmark_logs WHERE bookmark_id = 'bm_leg_light' ORDER BY created_at ASC, id ASC"
        ).fetchall()
        assert len(light_logs) == 2
        assert {r["content"] for r in light_logs} == {"旧JSON日志1", "旧纯文本日志2"}
        assert all(r["sensitivity"] == "light" for r in light_logs)

        dark_logs = conn.execute(
            "SELECT content, sensitivity FROM bookmark_logs WHERE bookmark_id = 'bm_leg_dark'"
        ).fetchall()
        assert len(dark_logs) == 1
        assert dark_logs[0]["content"] == "旧暗区日志"
        assert dark_logs[0]["sensitivity"] == "dark"

    # Re-running init_db() is completely idempotent and does not duplicate migrated logs
    migrated_svc.db.init_db()
    with migrated_svc.db.read_conn() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM bookmark_logs").fetchone()[0]
        assert cnt == 3

    # C. FTS5 availability probe raises a clear RuntimeError if FTS5 is unavailable
    class _BrokenFTS5Conn:
        def execute(self, sql: str, *_args: Any, **_kwargs: Any) -> Any:
            if "fts5" in sql.lower():
                raise sqlite3.OperationalError("no such module: fts5")
            raise AssertionError(f"unexpected SQL: {sql}")

    with pytest.raises(RuntimeError, match="FTS5"):
        Database._check_fts5_available(_BrokenFTS5Conn())  # type: ignore[arg-type]
