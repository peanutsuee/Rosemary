"""Tests for Dashboard Postcards tab API and part is_verbatim / is_playful flags."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import create_app
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_postcards_flags_token_2026_abcdefghijklmnopqrstuvwxyz"


def _make_client(tmp_path: Path) -> tuple[RosemaryService, TestClient]:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[AUTH_TOKEN],
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
    )
    svc = RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))
    app = create_app(svc, enable_embedded_worker=False)
    return svc, TestClient(app)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AUTH_TOKEN}"}


def test_dashboard_postcards_numbering_default_date_calendar_and_isolation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Day 1 (2026-12-20): talk #1 (archived) + code #1 (active)
    pc_t1 = svc.postcard(
        action="write",
        channel="talk",
        content="第一封日常留话\n有多行详细说明。",
        sensitivity="light",
        now="2026-12-20T10:00:00+08:00",
    )["postcard"]
    svc.postcard(action="archive", postcard_id=pc_t1["id"], now="2026-12-20T12:00:00+08:00")

    svc.postcard(
        action="write",
        channel="code",
        content="代码频道第一封交接：先检查单测再合并。",
        sensitivity="light",
        now="2026-12-20T15:00:00+08:00",
    )

    # Day 2 (2026-12-22): talk #2 (active)
    svc.postcard(
        action="write",
        channel="talk",
        content="第二封日常留话：记得提醒喝热水。",
        sensitivity="light",
        now="2026-12-22T21:00:00+08:00",
    )

    # Day 3 (2026-12-25): dark talk postcard (must be completely invisible in light mode!)
    svc.postcard(
        action="write",
        channel="talk",
        content="深夜暗区留话，白昼绝不能泄露。",
        sensitivity="dark",
        now="2026-12-25T23:30:00+08:00",
    )

    # 1. Light mode default (no date param) -> snaps to latest LIGHT date (2026-12-22), NOT dark 2026-12-25!
    r_def = client.get("/api/v1/dashboard/postcards?include_dark=false", headers=_auth_headers())
    assert r_def.status_code == 200
    data = r_def.json()
    assert data["active_date"] == "2026-12-22"
    assert [d["date"] for d in data["dates_with_postcards"]] == ["2026-12-20", "2026-12-22"]
    assert data["unarchived_counts"] == {"talk": 1, "code": 1, "other": 0, "total": 2}
    assert len(data["postcards"]) == 1
    assert data["postcards"][0]["channel"] == "talk"
    assert data["postcards"][0]["seq_no"] == 2

    # 2. Jump to 2026-12-20 -> talk #1 (archived) & code #1 (active)
    r_d1 = client.get(
        "/api/v1/dashboard/postcards?include_dark=false&date=2026-12-20",
        headers=_auth_headers(),
    )
    assert r_d1.status_code == 200
    pcs_d1 = r_d1.json()["postcards"]
    assert [(p["channel"], p["seq_no"], p["archived_at"] is not None) for p in pcs_d1] == [
        ("talk", 1, True),
        ("code", 1, False),
    ]

    # 3. Active mode -> all unarchived light postcards across dates (code #1 + talk #2)
    r_act = client.get(
        "/api/v1/dashboard/postcards?include_dark=false&mode=active",
        headers=_auth_headers(),
    )
    assert r_act.status_code == 200
    assert [(p["channel"], p["seq_no"]) for p in r_act.json()["postcards"]] == [
        ("code", 1),
        ("talk", 2),
    ]

    # 4. Night mode -> snaps to 2026-12-25 (dark talk #3) and includes all 3 dates
    r_dark = client.get("/api/v1/dashboard/postcards?include_dark=true", headers=_auth_headers())
    assert r_dark.status_code == 200
    d_dark = r_dark.json()
    assert d_dark["active_date"] == "2026-12-25"
    assert [d["date"] for d in d_dark["dates_with_postcards"]] == ["2026-12-20", "2026-12-22", "2026-12-25"]
    assert d_dark["postcards"][0]["seq_no"] == 3
    assert d_dark["postcards"][0]["sensitivity"] == "dark"


def test_patch_part_verbatim_and_playful_flags(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    svc.ink(
        target_type="diary",
        occurred_start="2026-12-20T18:00:00+08:00",
        segments=[{"content": "今天开玩笑说要买十杯奶茶", "sensitivity": "light"}],
    )
    day_before = client.get("/api/v1/dashboard/day/2026-12-20?include_dark=false", headers=_auth_headers()).json()
    part_id = day_before["entries"][0]["parts"][0]["part_id"]
    assert day_before["entries"][0]["parts"][0]["is_verbatim"] is False
    assert day_before["entries"][0]["parts"][0]["is_playful"] is False

    # Toggle both is_verbatim and is_playful on
    r_patch = client.patch(
        f"/api/v1/dashboard/parts/{part_id}",
        json={"is_verbatim": True, "is_playful": True, "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["is_verbatim"] is True
    assert r_patch.json()["is_playful"] is True

    # Reload day and confirm persisted on both part and raw_segment
    day_after = client.get("/api/v1/dashboard/day/2026-12-20?include_dark=false", headers=_auth_headers()).json()
    assert day_after["entries"][0]["parts"][0]["is_verbatim"] is True
    assert day_after["entries"][0]["parts"][0]["is_playful"] is True
    assert day_after["entries"][0]["raw_segments"][0]["verbatim"] is True
    assert day_after["entries"][0]["raw_segments"][0]["playful"] is True
