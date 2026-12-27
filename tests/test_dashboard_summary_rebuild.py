"""Tests for Dashboard summary rebuild endpoint, light/dark isolation, and UI pill audit."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.errors import ValidationError
from rosemary.http_app import create_app
from rosemary.service import RosemaryService
from rosemary.time_utils import iso_week_key, monday_of
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_rebuild_secret_token_2026_abcdefghijklmnopqrstuvwxyz"
DASHBOARD_HTML_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "rosemary"
    / "static"
    / "dashboard.html"
)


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


def _seed_recent_summaries(svc: RosemaryService) -> tuple[str, str, str]:
    """Seed diary entries + sealed light & full summaries for recent day, last week, and old day."""
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    recent_day = (today - timedelta(days=2)).isoformat()
    last_week_monday = monday_of(today - timedelta(days=7))
    last_week_day = last_week_monday.isoformat()
    recent_week = iso_week_key(last_week_monday)
    old_day = (today - timedelta(days=90)).isoformat()
    now_str = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

    # Seed real diary entries (light + dark) so both summaries-table and documents-table scans find them
    for day_str in (recent_day, last_week_day, old_day):
        svc.ink(
            target_type="diary",
            occurred_start=f"{day_str}T10:00:00+08:00",
            segments=[
                {"content": f"{day_str} 明区日记测试记录", "sensitivity": "light"},
                {"content": f"{day_str} 暗区日记测试记录", "sensitivity": "dark"},
            ],
            server_received_at=f"{day_str}T10:00:00+08:00",
        )

    with svc.db.write_tx() as conn:
        # Clear any auto-enqueued jobs from ink() so we cleanly observe rebuild jobs
        conn.execute("DELETE FROM jobs")
        for gran, pkey in (("day", recent_day), ("week", recent_week), ("day", old_day)):
            for track in ("light", "full"):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO summaries (
                        granularity, period_key, track, fine_text, coarse_text,
                        key_points_json, status, source_hash, entry_count, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'sealed', ?, 1, ?)
                    """,
                    (
                        gran,
                        pkey,
                        track,
                        f"{gran} {pkey} {track} fine",
                        f"{gran} {pkey} {track} coarse",
                        json.dumps(["测试要点"], ensure_ascii=False),
                        f"hash_{gran}_{pkey}_{track}",
                        now_str,
                    ),
                )
    return recent_day, recent_week, old_day


def _summary_statuses(svc: RosemaryService) -> dict[tuple[str, str, str], str]:
    with svc.db.read_conn() as conn:
        rows = conn.execute(
            "SELECT granularity, period_key, track, status FROM summaries"
        ).fetchall()
    return {
        (str(r["granularity"]), str(r["period_key"]), str(r["track"])): str(r["status"])
        for r in rows
    }


def _pending_summary_jobs(svc: RosemaryService) -> list[dict[str, object]]:
    with svc.db.read_conn() as conn:
        rows = conn.execute(
            """
            SELECT job_type, dedup_key, payload_json, status
            FROM jobs
            WHERE status = 'pending' AND job_type = 'refresh_summary'
            """
        ).fetchall()
    out: list[dict[str, object]] = []
    for r in rows:
        payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
        out.append(
            {
                "job_type": str(r["job_type"]),
                "dedup_key": str(r["dedup_key"]),
                "payload": payload,
                "status": str(r["status"]),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 1. Auth & Input Validation
# ---------------------------------------------------------------------------


def test_rebuild_summaries_auth_and_validation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Missing / wrong auth -> 401
    assert client.post("/api/v1/dashboard/summaries/rebuild", json={}).status_code == 401
    assert (
        client.post(
            "/api/v1/dashboard/summaries/rebuild",
            headers={"Authorization": "Bearer wrong_token"},
            json={"days": 35, "include_dark": False},
        ).status_code
        == 401
    )

    # Out-of-range days rejected by FastAPI/Pydantic (422)
    r_zero = client.post(
        "/api/v1/dashboard/summaries/rebuild",
        headers=_auth_headers(),
        json={"days": 0, "include_dark": False},
    )
    assert r_zero.status_code in (400, 422)

    r_too_many = client.post(
        "/api/v1/dashboard/summaries/rebuild",
        headers=_auth_headers(),
        json={"days": 400, "include_dark": False},
    )
    assert r_too_many.status_code in (400, 422)

    # Service-layer validation guards invalid days including bool
    for bad_days in (0, -5, 366, 400, True):
        with pytest.raises(ValidationError) as exc_info:
            svc.dashboard_rebuild_recent_summaries(days=bad_days, include_dark=False)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_days"


# ---------------------------------------------------------------------------
# 2. Light vs Dark Track Isolation
# ---------------------------------------------------------------------------


def test_rebuild_summaries_light_mode_isolation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)
    recent_day, recent_week, old_day = _seed_recent_summaries(svc)

    res = client.post(
        "/api/v1/dashboard/summaries/rebuild",
        headers=_auth_headers(),
        json={"days": 35, "include_dark": False},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["days"] == 35
    assert body["tracks"] == ["light"]
    assert body["marked_days"] >= 1
    assert body["marked_weeks"] >= 1
    assert body["enqueued_jobs"] >= 1
    assert isinstance(body["cutoff_date"], str) and len(body["cutoff_date"]) == 10

    statuses = _summary_statuses(svc)
    # Light recent summaries marked dirty
    assert statuses[("day", recent_day, "light")] == "dirty"
    assert statuses[("week", recent_week, "light")] == "dirty"
    # Full track MUST remain untouched in light mode
    assert statuses[("day", recent_day, "full")] == "sealed"
    assert statuses[("week", recent_week, "full")] == "sealed"
    # Older summaries outside the 35-day window remain sealed
    assert statuses[("day", old_day, "light")] == "sealed"
    assert statuses[("day", old_day, "full")] == "sealed"

    # Enqueued jobs must strictly belong to 'light' track, never 'full'
    jobs = _pending_summary_jobs(svc)
    assert len(jobs) >= 1
    for job in jobs:
        payload = job["payload"]
        assert isinstance(payload, dict)
        assert payload.get("track") != "full"
        assert ":full" not in str(job["dedup_key"])


def test_rebuild_summaries_dark_mode_marks_both_tracks(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)
    recent_day, recent_week, old_day = _seed_recent_summaries(svc)

    res = client.post(
        "/api/v1/dashboard/summaries/rebuild",
        headers=_auth_headers(),
        json={"days": 35, "include_dark": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["days"] == 35
    assert set(body["tracks"]) == {"light", "full"}
    assert body["marked_days"] >= 2
    assert body["marked_weeks"] >= 2
    assert body["enqueued_jobs"] >= 2

    statuses = _summary_statuses(svc)
    assert statuses[("day", recent_day, "light")] == "dirty"
    assert statuses[("day", recent_day, "full")] == "dirty"
    assert statuses[("week", recent_week, "light")] == "dirty"
    assert statuses[("week", recent_week, "full")] == "dirty"
    assert statuses[("day", old_day, "light")] == "sealed"
    assert statuses[("day", old_day, "full")] == "sealed"

    jobs = _pending_summary_jobs(svc)
    tracks_in_jobs = {
        str(j["payload"].get("track"))
        for j in jobs
        if isinstance(j["payload"], dict) and j["payload"].get("track")
    }
    assert {"light", "full"}.issubset(tracks_in_jobs)


# ---------------------------------------------------------------------------
# 3. Static Audit of dashboard.html
# ---------------------------------------------------------------------------


def test_dashboard_html_summary_points_icon_and_rebuild_button() -> None:
    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")

    # 1. Neutral .summary-point-pill CSS exists alongside .key-anchor-pill
    assert ".summary-point-pill {" in html
    assert ".summary-point-pill .sp-mark" in html
    assert ".key-anchor-pill, .summary-point-pill" in html

    # 2. Week drawer & Day drawer render key_points using summary-point-pill + ◇ (not ★)
    week_kp_match = re.search(
        r"kps\.map\(a => `([^`]+)`\)",
        html,
    )
    assert week_kp_match is not None
    week_kp_tpl = week_kp_match.group(1)
    assert "summary-point-pill" in week_kp_tpl
    assert "◇" in week_kp_tpl
    assert "★" not in week_kp_tpl
    assert "key-anchor-pill" not in week_kp_tpl

    day_kp_match = re.search(
        r"sumKeyPoints\.map\(kp => `([^`]+)`\)",
        html,
    )
    assert day_kp_match is not None
    day_kp_tpl = day_kp_match.group(1)
    assert "summary-point-pill" in day_kp_tpl
    assert "◇" in day_kp_tpl
    assert "★" not in day_kp_tpl
    assert "key-anchor-pill" not in day_kp_tpl

    # 3. Fallback starredParts and keep_longer controls still use ★ and key-anchor-pill
    starred_fallback_match = re.search(
        r"starredParts\.map\(sp => `([^`]+)`\)",
        html,
    )
    assert starred_fallback_match is not None
    assert "key-anchor-pill" in starred_fallback_match.group(1)
    assert "★" in starred_fallback_match.group(1)
    assert 'class="sub-star"' in html
    assert "记牢记忆" in html
    assert "★ 已记牢" in html

    # 4. Settings UI exposes rebuild button and handler calling the new endpoint
    assert 'onclick="rebuildRecentSummaries(35)"' in html
    assert "重算近 35 天摘要" in html
    assert "window.rebuildRecentSummaries = async (days = 35)" in html
    assert '"/api/v1/dashboard/summaries/rebuild"' in html
    assert "include_dark: isDarkMode()" in html
    assert "window.confirm(" in html
