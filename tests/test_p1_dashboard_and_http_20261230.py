"""Regression tests for P1-2, P1-4, P1-5, P1-6, P1-7, and Part III-4 (Dashboard & HTTP API)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import rosemary.http_app as http_app_mod
from rosemary.config import RosemaryConfig
from rosemary.dashboard_service import (
    dashboard_calendar,
    dashboard_create_person,
    dashboard_day,
    dashboard_list_people,
    dashboard_list_postcards,
    dashboard_recall_logs,
    dashboard_transfer_trash_item,
)
from rosemary.errors import PermissionDeniedError
from rosemary.http_app import create_app
from rosemary.service import RosemaryService


def _make_service(tmp_path: Path, *, day_cutoff: str = "04:00") -> tuple[RosemaryService, str]:
    token = "p1-dash-http-test-token"
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        auth_tokens=(token,),
        user_tz="Asia/Shanghai",
        day_cutoff=day_cutoff,
        recall_hook_gate_enabled=False,
    )
    svc = RosemaryService(cfg)
    return svc, token


# ---------------------------------------------------------------------------
# P1-2: Intimate preference false-positive & meta_json merge safety
# ---------------------------------------------------------------------------


def test_p1_2_intimate_preference_not_misclassified_as_person(tmp_path: Path) -> None:
    svc, _ = _make_service(tmp_path)
    svc.ink(
        "boot",
        target_id="boot:intimate",
        fixed_sensitivity="dark",
        segments=[
            {
                "content": "\n".join(
                    [
                        "- [雷区] 某词（禁用）：绝对不要提 | 触发词: 某词",
                        "- [忌口] 香菜（坚决不吃）：闻到就难受 | 触发词: 香菜",
                        "- [喜好] 温柔低语（偏好）：哄睡时很管用 | 触发词: 哄睡",
                        "- [禁区] 粗暴语气（绝不）：立刻停止 | 触发词: 粗暴",
                        "- [人物] 阿九（秘密好友）：只有深夜才聊起 | 触发词: 阿九, 小九",
                    ]
                ),
                "sensitivity": "dark",
            }
        ],
    )

    res = dashboard_list_people(svc, include_dark=True, dark_only=True)
    names = [p["name"] for p in res["people"]]
    assert names == ["阿九"]


def test_p1_2_people_meta_json_merges_latest_in_write_tx(tmp_path: Path) -> None:
    svc, _ = _make_service(tmp_path)
    p1 = dashboard_create_person(
        svc,
        name="林小满",
        relation="大学闺蜜",
        circle="朋友",
        note="爱喝抹茶拿铁",
        triggers=["林小满", "小满"],
    )

    # Inject an extra unrelated key into entries.meta_json AFTER read but BEFORE write_tx
    # by hooking service.mend to simulate a concurrent meta_json writer.
    orig_mend = svc.mend

    def _mend_with_concurrent_meta(*args, **kwargs):
        res = orig_mend(*args, **kwargs)
        with svc.db.write_tx() as conn:
            row = conn.execute(
                """
                SELECT e.id, e.meta_json
                FROM entries e
                JOIN documents d ON d.id = e.doc_id
                WHERE d.slug = 'boot:people' AND e.deleted_at IS NULL
                ORDER BY e.seq DESC LIMIT 1
                """
            ).fetchone()
            assert row is not None
            cur_meta = json.loads(row["meta_json"] or "{}")
            cur_meta["concurrent_marker"] = "must_survive"
            conn.execute(
                "UPDATE entries SET meta_json = ? WHERE id = ?",
                (json.dumps(cur_meta, ensure_ascii=False), row["id"]),
            )
        return res

    svc.mend = _mend_with_concurrent_meta  # type: ignore[method-assign]
    try:
        p2 = dashboard_create_person(
            svc,
            name="周沉",
            relation="同事",
            circle="工作",
            note="一起做后端",
            triggers=["周沉"],
        )
    finally:
        svc.mend = orig_mend  # type: ignore[method-assign]

    with svc.db.read_conn() as conn:
        row = conn.execute(
            """
            SELECT e.meta_json
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.slug = 'boot:people' AND e.deleted_at IS NULL
            ORDER BY e.seq DESC LIMIT 1
            """
        ).fetchone()
        assert row is not None
        meta = json.loads(row["meta_json"] or "{}")

    assert meta.get("concurrent_marker") == "must_survive"
    assert p1["id"] in meta.get("people_meta", {})
    assert p2["id"] in meta.get("people_meta", {})


# ---------------------------------------------------------------------------
# P1-4: Trash dark item -> light topic bucket requires explicit confirmation
# ---------------------------------------------------------------------------


def test_p1_4_trash_dark_transfer_to_light_topic_requires_confirm(tmp_path: Path) -> None:
    svc, token = _make_service(tmp_path)
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Create a light topic bucket
    light_topic = svc.ink(
        "topic",
        target_id="daily-notes",
        title="日常随记",
        segments=[{"content": "平时可见的明区笔记。", "sensitivity": "light"}],
    )
    topic_doc_id = light_topic["doc_id"]

    # 2. Create a dark diary entry and soft-delete it into trash
    dark_entry = svc.ink(
        "diary",
        occurred_start="2026-12-20T23:30:00+08:00",
        segments=[{"content": "暗区回收站测试内容。", "sensitivity": "dark"}],
    )
    svc.mend("soft_delete", entry_id=dark_entry["entry_id"], include_dark=True, reason="test")

    # 3. Direct service call without confirm_upgrade_dark -> PermissionDeniedError
    with pytest.raises(PermissionDeniedError) as exc_info:
        dashboard_transfer_trash_item(
            svc,
            item_type="entry",
            item_id=dark_entry["entry_id"],
            destination="topic",
            topic_doc_id=topic_doc_id,
            include_dark=True,
        )
    assert exc_info.value.code == "dark_topic_upgrade_confirmation_required"

    # 4. HTTP endpoint without confirm_upgrade_dark -> 403 with exact error code
    with TestClient(app) as client:
        r_block = client.post(
            "/api/v1/dashboard/trash/transfer",
            headers=headers,
            json={
                "item_type": "entry",
                "item_id": dark_entry["entry_id"],
                "destination": "topic",
                "topic_doc_id": topic_doc_id,
                "include_dark": True,
            },
        )
        assert r_block.status_code == 403
        assert r_block.json()["error"]["code"] == "dark_topic_upgrade_confirmation_required"

        # Verify topic bucket was NOT locked dark
        with svc.db.read_conn() as conn:
            doc_row = conn.execute(
                "SELECT fixed_sensitivity FROM documents WHERE id = ?",
                (topic_doc_id,),
            ).fetchone()
            assert doc_row is not None
            assert doc_row["fixed_sensitivity"] != "dark"

        # 5. Retry with confirm_upgrade_dark=True -> succeeds
        r_ok = client.post(
            "/api/v1/dashboard/trash/transfer",
            headers=headers,
            json={
                "item_type": "entry",
                "item_id": dark_entry["entry_id"],
                "destination": "topic",
                "topic_doc_id": topic_doc_id,
                "include_dark": True,
                "confirm_upgrade_dark": True,
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["ok"] is True
        assert r_ok.json()["topic_doc_id"] == topic_doc_id


# ---------------------------------------------------------------------------
# P1-5: Postcards day_cutoff, cross-tz reminders calendar/day, /recall-hook exclude_recent_days=1
# ---------------------------------------------------------------------------


def test_p1_5_postcards_respect_day_cutoff(tmp_path: Path) -> None:
    svc, _ = _make_service(tmp_path, day_cutoff="04:00")
    # Write a postcard at 02:30 on 2026-12-21 -> belongs to business day 2026-12-20
    svc.postcard(
        action="write",
        channel="talk",
        content="凌晨两点半的熬夜明信片",
        now="2026-12-21T02:30:00+08:00",
    )

    orig_resolve_now = svc._resolve_now
    svc._resolve_now = lambda now=None: orig_resolve_now(
        "2026-12-21T03:00:00+08:00" if now in (None, "") else now
    )
    try:
        res = dashboard_list_postcards(svc, mode="date")
    finally:
        svc._resolve_now = orig_resolve_now

    assert res["today"] == "2026-12-20"
    assert res["active_date"] == "2026-12-20"
    assert len(res["postcards"]) == 1
    assert res["postcards"][0]["local_date"] == "2026-12-20"


def test_p1_5_cross_tz_reminder_calendar_and_day(tmp_path: Path) -> None:
    svc, _ = _make_service(tmp_path)
    rem_res = svc.remind(
        action="upsert",
        title="跨时区提醒",
        due_at="2026-05-02T06:00:00+08:00",
        now="2026-05-01T10:00:00+08:00",
    )
    rem_id = rem_res["reminder"]["id"]
    # Simulate legacy cross-tz UTC timestamp: 2026-05-01T22:00:00Z (= 2026-05-02 06:00+08:00 in Asia/Shanghai)
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE reminders SET due_at = '2026-05-01T22:00:00Z' WHERE id = ?",
            (rem_id,),
        )

    cal = dashboard_calendar(svc, year=2026, month=5, include_dark=False)
    assert "2026-05-02" in cal["days"]
    assert cal["days"]["2026-05-02"]["has_remind"] is True
    assert not cal["days"].get("2026-05-01", {}).get("has_remind", False)

    day_01 = dashboard_day(svc, diary_date="2026-05-01", include_dark=False)
    day_02 = dashboard_day(svc, diary_date="2026-05-02", include_dark=False)
    assert [r["id"] for r in day_01["reminders"]] == []
    assert [r["id"] for r in day_02["reminders"]] == [rem_id]


def test_p1_5_recall_hook_exclude_recent_days_one_excludes_only_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, token = _make_service(tmp_path)
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    now_str = "2026-12-10T18:00:00+08:00"
    orig_resolve_now = svc._resolve_now
    monkeypatch.setattr(
        svc,
        "_resolve_now",
        lambda now=None: orig_resolve_now(now_str if now in (None, "") else now),
    )
    monkeypatch.setattr(http_app_mod, "now_iso", lambda *_a, **_kw: now_str)

    e_yesterday = svc.ink(
        "diary",
        occurred_start="2026-12-09T20:00:00+08:00",
        segments=[{"content": "昨天的紫藤花茶特别香。", "sensitivity": "light"}],
    )["entry_id"]
    e_today = svc.ink(
        "diary",
        occurred_start="2026-12-10T11:00:00+08:00",
        segments=[{"content": "今天的紫藤花茶也很好喝。", "sensitivity": "light"}],
    )["entry_id"]

    with TestClient(app) as client:
        resp = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "紫藤花茶", "exclude_recent_days": 1, "limit": 3},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["cutoff_date"] == "2026-12-09"
        returned_ids = {r["entry_id"] for r in body["results"]}
        assert e_yesterday in returned_ids
        assert e_today not in returned_ids


# ---------------------------------------------------------------------------
# P1-6: /api/v1/dashboard/wake-preview does not pollute _last_wake_diary_state
# ---------------------------------------------------------------------------


def test_p1_6_wake_preview_does_not_overwrite_wake_state(tmp_path: Path) -> None:
    svc, token = _make_service(tmp_path, day_cutoff="04:00")
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    orig_resolve_now = svc._resolve_now
    clock = {"now": "2026-12-20T23:00:00+08:00"}
    svc._resolve_now = lambda now=None: orig_resolve_now(clock["now"] if now in (None, "") else now)

    try:
        with TestClient(app) as client:
            # 1. Real wake on 2026-12-20
            r_wake = client.post("/api/v1/wake", headers=headers, json={"mode": "day"})
            assert r_wake.status_code == 200
            prev_state = dict(svc._last_wake_diary_state)
            assert prev_state

            # 2. Cross day_cutoff into 2026-12-21 and call /api/v1/dashboard/wake-preview
            clock["now"] = "2026-12-21T05:00:00+08:00"
            r_prev = client.post(
                "/api/v1/dashboard/wake-preview",
                headers=headers,
                json={"mode": "day", "channel": "talk", "lazy_seal": False},
            )
            assert r_prev.status_code == 200
            assert "rendered_text" in r_prev.json()

            # _last_wake_diary_state MUST remain unchanged (still pointing to 2026-12-20)
            assert svc._last_wake_diary_state == prev_state
    finally:
        svc._resolve_now = orig_resolve_now


# ---------------------------------------------------------------------------
# P1-7: POST /api/v1/ink strips internal migration parameters
# ---------------------------------------------------------------------------


def test_p1_7_public_ink_ignores_internal_migration_params(tmp_path: Path) -> None:
    svc, token = _make_service(tmp_path)
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    orig_resolve_now = svc._resolve_now
    svc._resolve_now = lambda now=None: orig_resolve_now(
        "2026-12-25T15:00:00+08:00" if now in (None, "") else now
    )
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/ink",
                headers=headers,
                json={
                    "target_type": "diary",
                    "segments": [{"content": "验证公开接口不可伪造时钟与优先级", "sensitivity": "light"}],
                    "server_received_at": "2020-01-01T00:00:00+08:00",
                    "skip_conflict_check": True,
                    "job_priority": 10,
                },
            )
            assert resp.status_code == 200, resp.text
            data = resp.json()
            # Must use server clock (2026-12-25), NOT caller's 2020-01-01
            assert data["diary_date"] == "2026-12-25"
            with svc.db.read_conn() as conn:
                job_row = conn.execute(
                    "SELECT priority, payload_json FROM jobs WHERE job_type = 'derive_entry' ORDER BY id DESC LIMIT 1"
                ).fetchone()
                assert job_row is not None
                assert int(job_row["priority"]) == 1
                assert json.loads(job_row["payload_json"]).get("skip_conflict_check") is False
    finally:
        svc._resolve_now = orig_resolve_now


# ---------------------------------------------------------------------------
# Part III-4: Recall logs 14-day pure SQL stats & strict light/dark isolation
# ---------------------------------------------------------------------------


def test_part3_4_recall_logs_stats_and_dark_isolation(tmp_path: Path) -> None:
    svc, token = _make_service(tmp_path)
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    # Create one light diary part and one dark diary part
    light_res = svc.ink(
        "diary",
        occurred_start="2026-12-01T12:00:00+08:00",
        segments=[{"content": "明区高频浮现切片内容", "sensitivity": "light"}],
    )
    dark_res = svc.ink(
        "diary",
        occurred_start="2026-12-01T23:00:00+08:00",
        segments=[{"content": "暗区私密高频浮现切片内容", "sensitivity": "dark"}],
    )
    light_pid = light_res["part_ids"][0]
    dark_pid = dark_res["part_ids"][0]

    # Seed recall_logs: inside 14d (2026-12-20..2026-12-30) and outside 14d (2026-11-01)
    with svc.db.write_tx() as conn:
        rows = [
            # Light zero-hit queries (inside 14d)
            ("light", "缺失别名A", "缺失别名A", 0, 0, "skipped", 0, 0, "[]", "below_floor", 10, "2026-12-29T10:00:00+08:00"),
            ("light", "缺失别名A", "缺失别名A", 0, 0, "skipped", 0, 0, "[]", "below_floor", 12, "2026-12-30T10:00:00+08:00"),
            ("light", "   ", "", 0, 0, "skipped", 0, 0, "[]", "empty_query", 2, "2026-12-30T11:00:00+08:00"),
            # Old light zero-hit (>14d ago, must NOT count)
            ("light", "远古零命中", "远古零命中", 0, 0, "skipped", 0, 0, "[]", "below_floor", 10, "2026-11-01T10:00:00+08:00"),
            # Dark zero-hit query (must NOT leak to light mode)
            ("dark", "暗区秘密词", "暗区秘密词", 0, 0, "skipped", 0, 0, "[]", "below_floor", 10, "2026-12-30T22:00:00+08:00"),
            # Light surfaced part (3 times inside 14d)
            ("light", "聊明区", "聊明区", 2, 0, "skipped", 0, 1, json.dumps([light_pid]), None, 15, "2026-12-28T10:00:00+08:00"),
            ("light", "再聊明区", "再聊明区", 2, 0, "skipped", 0, 1, json.dumps([light_pid]), None, 15, "2026-12-29T10:00:00+08:00"),
            ("light", "三聊明区", "三聊明区", 2, 0, "skipped", 0, 1, json.dumps([light_pid]), None, 15, "2026-12-30T10:00:00+08:00"),
            # Dark surfaced part (2 times inside 14d, must NOT leak to light mode)
            ("dark", "聊暗区", "聊暗区", 2, 0, "skipped", 0, 1, json.dumps([dark_pid]), None, 15, "2026-12-29T23:00:00+08:00"),
            ("dark", "再聊暗区", "再聊暗区", 2, 0, "skipped", 0, 1, json.dumps([dark_pid]), None, 15, "2026-12-30T23:00:00+08:00"),
        ]
        conn.executemany(
            """
            INSERT INTO recall_logs (
                mode, query_preview, effective_query, candidate_count,
                gate_used, gate_status, pref_hits_count, selected_count,
                selected_part_ids_json, zero_reason, latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    orig_resolve_now = svc._resolve_now
    svc._resolve_now = lambda now=None: orig_resolve_now(
        "2026-12-30T23:50:00+08:00" if now in (None, "") else now
    )
    try:
        # 1. Day mode (include_dark=False): zero dark leakage!
        day_res = dashboard_recall_logs(svc, include_dark=False, dark_only=False)
        day_stats = day_res["stats"]
        assert day_stats["window_days"] == 14
        assert [q["query"] for q in day_stats["top_zero_hit_queries"]] == ["缺失别名A"]
        assert day_stats["top_zero_hit_queries"][0]["count"] == 2
        assert [p["part_id"] for p in day_stats["top_surfaced_parts"]] == [light_pid]
        assert day_stats["top_surfaced_parts"][0]["count"] == 3
        assert day_stats["top_surfaced_parts"][0]["sensitivity"] == "light"
        assert day_stats["top_surfaced_parts"][0]["allow_resurface"] is True

        # 2. Invalid scope (include_dark=False, dark_only=True): empty stats
        empty_res = dashboard_recall_logs(svc, include_dark=False, dark_only=True)
        assert empty_res["stats"] == {
            "window_days": 14,
            "top_zero_hit_queries": [],
            "top_surfaced_parts": [],
        }

        # 3. Dark-only mode (include_dark=True, dark_only=True): only dark
        dark_only_res = dashboard_recall_logs(svc, include_dark=True, dark_only=True)
        do_stats = dark_only_res["stats"]
        assert [q["query"] for q in do_stats["top_zero_hit_queries"]] == ["暗区秘密词"]
        assert [p["part_id"] for p in do_stats["top_surfaced_parts"]] == [dark_pid]
        assert do_stats["top_surfaced_parts"][0]["count"] == 2
        assert do_stats["top_surfaced_parts"][0]["sensitivity"] == "dark"

        # 4. Night full mode via HTTP (include_dark=True, dark_only=False): both visible
        with TestClient(app) as client:
            r_http = client.get(
                "/api/v1/dashboard/recall-logs",
                params={"include_dark": "true"},
                headers=headers,
            )
            assert r_http.status_code == 200
            http_stats = r_http.json()["stats"]
            assert {q["query"] for q in http_stats["top_zero_hit_queries"]} == {"缺失别名A", "暗区秘密词"}
            assert [p["part_id"] for p in http_stats["top_surfaced_parts"]] == [light_pid, dark_pid]
    finally:
        svc._resolve_now = orig_resolve_now
