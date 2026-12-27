"""Phase 2 Item 2 tests: progressive-disclosure linked_directory (<= 300 chars) on recall & /recall-hook.

Covers:
1. Bidirectional `topic_entry_links` resolution:
   - Diary hit -> linked light topic(s) + visible sibling diary entries
   - Topic hit -> visible linked diary entries (dates + entry IDs)
2. Backward compatibility: unlinked hits omit `linked_directory` and `/recall-hook` `context_text` has no `↳` line.
3. Strict light/dark & soft-delete isolation:
   - Light diary linked to dark topic: omitted under `include_dark=False`, shown under `include_dark=True`
   - Light topic linked to 1 light diary + 1 pure-dark diary: light mode leaks ZERO dark date/id/count
   - Soft-deleted topic or soft-deleted linked entry excluded
4. Strict `<= 300` char hard cap stress tests (28+ entries on 1 topic; 12+ long-titled topics on 1 diary; embedded newlines)
5. Batch query efficiency (no N+1 SQL queries)
6. `recall(mode="exact")`, `recall(mode="flashback")`, and `only_key=True` paths
7. `/recall-hook` HTTP integration (main hit + explicit past-date supplement + `mode="light"` vs `mode="dark"`)
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import _format_recall_hook_context, create_app
from rosemary.retrieval import DEFAULT_LINKED_DIRECTORY_MAX_CHARS, build_linked_topic_directories
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "phase2_topic_links.db",
    **cfg_overrides: Any,
) -> RosemaryService:
    defaults: dict[str, Any] = {
        "db_path": tmp_path / db_name,
        "user_tz": "Asia/Shanghai",
        "day_cutoff": "00:00",
        "backup_monitor_enabled": False,
        "recall_hook_gate_enabled": False,
    }
    defaults.update(cfg_overrides)
    cfg = RosemaryConfig(**defaults)
    return RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))


def _insert_link(
    svc: RosemaryService,
    topic_doc_id: str,
    entry_id: str,
    created_at: str = "2026-10-10T10:00:00+08:00",
) -> None:
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO topic_entry_links (topic_doc_id, entry_id, created_at)
            VALUES (?, ?, ?)
            """,
            (topic_doc_id, entry_id, created_at),
        )


def test_bidirectional_linked_directory_diary_and_topic_hits(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    topic = svc.ink(
        "topic",
        [{"content": "关西赏枫主题总结：京都岚山与奈良小鹿行程安排", "sensitivity": "light"}],
        target_id="topic:trip_kansai",
        title="日本秋游",
        summary_hint="关西赏枫行程",
        occurred_start="2026-10-05T12:00:00+08:00",
        server_received_at="2026-10-05T12:05:00+08:00",
        enqueue_summary=False,
    )
    e1 = svc.ink(
        "diary",
        [{"content": "今天去岚山坐了观光小火车，风很舒服", "sensitivity": "light"}],
        occurred_start="2026-10-01T15:00:00+08:00",
        server_received_at="2026-10-01T15:05:00+08:00",
        enqueue_summary=False,
    )
    e2 = svc.ink(
        "diary",
        [{"content": "在奈良公园喂梅花鹿还买了宇治抹茶冰淇淋", "sensitivity": "light"}],
        occurred_start="2026-10-03T16:00:00+08:00",
        server_received_at="2026-10-03T16:05:00+08:00",
        enqueue_summary=False,
    )

    _insert_link(svc, topic["doc_id"], e1["entry_id"], "2026-10-05T12:10:00+08:00")
    _insert_link(svc, topic["doc_id"], e2["entry_id"], "2026-10-05T12:11:00+08:00")

    # Case A: Diary hit -> linked topic slug/title + sibling linked diary entry
    r_diary = svc.recall("观光小火车", mode="hybrid", include_dark=False)
    assert r_diary["total"] == 1
    hit_diary = r_diary["results"][0]
    assert hit_diary["entry_id"] == e1["entry_id"]
    assert "linked_directory" in hit_diary
    d_dir = hit_diary["linked_directory"]
    assert len(d_dir) <= DEFAULT_LINKED_DIRECTORY_MAX_CHARS
    assert "\n" not in d_dir and "\r" not in d_dir
    assert "leaf" in d_dir
    assert "topic:trip_kansai" in d_dir
    assert "日本秋游" in d_dir
    assert e2["entry_id"] in d_dir
    assert "2026-10-03" in d_dir

    # Case B: Topic hit -> linked diary dates & entry IDs
    r_topic = svc.recall("主题总结", mode="hybrid", include_dark=False)
    assert r_topic["total"] == 1
    hit_topic = r_topic["results"][0]
    assert hit_topic["doc_id"] == topic["doc_id"]
    assert "linked_directory" in hit_topic
    t_dir = hit_topic["linked_directory"]
    assert len(t_dir) <= DEFAULT_LINKED_DIRECTORY_MAX_CHARS
    assert "\n" not in t_dir and "\r" not in t_dir
    assert "leaf" in t_dir
    assert "topic:trip_kansai" in t_dir
    assert e1["entry_id"] in t_dir and "2026-10-01" in t_dir
    assert e2["entry_id"] in t_dir and "2026-10-03" in t_dir


def test_unlinked_entry_omits_linked_directory_and_hook_has_no_arrow(tmp_path: Path) -> None:
    token = "unlinked-tok-1"
    svc = _make_service(tmp_path, auth_tokens=[token])

    past_day = (date.today() - timedelta(days=20)).isoformat()
    e_plain = svc.ink(
        "diary",
        [{"content": "周日窝在沙发上看老电影喝热可可", "sensitivity": "light"}],
        occurred_start=f"{past_day}T19:00:00+08:00",
        server_received_at=f"{past_day}T19:05:00+08:00",
        enqueue_summary=False,
    )

    res = svc.recall("老电影", mode="hybrid", include_dark=False)
    assert res["total"] == 1
    assert res["results"][0]["entry_id"] == e_plain["entry_id"]
    assert "linked_directory" not in res["results"][0]

    app = create_app(svc)
    with TestClient(app) as client:
        resp = client.post(
            "/recall-hook",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "老电影", "mode": "light", "limit": 2, "exclude_recent_days": 3},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        assert "linked_directory" not in body["results"][0]
        assert "↳" not in body["context_text"]


def test_strict_light_dark_and_soft_delete_isolation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # 1. Light diary linked to a DARK topic -> invisible when include_dark=False
    dark_topic = svc.ink(
        "topic",
        [{"content": "仅私密可见的秘密主题内容", "sensitivity": "dark"}],
        target_id="topic:secret_vault",
        title="绝密档案室",
        fixed_sensitivity="dark",
        occurred_start="2026-09-01T22:00:00+08:00",
        server_received_at="2026-09-01T22:05:00+08:00",
        enqueue_summary=False,
    )
    e_light_to_dark = svc.ink(
        "diary",
        [{"content": "买了蓝莓酸奶放在冰箱第二层", "sensitivity": "light"}],
        occurred_start="2026-09-02T10:00:00+08:00",
        server_received_at="2026-09-02T10:05:00+08:00",
        enqueue_summary=False,
    )
    _insert_link(svc, dark_topic["doc_id"], e_light_to_dark["entry_id"])

    r_light = svc.recall("蓝莓酸奶", mode="hybrid", include_dark=False)
    assert r_light["total"] == 1
    assert "linked_directory" not in r_light["results"][0]

    r_dark = svc.recall("蓝莓酸奶", mode="hybrid", include_dark=True)
    assert r_dark["total"] == 1
    assert "linked_directory" in r_dark["results"][0]
    assert "topic:secret_vault" in r_dark["results"][0]["linked_directory"]
    assert "绝密档案室" in r_dark["results"][0]["linked_directory"]

    # 2. Light topic linked to 1 light diary + 1 pure-dark diary
    light_topic = svc.ink(
        "topic",
        [{"content": "日常咖啡馆打卡笔记合集", "sensitivity": "light"}],
        target_id="topic:cafe_log",
        title="咖啡打卡",
        occurred_start="2026-09-10T10:00:00+08:00",
        server_received_at="2026-09-10T10:05:00+08:00",
        enqueue_summary=False,
    )
    e_cafe_light = svc.ink(
        "diary",
        [{"content": "手冲耶加雪菲花香很明显", "sensitivity": "light"}],
        occurred_start="2026-09-11T14:00:00+08:00",
        server_received_at="2026-09-11T14:05:00+08:00",
        enqueue_summary=False,
    )
    e_cafe_dark = svc.ink(
        "diary",
        [{"content": "私密夜聊不对外公开的心事", "sensitivity": "dark"}],
        occurred_start="2026-09-12T23:30:00+08:00",
        server_received_at="2026-09-12T23:35:00+08:00",
        enqueue_summary=False,
    )
    _insert_link(svc, light_topic["doc_id"], e_cafe_light["entry_id"])
    _insert_link(svc, light_topic["doc_id"], e_cafe_dark["entry_id"])

    # Topic hit under include_dark=False: ONLY light diary appears; ZERO dark entry_id / date / count leak
    r_topic_light = svc.recall("打卡笔记合集", mode="hybrid", include_dark=False)
    assert r_topic_light["total"] == 1
    t_dir_light = r_topic_light["results"][0]["linked_directory"]
    assert e_cafe_light["entry_id"] in t_dir_light
    assert "2026-09-11" in t_dir_light
    assert e_cafe_dark["entry_id"] not in t_dir_light
    assert "2026-09-12" not in t_dir_light
    assert "共2条" not in t_dir_light

    # Diary hit under include_dark=False: linked light topic shown, dark sibling NOT leaked
    r_diary_light = svc.recall("耶加雪菲", mode="hybrid", include_dark=False)
    assert r_diary_light["total"] == 1
    d_dir_light = r_diary_light["results"][0]["linked_directory"]
    assert "topic:cafe_log" in d_dir_light
    assert e_cafe_dark["entry_id"] not in d_dir_light
    assert "2026-09-12" not in d_dir_light

    # Topic hit under include_dark=True: BOTH light and dark diaries appear
    r_topic_dark = svc.recall("打卡笔记合集", mode="hybrid", include_dark=True)
    assert r_topic_dark["total"] == 1
    t_dir_dark = r_topic_dark["results"][0]["linked_directory"]
    assert e_cafe_light["entry_id"] in t_dir_dark
    assert e_cafe_dark["entry_id"] in t_dir_dark
    assert "2026-09-12" in t_dir_dark

    # 3. Light topic linked ONLY to pure-dark diary -> omitted under include_dark=False
    dark_only_links_topic = svc.ink(
        "topic",
        [{"content": "雨天散步路线整理文档", "sensitivity": "light"}],
        target_id="topic:rain_walk",
        title="雨天散步",
        occurred_start="2026-09-15T10:00:00+08:00",
        server_received_at="2026-09-15T10:05:00+08:00",
        enqueue_summary=False,
    )
    _insert_link(svc, dark_only_links_topic["doc_id"], e_cafe_dark["entry_id"])
    r_rain_light = svc.recall("雨天散步路线", mode="hybrid", include_dark=False)
    assert r_rain_light["total"] == 1
    assert "linked_directory" not in r_rain_light["results"][0]

    r_rain_dark = svc.recall("雨天散步路线", mode="hybrid", include_dark=True)
    assert r_rain_dark["total"] == 1
    assert e_cafe_dark["entry_id"] in r_rain_dark["results"][0]["linked_directory"]

    # 4. Soft-deleted linked entry & soft-deleted linked topic are excluded
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entries SET deleted_at = '2026-09-20T00:00:00+08:00' WHERE id = ?",
            (e_cafe_light["entry_id"],),
        )
    r_after_del_entry = svc.recall("打卡笔记合集", mode="hybrid", include_dark=False)
    assert r_after_del_entry["total"] == 1
    # Only remaining linked entry is pure-dark, so light mode omits linked_directory completely
    assert "linked_directory" not in r_after_del_entry["results"][0]

    # Soft-delete the dark topic and verify even include_dark=True omits it
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE documents SET deleted_at = '2026-09-21T00:00:00+08:00' WHERE id = ?",
            (dark_topic["doc_id"],),
        )
    r_after_del_topic = svc.recall("蓝莓酸奶", mode="hybrid", include_dark=True)
    assert r_after_del_topic["total"] == 1
    assert "linked_directory" not in r_after_del_topic["results"][0]


def test_strict_300_char_cap_stress_many_entries_and_many_topics(tmp_path: Path) -> None:
    token = "stress-tok-300"
    svc = _make_service(tmp_path, auth_tokens=[token])

    past_base = date.today() - timedelta(days=60)
    big_topic = svc.ink(
        "topic",
        [{"content": "超长主题压力测试锚点：二十八篇日记全部归档于此", "sensitivity": "light"}],
        target_id="topic:mega_chronicle_bucket",
        title="这是一段非常非常长的主题标题\n带有换行符和很多说明文字用来测试严格三百字截断上限",
        summary_hint="超长摘要提示\r\n带换行",
        occurred_start=f"{past_base.isoformat()}T09:00:00+08:00",
        server_received_at=f"{past_base.isoformat()}T09:05:00+08:00",
        enqueue_summary=False,
    )

    diary_eids: list[str] = []
    for idx in range(28):
        d = (past_base + timedelta(days=idx + 1)).isoformat()
        res = svc.ink(
            "diary",
            [{"content": f"第{idx + 1}天旅行日志记录：海风吹拂礁石", "sensitivity": "light"}],
            occurred_start=f"{d}T12:00:00+08:00",
            server_received_at=f"{d}T12:05:00+08:00",
            enqueue_summary=False,
        )
        diary_eids.append(res["entry_id"])
        _insert_link(svc, big_topic["doc_id"], res["entry_id"], f"{d}T12:10:00+08:00")

    # Stress A: Topic hit with 28 linked diary entries -> strict <= 300 chars, no newlines, graceful count suffix
    r_big_topic = svc.recall("二十八篇日记全部归档", mode="hybrid", include_dark=False)
    assert r_big_topic["total"] == 1
    t_dir = r_big_topic["results"][0]["linked_directory"]
    assert len(t_dir) <= 300
    assert "\n" not in t_dir and "\r" not in t_dir
    assert "共28条" in t_dir

    # Also verify /recall-hook enforces <= 300 on the same stress hit
    app = create_app(svc)
    with TestClient(app) as client:
        resp = client.post(
            "/recall-hook",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "二十八篇日记全部归档", "mode": "light", "limit": 2, "exclude_recent_days": 3},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        hook_dir = body["results"][0]["linked_directory"]
        assert len(hook_dir) <= 300
        assert "\n" not in hook_dir and "\r" not in hook_dir
        assert f"   ↳ {hook_dir}" in body["context_text"]

    # Stress B: Single diary linked to 12 long-titled topics (each with siblings) -> strict <= 300 chars
    hub_diary = svc.ink(
        "diary",
        [{"content": "星际灯塔枢纽日记：独一无二的多重关联验证记录", "sensitivity": "light"}],
        occurred_start=f"{(past_base + timedelta(days=30)).isoformat()}T18:00:00+08:00",
        server_received_at=f"{(past_base + timedelta(days=30)).isoformat()}T18:05:00+08:00",
        enqueue_summary=False,
    )
    for t_idx in range(12):
        t_res = svc.ink(
            "topic",
            [{"content": f"多重主题内容编号{t_idx}", "sensitivity": "light"}],
            target_id=f"topic:multi_long_slug_{t_idx:02d}",
            title=f"很长的多主题名称第{t_idx + 1}号专题研究记录",
            occurred_start=f"{past_base.isoformat()}T10:{t_idx:02d}:00+08:00",
            server_received_at=f"{past_base.isoformat()}T10:{t_idx:02d}:05+08:00",
            enqueue_summary=False,
        )
        _insert_link(svc, t_res["doc_id"], hub_diary["entry_id"], f"2026-10-01T00:{t_idx:02d}:00+08:00")
        _insert_link(svc, t_res["doc_id"], diary_eids[t_idx], f"2026-10-01T01:{t_idx:02d}:00+08:00")

    r_hub = svc.recall("星际灯塔", mode="hybrid", include_dark=False)
    assert r_hub["total"] == 1
    hub_dir = r_hub["results"][0]["linked_directory"]
    assert len(hub_dir) <= 300
    assert "\n" not in hub_dir and "\r" not in hub_dir
    assert "共12个主题" in hub_dir

    # Edge case: defensive clamp inside _format_recall_hook_context and tiny max_chars
    oversized_hit = {
        "occurred_display": "2026-09-01T10:00:00+08:00 (Asia/Shanghai)",
        "doc_slug": "diary:2026-09-01",
        "entry_id": "e_test",
        "content": "测试正文",
        "created_at": "2026-09-01T10:05:00+08:00",
        "linked_directory": "甲" * 400 + "\n换行",
    }
    ctx = _format_recall_hook_context([oversized_hit])
    arrow_lines = [line for line in ctx.splitlines() if line.startswith("   ↳ ")]
    assert len(arrow_lines) == 1
    assert len(arrow_lines[0].removeprefix("   ↳ ")) <= 300

    with svc.db.read_conn() as conn:
        tiny = build_linked_topic_directories(conn, r_hub["results"], include_dark=False, max_chars=20)
        pid = r_hub["results"][0]["part_id"]
        assert pid in tiny and len(tiny[pid]) <= 20


def test_recall_exact_flashback_only_key_and_batch_query_count(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    past_day = (date.today() - timedelta(days=30)).isoformat()
    topic = svc.ink(
        "topic",
        [{"content": "摄影器材与胶片色彩主题记录", "sensitivity": "light"}],
        target_id="topic:film_camera",
        title="胶片摄影",
        occurred_start=f"{past_day}T09:00:00+08:00",
        server_received_at=f"{past_day}T09:05:00+08:00",
        enqueue_summary=False,
    )

    e_key = svc.ink(
        "diary",
        [{"content": "买了富士胶卷拍下黄昏时的旧码头", "sensitivity": "light", "keep_longer": True}],
        occurred_start=f"{past_day}T17:00:00+08:00",
        server_received_at=f"{past_day}T17:05:00+08:00",
        enqueue_summary=False,
    )
    e_sib = svc.ink(
        "diary",
        [{"content": "把底片送去冲洗店扫描成电子版", "sensitivity": "light"}],
        occurred_start=f"{(date.today() - timedelta(days=29)).isoformat()}T11:00:00+08:00",
        server_received_at=f"{(date.today() - timedelta(days=29)).isoformat()}T11:05:00+08:00",
        enqueue_summary=False,
    )
    _insert_link(svc, topic["doc_id"], e_key["entry_id"])
    _insert_link(svc, topic["doc_id"], e_sib["entry_id"])

    # mode="exact"
    r_exact = svc.recall("富士胶卷", mode="exact", include_dark=False)
    assert r_exact["total"] == 1
    assert "topic:film_camera" in r_exact["results"][0]["linked_directory"]
    assert e_sib["entry_id"] in r_exact["results"][0]["linked_directory"]

    # mode="flashback"
    r_fb = svc.recall(mode="flashback", include_dark=False, limit=5, flashback_seed=42, exclude_recent_days=7)
    assert r_fb["total"] >= 1
    for hit in r_fb["results"]:
        assert "linked_directory" in hit
        assert "topic:film_camera" in hit["linked_directory"]
        assert len(hit["linked_directory"]) <= 300

    # empty query + only_key=True
    r_key = svc.recall(query=None, only_key=True, include_dark=False, limit=5)
    assert r_key["total"] == 1
    assert r_key["results"][0]["entry_id"] == e_key["entry_id"]
    assert "topic:film_camera" in r_key["results"][0]["linked_directory"]

    # Batch query count verification (NO N+1): create 8 linked hits and verify <= 2 SQL queries
    extra_hits: list[dict[str, Any]] = []
    for i in range(8):
        d = (date.today() - timedelta(days=40 + i)).isoformat()
        e_extra = svc.ink(
            "diary",
            [{"content": f"胶片批量测试记录第{i}条", "sensitivity": "light"}],
            occurred_start=f"{d}T10:00:00+08:00",
            server_received_at=f"{d}T10:05:00+08:00",
            enqueue_summary=False,
        )
        _insert_link(svc, topic["doc_id"], e_extra["entry_id"])
        extra_hits.append(
            {
                "part_id": f"p_fake_{i}",
                "entry_id": e_extra["entry_id"],
                "doc_id": e_extra["doc_id"],
                "doc_type": "diary",
            }
        )

    executed_sql: list[str] = []
    with svc.db.read_conn() as conn:
        conn.set_trace_callback(executed_sql.append)
        try:
            dirs = build_linked_topic_directories(conn, extra_hits, include_dark=False)
        finally:
            conn.set_trace_callback(None)
    assert len(dirs) == 8
    assert len(executed_sql) <= 2


def test_recall_hook_main_hit_date_hint_supplement_and_dark_isolation(tmp_path: Path) -> None:
    token = "hook-link-tok-99"
    svc = _make_service(tmp_path, auth_tokens=[token])

    # Choose two past dates well outside exclude_recent_days=3
    main_day = (date.today() - timedelta(days=25)).isoformat()
    hint_date_obj = date.today() - timedelta(days=40)
    hint_day = hint_date_obj.isoformat()

    light_topic = svc.ink(
        "topic",
        [{"content": "周末烘焙与甜点实验总目录", "sensitivity": "light"}],
        target_id="topic:baking_notes",
        title="烘焙笔记",
        occurred_start=f"{main_day}T09:00:00+08:00",
        server_received_at=f"{main_day}T09:05:00+08:00",
        enqueue_summary=False,
    )
    dark_topic = svc.ink(
        "topic",
        [{"content": "私密夜宵清单仅暗面可见", "sensitivity": "dark"}],
        target_id="topic:midnight_secret",
        title="深夜密语",
        fixed_sensitivity="dark",
        occurred_start=f"{main_day}T23:00:00+08:00",
        server_received_at=f"{main_day}T23:05:00+08:00",
        enqueue_summary=False,
    )

    e_main = svc.ink(
        "diary",
        [{"content": "成功烤出焦糖巴斯克芝士蛋糕，表皮焦香", "sensitivity": "light"}],
        occurred_start=f"{main_day}T15:00:00+08:00",
        server_received_at=f"{main_day}T15:05:00+08:00",
        enqueue_summary=False,
    )
    e_hint = svc.ink(
        "diary",
        [{"content": "去海滨栈道散步看日落吹晚风", "sensitivity": "light"}],
        occurred_start=f"{hint_day}T18:00:00+08:00",
        server_received_at=f"{hint_day}T18:05:00+08:00",
        enqueue_summary=False,
    )

    # Link both diaries to light_topic, and also link e_main to dark_topic
    _insert_link(svc, light_topic["doc_id"], e_main["entry_id"], f"{main_day}T15:10:00+08:00")
    _insert_link(svc, light_topic["doc_id"], e_hint["entry_id"], f"{main_day}T15:11:00+08:00")
    _insert_link(svc, dark_topic["doc_id"], e_main["entry_id"], f"{main_day}T23:10:00+08:00")

    app = create_app(svc)
    with TestClient(app) as client:
        # Query hits e_main via lexical match AND triggers explicit past-date supplement for hint_day
        query_text = f"{hint_day} 那天怎么样了，对了上次烤的巴斯克芝士蛋糕真香"
        resp_light = client.post(
            "/recall-hook",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": query_text, "mode": "light", "limit": 2, "exclude_recent_days": 3},
        )
        assert resp_light.status_code == 200
        body_light = resp_light.json()
        assert body_light["date_hint"] == hint_day
        assert body_light["total"] == 2

        by_eid_light = {h["entry_id"]: h for h in body_light["results"]}
        assert e_main["entry_id"] in by_eid_light
        assert e_hint["entry_id"] in by_eid_light

        # Main hit carries light topic directory and MUST NOT leak dark_topic
        main_dir_light = by_eid_light[e_main["entry_id"]]["linked_directory"]
        assert len(main_dir_light) <= 300
        assert "topic:baking_notes" in main_dir_light
        assert e_hint["entry_id"] in main_dir_light
        assert "topic:midnight_secret" not in main_dir_light
        assert "深夜密语" not in main_dir_light

        # Date-hint supplement hit also carries linked_directory
        hint_dir_light = by_eid_light[e_hint["entry_id"]]["linked_directory"]
        assert len(hint_dir_light) <= 300
        assert "topic:baking_notes" in hint_dir_light
        assert e_main["entry_id"] in hint_dir_light

        # Both hits render their `   ↳ ...` sub-lines in context_text without dark leakage
        ctx_light = body_light["context_text"]
        assert f"   ↳ {main_dir_light}" in ctx_light
        assert f"   ↳ {hint_dir_light}" in ctx_light
        assert "topic:midnight_secret" not in ctx_light
        assert "深夜密语" not in ctx_light

        # Now mode="dark": e_main's linked_directory reveals dark_topic as well
        resp_dark = client.post(
            "/recall-hook",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "巴斯克芝士蛋糕", "mode": "dark", "limit": 2, "exclude_recent_days": 3},
        )
        assert resp_dark.status_code == 200
        body_dark = resp_dark.json()
        assert body_dark["total"] >= 1
        main_hit_dark = next(h for h in body_dark["results"] if h["entry_id"] == e_main["entry_id"])
        assert "topic:midnight_secret" in main_hit_dark["linked_directory"]
        assert "深夜密语" in main_hit_dark["linked_directory"]
        assert "topic:baking_notes" in main_hit_dark["linked_directory"]
        assert f"   ↳ {main_hit_dark['linked_directory']}" in body_dark["context_text"]
