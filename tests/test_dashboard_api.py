"""Comprehensive tests for Rosemary Web Dashboard backend API, Schema v5->v6, and isolation."""

from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.db import CURRENT_SCHEMA_VERSION, Database
from rosemary.http_app import create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_secret_token_2026_abcdefghijklmnopqrstuvwxyz"


def _make_client(tmp_path: Path, **config_overrides) -> tuple[RosemaryService, TestClient]:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[AUTH_TOKEN],
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
        **config_overrides,
    )
    svc = RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))
    app = create_app(svc, enable_embedded_worker=False)
    return svc, TestClient(app)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AUTH_TOKEN}"}


# ---------------------------------------------------------------------------
# 1. Schema v5 -> v6 Migration & Static Hosting / Auth / MCP Invariants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schema_v5_to_v6_migration_and_mcp_invariants(tmp_path: Path) -> None:
    assert CURRENT_SCHEMA_VERSION == 6

    db_path = tmp_path / "v5_upgrade.db"
    db1 = Database(db_path, user_tz="Asia/Shanghai")
    db1.init_db()

    # Simulate a genuine v5 database by dropping topic_entry_links and setting user_version = 5
    raw = sqlite3.connect(str(db_path))
    raw.executescript(
        """
        DROP TABLE IF EXISTS topic_entry_links;
        PRAGMA user_version = 5;
        """
    )
    raw.commit()
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 5
    raw.close()

    # Re-initialize -> v5 -> v6 smooth migration
    db2 = Database(db_path, user_tz="Asia/Shanghai")
    db2.init_db()
    # Idempotent second run
    db2.init_db()

    with db2.read_conn() as conn:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 6
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'topic_entry_links'"
        ).fetchone()
        assert tbl is not None
        idx_names = {
            str(r["name"])
            for r in conn.execute("PRAGMA index_list(topic_entry_links)").fetchall()
        }
        assert "idx_topic_entry_links_entry" in idx_names
        assert "idx_topic_entry_links_topic" in idx_names

    # Verify MCP still exposes strictly 8 tools and never purge
    svc = RosemaryService(
        RosemaryConfig(db_path=db_path, auth_tokens=[AUTH_TOKEN]),
        tokenizer=ChineseTokenizer(isolated=True),
    )
    mcp = create_mcp_server(svc)
    tools = await mcp.list_tools()
    assert len(tools) == 8
    assert {t.name for t in tools} == set(MCP_TOOL_NAMES)
    assert "purge" not in {t.name for t in tools}


def test_static_hosting_and_auth_and_meta(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path)

    # Public static routes require NO auth
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "text/html" in r_root.headers["content-type"]
    assert r_root.headers.get("cache-control") == "no-cache"

    r_dash = client.get("/dashboard")
    assert r_dash.status_code == 200
    assert r_dash.headers.get("cache-control") == "no-cache"

    r_sprig = client.get("/dashboard/assets/rosemary-sprig.png")
    assert r_sprig.status_code == 200
    assert r_sprig.content.startswith(b"\x89PNG")

    r_icon = client.get("/dashboard/assets/rosemary-icon.png")
    assert r_icon.status_code == 200
    assert r_icon.content.startswith(b"\x89PNG")

    # Traversal / missing asset rejected with 404
    assert client.get("/dashboard/assets/nonexistent.png").status_code == 404
    assert client.get("/dashboard/assets/..%2Fdashboard.html").status_code == 404

    # Data API requires auth
    assert client.get("/api/v1/dashboard/meta").status_code == 401
    assert client.get("/api/v1/dashboard/meta", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Bearer token succeeds
    r_meta = client.get("/api/v1/dashboard/meta", headers=_auth_headers())
    assert r_meta.status_code == 200
    data = r_meta.json()
    assert data["ok"] is True
    assert data["user_tz"] == "Asia/Shanghai"
    assert data["day_cutoff"] == "00:00"
    assert "models" in data and "backup" in data and "trash_summary" in data

    # Query token also succeeds
    r_q = client.get(f"/api/v1/dashboard/meta?token={AUTH_TOKEN}")
    assert r_q.status_code == 200
    assert r_q.json()["ok"] is True


# ---------------------------------------------------------------------------
# 2. Calendar, Sealed Weeks & Chronicle Isolation
# ---------------------------------------------------------------------------


def test_calendar_weeks_and_chronicle_isolation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Light day (starred)
    svc.ink(
        target_type="diary",
        occurred_start="2026-12-08T10:00:00+08:00",
        segments=[{"content": "明区里程碑：完成 Rosemary 架构设计", "sensitivity": "light", "keep_longer": True}],
        server_received_at="2026-12-08T10:00:00+08:00",
    )
    # Dark-only day (starred)
    svc.ink(
        target_type="diary",
        occurred_start="2026-12-09T23:00:00+08:00",
        segments=[{"content": "暗区私密里程碑：深夜秘密约定", "sensitivity": "dark", "keep_longer": True}],
        server_received_at="2026-12-09T23:00:00+08:00",
    )
    # Mixed day
    svc.ink(
        target_type="diary",
        occurred_start="2026-12-10T15:00:00+08:00",
        segments=[
            {"content": "下午去咖啡馆写代码", "sensitivity": "light"},
            {"content": "晚上聊了私密心事", "sensitivity": "dark"},
        ],
        server_received_at="2026-12-10T15:00:00+08:00",
    )
    # Dark-only month (2026-11)
    svc.ink(
        target_type="diary",
        occurred_start="2026-11-15T22:00:00+08:00",
        segments=[{"content": "十一月纯暗区记录", "sensitivity": "dark"}],
        server_received_at="2026-11-15T22:00:00+08:00",
    )
    # Pending reminders (light + dark)
    svc.remind(action="upsert", title="明区体检提醒", due_at="2026-12-12T09:00:00+08:00", sensitivity="light")
    svc.remind(action="upsert", title="暗区私密提醒", due_at="2026-12-13T21:00:00+08:00", sensitivity="dark")

    # Seed sealed week summaries (2026-W50: Mon 2026-12-07 .. Sun 2026-12-13)
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO summaries (granularity, period_key, track, fine_text, coarse_text, key_points_json, status, entry_count, updated_at)
            VALUES
                ('week', '2026-W50', 'light', '明区周详版', '明区周报摘要', '["明区要点A"]', 'sealed', 2, '2026-12-14T00:00:00+08:00'),
                ('week', '2026-W50', 'full',  '完整周详版含暗区', '完整周报含秘密', '["明区要点A", "暗区秘密要点B"]', 'sealed', 3, '2026-12-14T00:00:00+08:00')
            """
        )

    # Validation
    assert client.get("/api/v1/dashboard/calendar?year=2026&month=13", headers=_auth_headers()).status_code == 400

    # Light mode: zero dark leakage!
    r_light = client.get("/api/v1/dashboard/calendar?year=2026&month=12&include_dark=false", headers=_auth_headers())
    assert r_light.status_code == 200
    cal_l = r_light.json()
    assert cal_l["months_with_data"] == ["2026-12"]  # 2026-11 dark-only month hidden!
    assert "2026-12-08" in cal_l["days"]
    assert "2026-12-09" not in cal_l["days"]  # dark-only day hidden!
    assert "2026-12-10" in cal_l["days"]
    assert cal_l["days"]["2026-12-10"]["has_dark"] is False
    assert cal_l["days"]["2026-12-10"]["part_count"] == 1
    assert "2026-12-12" in cal_l["days"] and cal_l["days"]["2026-12-12"]["has_remind"] is True
    assert "2026-12-13" not in cal_l["days"]  # dark reminder hidden!

    wk_l = cal_l["weeks"]["2026-12-07"]
    assert wk_l["light_text"] == "明区周报摘要"
    assert wk_l["full_text"] is None
    assert wk_l["key_points"] == ["明区要点A"]
    assert "暗区秘密要点B" not in json.dumps(cal_l, ensure_ascii=False)

    # Full mode (include_dark=true)
    r_full = client.get("/api/v1/dashboard/calendar?year=2026&month=12&include_dark=true", headers=_auth_headers())
    cal_f = r_full.json()
    assert cal_f["months_with_data"] == ["2026-11", "2026-12"]
    assert "2026-12-09" in cal_f["days"] and cal_f["days"]["2026-12-09"]["has_dark"] is True
    assert cal_f["days"]["2026-12-10"]["has_dark"] is True
    assert cal_f["days"]["2026-12-10"]["part_count"] == 2
    assert "2026-12-13" in cal_f["days"]
    assert cal_f["weeks"]["2026-12-07"]["full_text"] == "完整周报含秘密"
    assert "暗区秘密要点B" in cal_f["weeks"]["2026-12-07"]["key_points"]

    # dark_only=true with include_dark=true
    r_do = client.get(
        "/api/v1/dashboard/calendar?year=2026&month=12&include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    cal_do = r_do.json()
    assert "2026-12-08" not in cal_do["days"]
    assert "2026-12-09" in cal_do["days"]
    assert "2026-12-10" in cal_do["days"] and cal_do["days"]["2026-12-10"]["part_count"] == 1
    assert "2026-12-12" not in cal_do["days"]
    assert "2026-12-13" in cal_do["days"]

    # dark_only=true with include_dark=false -> strictly empty
    r_leak = client.get(
        "/api/v1/dashboard/calendar?year=2026&month=12&include_dark=false&dark_only=true",
        headers=_auth_headers(),
    )
    assert r_leak.json()["days"] == {}
    assert r_leak.json()["months_with_data"] == []

    # Chronicle (keep_longer=1)
    r_chr_l = client.get("/api/v1/dashboard/chronicle?days=3650&include_dark=false", headers=_auth_headers())
    chr_l = r_chr_l.json()
    assert chr_l["total"] == 1
    assert "明区里程碑" in chr_l["items"][0]["text"]

    r_chr_f = client.get("/api/v1/dashboard/chronicle?days=3650&include_dark=true", headers=_auth_headers())
    assert r_chr_f.json()["total"] == 2

    r_chr_d = client.get(
        "/api/v1/dashboard/chronicle?days=3650&include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    chr_d = r_chr_d.json()
    assert chr_d["total"] == 1
    assert "暗区私密里程碑" in chr_d["items"][0]["text"]


# ---------------------------------------------------------------------------
# 3. Day Detail, Closing Mood & Bidirectional topic_entry_links
# ---------------------------------------------------------------------------


def test_day_detail_and_bidirectional_topic_entry_links(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    e_mixed = svc.ink(
        target_type="diary",
        occurred_start="2026-12-20T14:00:00+08:00",
        segments=[
            {"content": "讨论了 SQLite 索引优化", "sensitivity": "light"},
            {"content": "深夜私密吐露", "sensitivity": "dark"},
        ],
    )
    e_dark_day = svc.ink(
        target_type="diary",
        occurred_start="2026-12-21T23:00:00+08:00",
        segments=[{"content": "纯暗区日记内容", "sensitivity": "dark"}],
    )
    t_light = svc.ink(
        target_type="topic",
        target_id="topic:sqlite-tuning",
        title="SQLite 调优笔记",
        category="code",
        segments=[{"content": "WAL 模式下读不阻塞写", "sensitivity": "light"}],
    )
    t_dark = svc.ink(
        target_type="topic",
        target_id="topic:night-secret",
        title="深夜秘密盒",
        category="personal",
        fixed_sensitivity="dark",
        segments=[{"content": "秘密主题内容", "sensitivity": "dark"}],
    )
    svc.remind(action="upsert", title="明区复盘", due_at="2026-12-20T18:00:00+08:00", sensitivity="light")
    svc.remind(action="upsert", title="暗区约定", due_at="2026-12-20T23:00:00+08:00", sensitivity="dark")

    # Seed day summaries with closing mood line
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO summaries (granularity, period_key, track, fine_text, coarse_text, key_points_json, status, entry_count, updated_at)
            VALUES
                ('day', '2026-12-20', 'light', '今天优化了索引。\n收尾心境：踏实又期待明天', '优化索引', '["SQLite 优化"]', 'sealed', 1, '2026-12-21T00:00:00+08:00'),
                ('day', '2026-12-20', 'full',  '优化索引并聊了心事。\n收尾心境：亲密安心', '优化与心事', '["SQLite 优化", "暗区吐露"]', 'sealed', 1, '2026-12-21T00:00:00+08:00')
            """
        )

    # Link entry to light bucket
    r_l1 = client.post(
        "/api/v1/dashboard/links",
        json={"topic_doc_id": t_light["doc_id"], "entry_id": e_mixed["entry_id"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_l1.status_code == 200
    assert r_l1.json()["created"] is True

    # Idempotent re-link -> created=False
    r_l1_dup = client.post(
        "/api/v1/dashboard/links",
        json={"topic_doc_id": t_light["doc_id"], "entry_id": e_mixed["entry_id"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_l1_dup.status_code == 200
    assert r_l1_dup.json()["created"] is False

    # Link to dark bucket rejected 404 in light mode, succeeds in dark mode
    r_l_dark_denied = client.post(
        "/api/v1/dashboard/links",
        json={"topic_doc_id": t_dark["doc_id"], "entry_id": e_mixed["entry_id"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_l_dark_denied.status_code == 404

    r_l_dark_ok = client.post(
        "/api/v1/dashboard/links",
        json={"topic_doc_id": t_dark["doc_id"], "entry_id": e_mixed["entry_id"], "include_dark": True},
        headers=_auth_headers(),
    )
    assert r_l_dark_ok.status_code == 200 and r_l_dark_ok.json()["created"] is True

    # Link dark-only day to light bucket (requires include_dark=True)
    r_l_dd = client.post(
        "/api/v1/dashboard/links",
        json={"topic_doc_id": t_light["doc_id"], "entry_id": e_dark_day["entry_id"], "include_dark": True},
        headers=_auth_headers(),
    )
    assert r_l_dd.status_code == 200

    # Day detail in light mode: hides dark segment, hides dark bucket, hides dark reminder, uses light track
    r_day_l = client.get("/api/v1/dashboard/day/2026-12-20?include_dark=false", headers=_auth_headers())
    assert r_day_l.status_code == 200
    day_l = r_day_l.json()
    assert day_l["summary"]["track"] == "light"
    assert day_l["summary"]["closing_mood"] == "踏实又期待明天"
    assert len(day_l["entries"]) == 1
    assert day_l["entries"][0]["has_dark"] is False
    assert len(day_l["entries"][0]["parts"]) == 1
    assert [b["doc_id"] for b in day_l["linked_buckets"]] == [t_light["doc_id"]]
    assert [r["title"] for r in day_l["reminders"]] == ["明区复盘"]

    # Dark-only day returns doc=None in light mode
    r_dd_l = client.get("/api/v1/dashboard/day/2026-12-21?include_dark=false", headers=_auth_headers())
    assert r_dd_l.status_code == 200
    assert r_dd_l.json()["doc"] is None
    assert r_dd_l.json()["entries"] == []

    # Full mode sees both buckets, both segments, full summary
    r_day_f = client.get("/api/v1/dashboard/day/2026-12-20?include_dark=true", headers=_auth_headers())
    day_f = r_day_f.json()
    assert day_f["summary"]["track"] == "full"
    assert day_f["summary"]["closing_mood"] == "亲密安心"
    assert len(day_f["entries"][0]["parts"]) == 2
    assert {b["doc_id"] for b in day_f["linked_buckets"]} == {t_light["doc_id"], t_dark["doc_id"]}
    assert len(day_f["reminders"]) == 2

    # Bucket detail linked_days hides dark-only day in light mode!
    r_bk_l = client.get(
        f"/api/v1/dashboard/buckets/{t_light['doc_id']}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_bk_l.status_code == 200
    assert [ld["diary_date"] for ld in r_bk_l.json()["linked_days"]] == ["2026-12-20"]

    r_bk_f = client.get(
        f"/api/v1/dashboard/buckets/{t_light['doc_id']}?include_dark=true",
        headers=_auth_headers(),
    )
    assert {ld["diary_date"] for ld in r_bk_f.json()["linked_days"]} == {"2026-12-20", "2026-12-21"}

    # Unlink via DELETE /links
    r_del = client.request(
        "DELETE",
        "/api/v1/dashboard/links",
        json={"topic_doc_id": t_light["doc_id"], "entry_id": e_mixed["entry_id"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_del.status_code == 200 and r_del.json()["removed"] is True


# ---------------------------------------------------------------------------
# 4. White-box Part Edit (cues + FTS, keep_longer, allow_resurface)
# ---------------------------------------------------------------------------


def test_part_whitebox_edit_and_fts_refresh(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    res = svc.ink(
        target_type="diary",
        occurred_start="2026-12-22T10:00:00+08:00",
        segments=[
            {"content": "今天买了一盆迷迭香放阳台上", "sensitivity": "light"},
            {"content": "暗区片段不能在明区编辑", "sensitivity": "dark"},
        ],
    )
    light_pid, dark_pid = res["part_ids"]

    # Dark part returns 404 in light mode
    r_dark_404 = client.patch(
        f"/api/v1/dashboard/parts/{dark_pid}",
        json={"cues": ["秘密"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_dark_404.status_code == 404

    # Edit cues, keep_longer, allow_resurface on light part
    r_patch = client.patch(
        f"/api/v1/dashboard/parts/{light_pid}",
        json={
            "cues": ["绿植养护", "香草窗台"],
            "keep_longer": True,
            "allow_resurface": False,
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_patch.status_code == 200
    patched = r_patch.json()
    assert patched["cues"] == ["绿植养护", "香草窗台"]
    assert patched["keep_longer"] is True
    assert patched["allow_resurface"] is False

    # FTS was refreshed: cue term now finds the part via recall!
    rec = svc.recall(query="绿植养护", mode="exact", include_dark=False)
    assert any(item["part_id"] == light_pid for item in rec["results"])

    # raw_segments_json synced keep_longer=True
    with svc.db.read_conn() as conn:
        raw_segs = json.loads(
            conn.execute("SELECT raw_segments_json FROM entries WHERE id = ?", (res["entry_id"],)).fetchone()[0]
        )
    assert raw_segs[0]["keep_longer"] is True


# ---------------------------------------------------------------------------
# 5. Manual Brush Slicing, Hidden Dark Preservation, Undo & Forced Reslice
# ---------------------------------------------------------------------------


def test_manual_slice_preserves_hidden_dark_and_supports_undo_and_reslice(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    res = svc.ink(
        target_type="diary",
        occurred_start="2026-12-23T11:00:00+08:00",
        segments=[
            {"content": "第一件事去超市买菜，第二件事回家煮番茄牛腩", "sensitivity": "light"},
            {"content": "隐藏的暗区段落绝对不能被明区手切删掉", "sensitivity": "dark"},
        ],
    )
    eid = res["entry_id"]

    # Attach cue & embedding to the hidden dark part to verify zero collateral deletion
    with svc.db.write_tx() as conn:
        dark_part = conn.execute(
            "SELECT id, seg_id FROM parts WHERE entry_id = ? AND sensitivity = 'dark'",
            (eid,),
        ).fetchone()
        assert dark_part is not None
        dark_pid = str(dark_part["id"])
        conn.execute(
            "UPDATE parts SET cues_json = ? WHERE id = ?",
            (json.dumps(["隐藏线索"], ensure_ascii=False), dark_pid),
        )
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, ?, ?, ?)",
            (dark_pid, "test-embed", 2, b"\x00" * 8),
        )

    # Wrong expected_version -> 409
    r_409 = client.post(
        f"/api/v1/dashboard/entries/{eid}/manual-slice",
        json={"slices": ["切片A"], "expected_version": 99, "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_409.status_code == 409

    # Light-mode manual slice: splits visible light segment into 2, preserves raw_segments_json & hidden dark part!
    r_slice = client.post(
        f"/api/v1/dashboard/entries/{eid}/manual-slice",
        json={
            "slices": ["第一件事去超市买菜", "第二件事回家煮番茄牛腩"],
            "expected_version": 1,
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_slice.status_code == 200
    body = r_slice.json()
    assert body["version"] == 2
    assert len(body["parts"]) == 2  # only light parts returned in light mode
    assert all(p["source"] == "rule_split" for p in body["parts"])

    # Verify raw_segments_json is immutable, hidden dark part + cues + embedding stay intact, no derive_entry job queued
    with svc.db.read_conn() as conn:
        ent = conn.execute("SELECT version, derivation_status, raw_segments_json FROM entries WHERE id = ?", (eid,)).fetchone()
        segs = json.loads(ent["raw_segments_json"])
        assert ent["derivation_status"] == "ready"
        assert len(segs) == 2
        assert segs[0]["content"] == "第一件事去超市买菜，第二件事回家煮番茄牛腩"
        assert any(s["sensitivity"] == "dark" and "隐藏的暗区段落" in s["content"] for s in segs)

        kept_dark = conn.execute(
            "SELECT id, cues_json FROM parts WHERE id = ? AND deleted_at IS NULL",
            (dark_pid,),
        ).fetchone()
        assert kept_dark is not None
        assert json.loads(kept_dark["cues_json"]) == ["隐藏线索"]
        kept_emb = conn.execute(
            "SELECT 1 FROM part_embeddings WHERE part_id = ?",
            (dark_pid,),
        ).fetchone()
        assert kept_emb is not None

        revs = conn.execute("SELECT version FROM entry_revisions WHERE entry_id = ? ORDER BY version ASC", (eid,)).fetchall()
        assert [int(rv["version"]) for rv in revs] == [1]

        job = conn.execute("SELECT * FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid}",)).fetchone()
        assert job is None

    # Declassifying dark -> light via manual-slice is blocked (403)
    r_declass = client.post(
        f"/api/v1/dashboard/entries/{eid}/manual-slice",
        json={"slices": ["隐藏的暗区段落"], "sensitivity": "light", "include_dark": True},
        headers=_auth_headers(),
    )
    assert r_declass.status_code == 403

    # Forced reslice resets derivation_status='pending' & enqueues job to recover LLM slicing
    r_reslice = client.post(
        f"/api/v1/dashboard/entries/{eid}/reslice",
        json={"include_dark": True},
        headers=_auth_headers(),
    )
    assert r_reslice.status_code == 200
    assert r_reslice.json()["derivation_status"] == "pending"
    with svc.db.read_conn() as conn:
        job = conn.execute("SELECT status, payload_json FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid}",)).fetchone()
        assert job is not None and job["status"] == "pending"
        assert json.loads(job["payload_json"])["expected_version"] == 2


# ---------------------------------------------------------------------------
# 6. Topic Buckets & Doc Metadata Patch
# ---------------------------------------------------------------------------


def test_buckets_list_detail_and_doc_patch(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    b_code = svc.ink(
        target_type="topic",
        target_id="topic:rosemary-ui",
        title="旧标题",
        category="code",
        segments=[{"content": "仪表盘后端接口", "sensitivity": "light"}],
    )
    b_arch = svc.ink(
        target_type="topic",
        target_id="topic:old-idea",
        title="归档想法",
        category="idea",
        segments=[{"content": "旧想法", "sensitivity": "light"}],
    )
    svc.mend(action="set_doc_status", doc_id=b_arch["doc_id"], status="archived")

    b_dark = svc.ink(
        target_type="topic",
        target_id="topic:secret-vault",
        title="暗区保险箱",
        category="personal",
        fixed_sensitivity="dark",
        segments=[{"content": "暗区内容", "sensitivity": "dark"}],
    )

    # Light list (active only)
    r_b_l = client.get("/api/v1/dashboard/buckets?include_dark=false", headers=_auth_headers())
    assert [b["doc_id"] for b in r_b_l.json()["buckets"]] == [b_code["doc_id"]]

    # Include archived + category filter
    r_b_arch = client.get(
        "/api/v1/dashboard/buckets?include_dark=false&include_archived=true&category=idea",
        headers=_auth_headers(),
    )
    assert [b["doc_id"] for b in r_b_arch.json()["buckets"]] == [b_arch["doc_id"]]

    # Dark only
    r_b_d = client.get(
        "/api/v1/dashboard/buckets?include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    assert [b["doc_id"] for b in r_b_d.json()["buckets"]] == [b_dark["doc_id"]]

    # Patch topic metadata
    r_patch = client.patch(
        f"/api/v1/dashboard/docs/{b_code['doc_id']}",
        json={"title": "迷迭香前端", "category": "idea", "summary_hint": "网页看板", "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "迷迭香前端"
    assert r_patch.json()["category"] == "idea"
    assert r_patch.json()["summary_hint"] == "网页看板"

    # Dark topic patch returns 404 when include_dark=false
    assert (
        client.patch(
            f"/api/v1/dashboard/docs/{b_dark['doc_id']}",
            json={"title": "越权修改", "include_dark": False},
            headers=_auth_headers(),
        ).status_code
        == 404
    )

    # Core boot doc patch returns 403
    assert (
        client.patch(
            "/api/v1/dashboard/docs/boot:profile",
            json={"title": "改核心名", "include_dark": False},
            headers=_auth_headers(),
        ).status_code
        == 403
    )


# ---------------------------------------------------------------------------
# 7. People Network (boot:people & boot:intimate) + /recall-hook + Mentions
# ---------------------------------------------------------------------------


def test_people_crud_recall_hook_and_mentions_isolation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Seed diary mentions (including ASCII boundary trap "atomic" vs "Tom")
    svc.ink(
        target_type="diary",
        occurred_start="2026-12-15T12:00:00+08:00",
        segments=[{"content": "今天和Tom一起吃拉面，顺便聊了atomic操作", "sensitivity": "light"}],
    )
    svc.ink(
        target_type="diary",
        occurred_start="2026-12-16T12:00:00+08:00",
        segments=[{"content": "写了atomic并发锁，没见别人", "sensitivity": "light"}],
    )
    svc.ink(
        target_type="diary",
        occurred_start="2026-12-17T23:00:00+08:00",
        segments=[{"content": "深夜想起了小琳说的那句话", "sensitivity": "dark"}],
    )

    # Create light person -> persists to boot:people & immediately hits /recall-hook!
    r_p1 = client.post(
        "/api/v1/dashboard/people",
        json={
            "name": "老唐",
            "relation": "大学室友",
            "circle": "朋友",
            "note": "在杭州做设计，爱喝美式",
            "triggers": ["老唐", "Tom"],
            "sensitivity": "light",
            "peers": [{"name": "小明", "relation": "同事"}],
        },
        headers=_auth_headers(),
    )
    assert r_p1.status_code == 200
    p1 = r_p1.json()
    assert p1["source_slug"] == "boot:people"
    assert 15.0 <= p1["x"] <= 85.0 and 15.0 <= p1["y"] <= 85.0

    # Immediate /recall-hook hit in light mode!
    r_hook_l = client.post(
        "/recall-hook",
        json={"query": "周末约老唐喝咖啡", "mode": "light"},
        headers=_auth_headers(),
    )
    assert r_hook_l.status_code == 200
    pref_hits = r_hook_l.json()["preference_hits"]
    assert any("老唐" in h["description"] for h in pref_hits)

    # Create dark person blocked in light mode (403), succeeds when include_dark=true
    r_p2_denied = client.post(
        "/api/v1/dashboard/people",
        json={"name": "小琳", "relation": "旧识", "circle": "私密", "note": "不要提旧事", "sensitivity": "dark", "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_p2_denied.status_code == 403

    r_p2 = client.post(
        "/api/v1/dashboard/people",
        json={
            "name": "小琳",
            "relation": "旧识",
            "circle": "私密",
            "note": "不要提旧事",
            "triggers": ["小琳", "琳琳"],
            "sensitivity": "dark",
            "include_dark": True,
        },
        headers=_auth_headers(),
    )
    assert r_p2.status_code == 200
    p2 = r_p2.json()
    assert p2["source_slug"] == "boot:intimate"

    # Isolation: light GET /people & light /recall-hook NEVER see dark person
    r_list_l = client.get("/api/v1/dashboard/people?include_dark=false", headers=_auth_headers())
    assert [p["name"] for p in r_list_l.json()["people"]] == ["老唐"]

    r_hook_dark_leak = client.post(
        "/recall-hook",
        json={"query": "刚刚提到小琳了", "mode": "light"},
        headers=_auth_headers(),
    )
    assert r_hook_dark_leak.json()["preference_hits"] == []

    # Dark /recall-hook hits dark person immediately
    r_hook_d = client.post(
        "/recall-hook",
        json={"query": "刚刚提到小琳了", "mode": "dark"},
        headers=_auth_headers(),
    )
    assert any("小琳" in h["description"] for h in r_hook_d.json()["preference_hits"])

    # Mentions respect ASCII boundaries ("Tom" matches "和Tom一起", NOT "atomic"!)
    r_m1 = client.get(f"/api/v1/dashboard/people/{p1['id']}/mentions?include_dark=false", headers=_auth_headers())
    assert r_m1.status_code == 200
    assert [m["diary_date"] for m in r_m1.json()["mentions"]] == ["2026-12-15"]

    # Dark person mentions hidden in light mode (404), visible in dark mode
    assert (
        client.get(f"/api/v1/dashboard/people/{p2['id']}/mentions?include_dark=false", headers=_auth_headers()).status_code
        == 404
    )
    r_m2 = client.get(f"/api/v1/dashboard/people/{p2['id']}/mentions?include_dark=true", headers=_auth_headers())
    assert [m["diary_date"] for m in r_m2.json()["mentions"]] == ["2026-12-17"]

    # Update & delete person
    r_upd = client.patch(
        f"/api/v1/dashboard/people/{p1['id']}",
        json={"note": "搬到上海了", "triggers": ["老唐", "唐老师"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["note"] == "搬到上海了"
    assert "唐老师" in r_upd.json()["triggers"]

    r_del = client.delete(f"/api/v1/dashboard/people/{p1['id']}?include_dark=false", headers=_auth_headers())
    assert r_del.status_code == 200 and r_del.json()["deleted_id"] == p1["id"]
    assert client.get("/api/v1/dashboard/people?include_dark=false", headers=_auth_headers()).json()["people"] == []


# ---------------------------------------------------------------------------
# 8. Boot Sections, Recall Logs & Global Search
# ---------------------------------------------------------------------------


def test_boot_recall_logs_and_global_search(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    svc.ink(
        target_type="boot",
        target_id="boot:profile",
        segments=[{"content": "叫婷，喜欢简洁工具", "sensitivity": "light"}],
    )
    svc.ink(
        target_type="boot",
        target_id="boot:preferences",
        segments=[{"content": "- [忌口] 不吃香菜 | 触发词: 香菜", "sensitivity": "light"}],
    )
    svc.ink(
        target_type="boot",
        target_id="boot:intimate",
        segments=[{"content": "暗区亲密偏好正文", "sensitivity": "dark"}],
    )
    svc.ink(
        target_type="boot",
        target_id="boot:people",
        boot_profiles=[],
        segments=[{"content": "- [朋友] 阿杰（同学）：在深圳 | 触发词: 阿杰", "sensitivity": "light"}],
    )

    # Boot list: excludes boot:people by default, includes boot:preferences, hides boot:intimate & night count in light mode
    r_boot_l = client.get("/api/v1/dashboard/boot?include_dark=false", headers=_auth_headers())
    assert r_boot_l.status_code == 200
    slugs_l = [s["slug"] for s in r_boot_l.json()["sections"]]
    assert "boot:profile" in slugs_l
    assert "boot:preferences" in slugs_l
    assert "boot:people" not in slugs_l
    assert "boot:intimate" not in slugs_l
    assert r_boot_l.json()["profile_char_counts"]["night"] is None

    r_boot_f = client.get("/api/v1/dashboard/boot?include_dark=true", headers=_auth_headers())
    slugs_f = [s["slug"] for s in r_boot_f.json()["sections"]]
    assert "boot:intimate" in slugs_f
    assert isinstance(r_boot_f.json()["profile_char_counts"]["night"], int)
    assert r_boot_f.json()["profile_char_counts"]["night"] > 0

    # Recall logs enrichment & isolation
    e_l = svc.ink(
        target_type="diary",
        occurred_start="2026-12-01T10:00:00+08:00",
        segments=[{"content": "去西湖边散步喝龙井茶", "sensitivity": "light"}],
    )
    e_d = svc.ink(
        target_type="diary",
        occurred_start="2026-12-02T23:00:00+08:00",
        segments=[{"content": "暗区回忆片段测试", "sensitivity": "dark"}],
    )
    svc.record_recall_log(
        mode="light",
        query_preview="西湖龙井",
        selected_part_ids=e_l["part_ids"],
        now="2026-12-10T10:00:00+08:00",
    )
    svc.record_recall_log(
        mode="light",
        query_preview="零召回查询",
        selected_part_ids=[],
        zero_reason="below_floor",
        now="2026-12-11T10:00:00+08:00",
    )
    svc.record_recall_log(
        mode="dark",
        query_preview="暗区查询",
        selected_part_ids=e_d["part_ids"],
        now="2026-12-12T22:00:00+08:00",
    )

    r_rl_l = client.get("/api/v1/dashboard/recall-logs?include_dark=false", headers=_auth_headers())
    rl_l = r_rl_l.json()
    assert rl_l["total"] == 2
    assert set(rl_l["log_dates"]) == {"2026-12-10", "2026-12-11"}
    non_zero_log = next(x for x in rl_l["logs"] if x["selected_count"] == 1)
    assert len(non_zero_log["pushed"]) == 1
    assert "西湖" in non_zero_log["pushed"][0]["snippet"]

    # Date filter + include_zero=false
    r_rl_nz = client.get(
        "/api/v1/dashboard/recall-logs?include_dark=false&include_zero=false&date_from=2026-12-10&date_to=2026-12-10",
        headers=_auth_headers(),
    )
    assert r_rl_nz.json()["total"] == 1

    # Dark only
    r_rl_d = client.get(
        "/api/v1/dashboard/recall-logs?include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    assert r_rl_d.json()["total"] == 1
    assert r_rl_d.json()["logs"][0]["mode"] == "dark"

    # Global search: ID priority + cross-kind + dark isolation
    light_pid = e_l["part_ids"][0]
    r_s_id = client.get(f"/api/v1/dashboard/search?q={light_pid}&include_dark=false", headers=_auth_headers())
    assert r_s_id.status_code == 200
    hits = r_s_id.json()["hits"]
    assert len(hits) >= 1
    assert hits[0]["id_match"] is True
    assert hits[0]["matched_id"] == light_pid

    # Dark content & dark IDs must NOT appear in light search
    r_s_dark_leak = client.get(
        f"/api/v1/dashboard/search?q={e_d['part_ids'][0]}&include_dark=false",
        headers=_auth_headers(),
    )
    assert r_s_dark_leak.json()["total"] == 0

    r_s_person = client.get("/api/v1/dashboard/search?q=阿杰&include_dark=false", headers=_auth_headers())
    assert any(h["kind"] == "person" for h in r_s_person.json()["hits"])


# ---------------------------------------------------------------------------
# 9. Settings: Trash & Purge, Queue & Retry Isolation, Export ZIP, OB Preview/Commit
# ---------------------------------------------------------------------------


def test_trash_purge_queue_retry_export_and_ob_import(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # --- Trash & Purge ---
    e_active = svc.ink(
        target_type="diary",
        occurred_start="2026-12-01T09:00:00+08:00",
        segments=[{"content": "活跃明区记录", "sensitivity": "light"}],
    )
    e_del_l = svc.ink(
        target_type="diary",
        occurred_start="2026-12-02T09:00:00+08:00",
        segments=[{"content": "待删明区条目", "sensitivity": "light"}],
    )
    e_del_d = svc.ink(
        target_type="diary",
        occurred_start="2026-12-03T23:00:00+08:00",
        segments=[{"content": "待删暗区条目", "sensitivity": "dark"}],
    )
    t_del_l = svc.ink(
        target_type="topic",
        target_id="topic:trash-bucket",
        title="待删主题桶",
        segments=[{"content": "桶里的一条", "sensitivity": "light"}],
    )
    # Link active diary entry to trash-bucket to test topic_entry_links cleanup on purge_doc
    svc.dashboard_add_link(topic_doc_id=t_del_l["doc_id"], entry_id=e_active["entry_id"], include_dark=False)

    svc.mend(action="soft_delete", entry_id=e_del_l["entry_id"], reason="test_del")
    svc.mend(action="soft_delete", entry_id=e_del_d["entry_id"], reason="test_del_dark", include_dark=True)

    # Whole-doc soft delete (two-stage confirm)
    step1 = svc.mend(action="soft_delete", doc_id=t_del_l["doc_id"], reason="delete_bucket")
    svc.mend(
        action="soft_delete",
        doc_id=t_del_l["doc_id"],
        reason="delete_bucket",
        confirm_token=step1["confirm_token"],
    )

    # Light trash shows 1 doc + 1 entry (deduplicated: bucket's entry NOT duplicated!) and hides dark entry
    r_tr_l = client.get("/api/v1/dashboard/trash?include_dark=false", headers=_auth_headers())
    tr_l = r_tr_l.json()
    assert tr_l["total"] == 2
    assert {(i["item_type"], i["id"]) for i in tr_l["items"]} == {
        ("doc", t_del_l["doc_id"]),
        ("entry", e_del_l["entry_id"]),
    }

    # Dark-only trash shows strictly dark entry
    r_tr_do = client.get("/api/v1/dashboard/trash?include_dark=true&dark_only=true", headers=_auth_headers())
    assert [i["id"] for i in r_tr_do.json()["items"]] == [e_del_d["entry_id"]]

    # Reject purging non-deleted active entry (400)
    r_bad_purge = client.delete(
        f"/api/v1/dashboard/trash/entry/{e_active['entry_id']}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_bad_purge.status_code == 400

    # Reject purging dark trash item in light mode (404)
    assert (
        client.delete(
            f"/api/v1/dashboard/trash/entry/{e_del_d['entry_id']}?include_dark=false",
            headers=_auth_headers(),
        ).status_code
        == 404
    )

    # Purge soft-deleted light entry & doc
    r_pe = client.delete(
        f"/api/v1/dashboard/trash/entry/{e_del_l['entry_id']}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_pe.status_code == 200 and r_pe.json()["purged"] is True

    r_pd = client.delete(
        f"/api/v1/dashboard/trash/doc/{t_del_l['doc_id']}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_pd.status_code == 200 and r_pd.json()["purged"] is True

    # Verify topic_entry_links cleaned up
    with svc.db.read_conn() as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM topic_entry_links WHERE topic_doc_id = ?",
            (t_del_l["doc_id"],),
        ).fetchone()[0]
        assert cnt == 0

    # --- Queue & Retry Isolation ---
    e_q_dark = svc.ink(
        target_type="diary",
        occurred_start="2026-12-04T23:00:00+08:00",
        segments=[{"content": "暗区队列任务", "sensitivity": "dark"}],
    )
    # Mark jobs as failed: 1 light derive_entry, 1 dark derive_entry, 1 full summary
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE jobs SET status = 'failed', last_error = 'light_err' WHERE dedup_key = ?",
            (f"derive_entry:{e_active['entry_id']}",),
        )
        conn.execute(
            "UPDATE jobs SET status = 'failed', last_error = 'dark_err' WHERE dedup_key = ?",
            (f"derive_entry:{e_q_dark['entry_id']}",),
        )
        conn.execute(
            "UPDATE jobs SET status = 'failed', last_error = 'full_sum_err' WHERE dedup_key = ?",
            ("refresh_summary:day:2026-12-04:full",),
        )

    r_ql = client.get("/api/v1/dashboard/queue?include_dark=false", headers=_auth_headers())
    ql = r_ql.json()
    assert ql["failed"] == 1
    assert len(ql["failed_jobs"]) == 1
    assert ql["failed_jobs"][0]["entry_id"] == e_active["entry_id"]
    assert "dark_err" not in json.dumps(ql)
    assert "full_sum_err" not in json.dumps(ql)

    r_qf = client.get("/api/v1/dashboard/queue?include_dark=true", headers=_auth_headers())
    assert r_qf.json()["failed"] == 3

    # Retry in light mode only retries light failed job (never touches dark jobs!)
    r_retry_l = client.post(
        "/api/v1/dashboard/queue/retry",
        json={"include_dark": False},
        headers=_auth_headers(),
    )
    assert r_retry_l.status_code == 200 and r_retry_l.json()["retried_count"] == 1

    # Retrying dark entry explicitly in light mode returns 404
    assert (
        client.post(
            "/api/v1/dashboard/queue/retry",
            json={"entry_id": e_q_dark["entry_id"], "include_dark": False},
            headers=_auth_headers(),
        ).status_code
        == 404
    )

    # Dark retry succeeds when include_dark=true
    r_retry_d = client.post(
        "/api/v1/dashboard/queue/retry",
        json={"include_dark": True},
        headers=_auth_headers(),
    )
    assert r_retry_d.status_code == 200 and r_retry_d.json()["retried_count"] == 2

    # --- Markdown Export ZIP Isolation ---
    r_zip_l = client.post(
        "/api/v1/dashboard/export/markdown",
        json={"include_dark": False, "include_archived": True},
        headers=_auth_headers(),
    )
    assert r_zip_l.status_code == 200
    assert r_zip_l.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r_zip_l.content), "r") as zf:
        names_l = zf.namelist()
        assert any(n.startswith("light/") for n in names_l)
        assert not any(n.startswith("dark/") for n in names_l)

    r_zip_f = client.post(
        "/api/v1/dashboard/export/markdown",
        json={"include_dark": True, "include_archived": True},
        headers=_auth_headers(),
    )
    with zipfile.ZipFile(io.BytesIO(r_zip_f.content), "r") as zf:
        names_f = zf.namelist()
        assert any(n.startswith("light/") for n in names_f)
        assert any(n.startswith("dark/") for n in names_f)

    # --- OB Migration Preview & Commit with force_dark_ids & force_light_ids ---
    ob_payload = [
        {
            "id": "ob_item_1",
            "kind": "diary",
            "title": "普通明区桶",
            "content": "这是一条正常明区迁移记录",
            "sensitivity": "light",
            "created_at": "2026-10-01T10:00:00+08:00",
        },
        {
            "id": "ob_item_2",
            "kind": "diary",
            "title": "私密话题复核桶",
            "content": "标题含私密但正文无显式词，人工强制标暗",
            "sensitivity": "light",
            "created_at": "2026-10-02T10:00:00+08:00",
        },
        {
            "id": "ob_item_3",
            "kind": "diary",
            "title": "未标明暗的保守暗区桶",
            "content": "普通工作记录，人工复核强制标明",
            "created_at": "2026-10-03T10:00:00+08:00",
        },
    ]
    raw_json = json.dumps(ob_payload, ensure_ascii=False).encode("utf-8")

    # Reject disallowed extension
    r_bad_ext = client.post(
        "/api/v1/dashboard/import/ob/preview?filename=evil.exe",
        content=raw_json,
        headers=_auth_headers(),
    )
    assert r_bad_ext.status_code == 400

    # Valid preview
    r_prev = client.post(
        "/api/v1/dashboard/import/ob/preview?filename=ob_export.json&split_mode=rule",
        content=raw_json,
        headers=_auth_headers(),
    )
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert prev["preview_id"].startswith("obp_")
    assert prev["report"]["total_buckets"] == 3
    assert any(x["ob_id"] == "ob_item_2" for x in prev["report"]["suspected_sensitive_review"])

    # Commit with force_dark_ids=["ob_item_2"] and force_light_ids=["ob_item_3"]
    r_commit = client.post(
        "/api/v1/dashboard/import/ob/commit",
        json={
            "preview_id": prev["preview_id"],
            "force_dark_ids": ["ob_item_2"],
            "force_light_ids": ["ob_item_3"],
        },
        headers=_auth_headers(),
    )
    assert r_commit.status_code == 200
    assert r_commit.json()["imported"] == 3

    # Second commit with consumed preview_id -> 404
    assert (
        client.post(
            "/api/v1/dashboard/import/ob/commit",
            json={"preview_id": prev["preview_id"]},
            headers=_auth_headers(),
        ).status_code
        == 404
    )

    # Verify ob_item_2 is dark (hidden in light day view, visible in dark day view)
    r_ob_d_light = client.get("/api/v1/dashboard/day/2026-10-02?include_dark=false", headers=_auth_headers())
    assert r_ob_d_light.json()["doc"] is None

    r_ob_d_full = client.get("/api/v1/dashboard/day/2026-10-02?include_dark=true", headers=_auth_headers())
    assert len(r_ob_d_full.json()["entries"]) == 1
    assert r_ob_d_full.json()["entries"][0]["parts"][0]["sensitivity"] == "dark"

    # Verify ob_item_3 was forced light and is visible in light day view
    r_ob_l_light = client.get("/api/v1/dashboard/day/2026-10-03?include_dark=false", headers=_auth_headers())
    assert len(r_ob_l_light.json()["entries"]) == 1
    assert r_ob_l_light.json()["entries"][0]["parts"][0]["sensitivity"] == "light"


def test_custom_boot_delete_restore_and_purge(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Seed core/protected boot docs and custom light + dark boot docs
    svc.ink(
        target_type="boot",
        target_id="boot:preferences",
        segments=[{"content": "- [忌口] 不吃香菜 | 触发词: 香菜", "sensitivity": "light"}],
    )
    svc.ink(
        target_type="boot",
        target_id="boot:custom_notes",
        title="临时小节",
        boot_profiles=["day"],
        fixed_sensitivity="light",
        segments=[{"content": "自定义明区小节内容", "sensitivity": "light"}],
    )
    svc.ink(
        target_type="boot",
        target_id="boot:custom_secret",
        title="自定义暗区小节",
        boot_profiles=["night"],
        fixed_sensitivity="dark",
        segments=[{"content": "自定义暗区小节内容", "sensitivity": "dark"}],
    )

    # Check deletable flag in GET /boot
    r_list = client.get("/api/v1/dashboard/boot?include_dark=true", headers=_auth_headers())
    assert r_list.status_code == 200
    by_slug = {s["slug"]: s for s in r_list.json()["sections"]}
    assert by_slug["boot:profile"]["deletable"] is False
    assert by_slug["boot:preferences"]["deletable"] is False
    assert by_slug["boot:intimate"]["deletable"] is False
    assert by_slug["boot:custom_notes"]["deletable"] is True
    assert by_slug["boot:custom_secret"]["deletable"] is True

    # Protected boot docs rejected with 403 (and boot:intimate hidden 404 in light mode)
    assert client.delete("/api/v1/dashboard/boot/boot:profile", headers=_auth_headers()).status_code == 403
    assert client.delete("/api/v1/dashboard/boot/boot:preferences", headers=_auth_headers()).status_code == 403
    assert client.delete("/api/v1/dashboard/boot/boot:intimate?include_dark=false", headers=_auth_headers()).status_code == 404
    assert client.delete("/api/v1/dashboard/boot/boot:intimate?include_dark=true", headers=_auth_headers()).status_code == 403

    # Dark custom boot hidden in light mode (404)
    assert client.delete("/api/v1/dashboard/boot/boot:custom_secret?include_dark=false", headers=_auth_headers()).status_code == 404

    # Soft-delete custom light boot -> disappears from /boot and appears in /trash
    r_del = client.delete("/api/v1/dashboard/boot/boot:custom_notes?include_dark=false", headers=_auth_headers())
    assert r_del.status_code == 200
    assert r_del.json()["soft_deleted"] is True

    r_boot_after = client.get("/api/v1/dashboard/boot?include_dark=false", headers=_auth_headers())
    assert all(s["slug"] != "boot:custom_notes" for s in r_boot_after.json()["sections"])

    r_trash = client.get("/api/v1/dashboard/trash?include_dark=false", headers=_auth_headers())
    assert any(i["item_type"] == "doc" and i["id"] == "boot:custom_notes" for i in r_trash.json()["items"])

    # Restore via mend(action='restore', doc_id=...)
    r_rest = client.post(
        "/api/v1/mend",
        json={"action": "restore", "doc_id": "boot:custom_notes", "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_rest.status_code == 200
    assert r_rest.json()["restored"] is True

    r_boot_restored = client.get("/api/v1/dashboard/boot?include_dark=false", headers=_auth_headers())
    assert any(s["slug"] == "boot:custom_notes" for s in r_boot_restored.json()["sections"])

    # Soft-delete custom dark boot and permanently purge from trash
    r_del_dark = client.delete("/api/v1/dashboard/boot/boot:custom_secret?include_dark=true", headers=_auth_headers())
    assert r_del_dark.status_code == 200 and r_del_dark.json()["soft_deleted"] is True

    r_purge = client.delete(
        "/api/v1/dashboard/trash/doc/boot:custom_secret?include_dark=true",
        headers=_auth_headers(),
    )
    assert r_purge.status_code == 200 and r_purge.json()["purged"] is True

