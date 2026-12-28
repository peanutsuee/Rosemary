"""Tests for GET /api/v1/dashboard/trash/{item_type}/{item_id} full-text viewer."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import create_app
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_trash_detail_token_2026_abcdefghijklmnopqrstuvwxyz"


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


def test_trash_detail_returns_full_untruncated_text_and_respects_isolation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    long_light = "第一段完整测试正文。" + ("今天聊了很多细节，这里不能被120字截断。" * 18) + "结尾标记_END_LIGHT"
    res_l = svc.ink(
        target_type="diary",
        occurred_start="2026-12-20T14:00:00+08:00",
        segments=[{"content": long_light, "sensitivity": "light"}],
    )
    light_eid = res_l["entry_id"]

    # Active (non-deleted) entry must NOT be exposed by trash detail endpoint
    r_active = client.get(
        f"/api/v1/dashboard/trash/entry/{light_eid}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_active.status_code == 404

    svc.mend(action="soft_delete", entry_id=light_eid, reason="test_trash_entry")

    # Trash detail returns FULL un-truncated text
    r_detail = client.get(
        f"/api/v1/dashboard/trash/entry/{light_eid}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_detail.status_code == 200
    data = r_detail.json()
    assert data["item_type"] == "entry"
    assert data["id"] == light_eid
    assert len(data["entries"]) == 1
    full_content = data["entries"][0]["segments"][0]["content"]
    assert full_content == long_light
    assert "结尾标记_END_LIGHT" in full_content

    # Dark topic soft-delete: hidden (404) in light mode, visible with full text in dark mode
    long_dark = "暗区完整正文。" + ("私密记录全文不应该被截断。" * 15) + "结尾标记_END_DARK"
    res_d = svc.ink(
        target_type="topic",
        target_id="topic:secret-note",
        title="深夜小本",
        category="personal",
        fixed_sensitivity="dark",
        segments=[{"content": long_dark, "sensitivity": "dark"}],
    )
    dark_doc_id = res_d["doc_id"]
    preview_del = svc.mend(action="soft_delete", doc_id=dark_doc_id, include_dark=True, reason="test_trash_doc")
    svc.mend(
        action="soft_delete",
        doc_id=dark_doc_id,
        include_dark=True,
        reason="test_trash_doc",
        confirm_token=preview_del["confirm_token"],
    )

    r_dark_denied = client.get(
        f"/api/v1/dashboard/trash/doc/{dark_doc_id}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_dark_denied.status_code == 404

    r_dark_ok = client.get(
        f"/api/v1/dashboard/trash/doc/{dark_doc_id}?include_dark=true",
        headers=_auth_headers(),
    )
    assert r_dark_ok.status_code == 200
    doc_data = r_dark_ok.json()
    assert doc_data["item_type"] == "doc"
    assert doc_data["sensitivity"] == "dark"
    assert doc_data["origin_kind"] == "bucket"
    assert doc_data["entries"][0]["segments"][0]["content"] == long_dark


def test_trash_3way_transfer_and_batch_ob_letters_only(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Active destination topic bucket
    target_bucket = svc.ink(
        target_type="topic",
        target_id="topic:archive-box",
        title="收纳桶",
        category="personal",
        segments=[{"content": "初始桶内容", "sensitivity": "light"}],
    )

    # 1. Trash item A: OB letter -> tagged as ob_letter
    letter1 = svc.ink(
        target_type="diary",
        occurred_start="2026-07-13T10:33:00+08:00",
        idempotency_key="ob_migrate:letter_1",
        segments=[{"content": "给下个窗口：接好她。", "sensitivity": "light"}],
        meta={"ob_source_layer": "letters"},
    )
    letter2 = svc.ink(
        target_type="diary",
        occurred_start="2026-07-14T22:00:00+08:00",
        idempotency_key="ob_migrate:letter_2",
        segments=[{"content": "给下个窗口：第二封旧信。", "sensitivity": "light"}],
        meta={"ob_source_layer": "letters"},
    )
    # 2. Trash item B: Regular diary entry (NOT ob_letter)
    regular_diary = svc.ink(
        target_type="diary",
        occurred_start="2026-07-15T12:00:00+08:00",
        segments=[{"content": "普通日记误删测试", "sensitivity": "light"}],
    )
    # 3. Trash item C: Soft-deleted废桶 (topic doc, NOT ob_letter)
    waste_bucket = svc.ink(
        target_type="topic",
        target_id="topic:waste-bin",
        title="废桶测试",
        category="idea",
        segments=[{"content": "废桶里的草稿", "sensitivity": "light"}],
    )

    svc.mend(action="soft_delete", entry_id=letter1["entry_id"], reason="test")
    svc.mend(action="soft_delete", entry_id=letter2["entry_id"], reason="test")
    svc.mend(action="soft_delete", entry_id=regular_diary["entry_id"], reason="test")
    p_del = svc.mend(action="soft_delete", doc_id=waste_bucket["doc_id"], reason="test")
    svc.mend(action="soft_delete", doc_id=waste_bucket["doc_id"], reason="test", confirm_token=p_del["confirm_token"])

    # Verify origin_kind tags in trash list
    trash_items = client.get("/api/v1/dashboard/trash?include_dark=false", headers=_auth_headers()).json()["items"]
    by_id = {x["id"]: x for x in trash_items}
    assert by_id[letter1["entry_id"]]["origin_kind"] == "ob_letter"
    assert by_id[letter2["entry_id"]]["origin_kind"] == "ob_letter"
    assert by_id[regular_diary["entry_id"]]["origin_kind"] == "diary"
    assert by_id[waste_bucket["doc_id"]]["origin_kind"] == "bucket"

    # Single transfer: letter1 -> postcard (archived, preserving original timestamp 2026-07-13)
    r_tr_pc = client.post(
        "/api/v1/dashboard/trash/transfer",
        json={
            "item_type": "entry",
            "item_id": letter1["entry_id"],
            "destination": "postcard",
            "channel": "talk",
            "archived": True,
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_tr_pc.status_code == 200
    pc = r_tr_pc.json()["postcard"]
    assert pc["channel"] == "talk"
    assert pc["archived_at"] is not None
    assert pc["created_at"].startswith("2026-07-13")
    assert "接好她" in pc["content"]

    # Single transfer: regular_diary -> active topic bucket
    r_tr_bk = client.post(
        "/api/v1/dashboard/trash/transfer",
        json={
            "item_type": "entry",
            "item_id": regular_diary["entry_id"],
            "destination": "topic",
            "topic_doc_id": target_bucket["doc_id"],
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_tr_bk.status_code == 200
    bk_detail = client.get(
        f"/api/v1/dashboard/buckets/{target_bucket['doc_id']}?include_dark=false",
        headers=_auth_headers(),
    ).json()
    assert any("普通日记误删测试" in seg["content"] for e in bk_detail["entries"] for seg in e["raw_segments"])

    # Batch OB letters dry-run: matches ONLY remaining letter2 (count == 1), NEVER waste_bucket!
    r_dry = client.post(
        "/api/v1/dashboard/trash/ob-letters/to-postcards",
        json={"dry_run": True, "channel": "talk", "archived": True, "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_dry.status_code == 200
    assert r_dry.json()["count"] == 1
    assert r_dry.json()["samples"][0]["entry_id"] == letter2["entry_id"]

    # Execute batch migration
    r_go = client.post(
        "/api/v1/dashboard/trash/ob-letters/to-postcards",
        json={"dry_run": False, "channel": "talk", "archived": True, "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_go.status_code == 200
    assert r_go.json()["migrated_count"] == 1

    # Waste bucket MUST still be untouched in trash; postcards has both 2026-07-13 & 2026-07-14 archived!
    trash_after = client.get("/api/v1/dashboard/trash?include_dark=false", headers=_auth_headers()).json()["items"]
    assert [x["id"] for x in trash_after] == [waste_bucket["doc_id"]]

    pcs_cal = client.get("/api/v1/dashboard/postcards?include_dark=false", headers=_auth_headers()).json()
    assert [d["date"] for d in pcs_cal["dates_with_postcards"]] == ["2026-07-13", "2026-07-14"]
    assert pcs_cal["unarchived_counts"]["total"] == 0


def test_trash_transfer_and_batch_ob_letters_in_dark_mode(tmp_path: Path) -> None:
    """Regression: include_dark=True must NOT fail postcard(action='write') parameter validation."""
    svc, client = _make_client(tmp_path)

    letter_light = svc.ink(
        target_type="diary",
        occurred_start="2026-07-16T09:00:00+08:00",
        idempotency_key="ob_migrate:letter_dark_test_1",
        segments=[{"content": "明区旧信在夜色模式下批量转入。", "sensitivity": "light"}],
        meta={"ob_source_layer": "letters"},
    )
    letter_dark = svc.ink(
        target_type="diary",
        occurred_start="2026-07-17T23:30:00+08:00",
        idempotency_key="ob_migrate:letter_dark_test_2",
        segments=[{"content": "暗区旧信在夜色模式下批量转入。", "sensitivity": "dark"}],
        meta={"ob_source_layer": "letters"},
    )
    single_dark = svc.ink(
        target_type="diary",
        occurred_start="2026-07-18T01:15:00+08:00",
        segments=[{"content": "单条暗区记录在夜色模式下转入留话。", "sensitivity": "dark"}],
    )

    svc.mend(action="soft_delete", entry_id=letter_light["entry_id"], reason="test")
    svc.mend(action="soft_delete", entry_id=letter_dark["entry_id"], include_dark=True, reason="test")
    svc.mend(action="soft_delete", entry_id=single_dark["entry_id"], include_dark=True, reason="test")

    # Single transfer with include_dark=True
    r_single = client.post(
        "/api/v1/dashboard/trash/transfer",
        json={
            "item_type": "entry",
            "item_id": single_dark["entry_id"],
            "destination": "postcard",
            "channel": "talk",
            "archived": True,
            "include_dark": True,
        },
        headers=_auth_headers(),
    )
    assert r_single.status_code == 200
    assert r_single.json()["postcard"]["sensitivity"] == "dark"
    assert r_single.json()["postcard"]["archived_at"] is not None

    # Batch OB letters transfer with include_dark=True
    r_batch = client.post(
        "/api/v1/dashboard/trash/ob-letters/to-postcards",
        json={"dry_run": False, "channel": "talk", "archived": True, "include_dark": True},
        headers=_auth_headers(),
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["migrated_count"] == 2

    trash_after = client.get("/api/v1/dashboard/trash?include_dark=true", headers=_auth_headers()).json()["items"]
    assert trash_after == []

    pcs_dark = client.get("/api/v1/dashboard/postcards?include_dark=true", headers=_auth_headers()).json()
    assert [d["date"] for d in pcs_dark["dates_with_postcards"]] == ["2026-07-16", "2026-07-17", "2026-07-18"]
    assert pcs_dark["unarchived_counts"]["total"] == 0


def test_purging_already_trashed_entry_does_not_invalidate_sealed_summary_or_enqueue_jobs(tmp_path: Path) -> None:
    """Purging an entry that is already soft-deleted must NOT wipe sealed summaries or queue refresh_summary jobs."""
    svc, client = _make_client(tmp_path)

    # Active diary entry + already soft-deleted OB letter on the same day
    svc.ink(
        target_type="diary",
        occurred_start="2026-07-20T10:00:00+08:00",
        segments=[{"content": "保留的正常日记。", "sensitivity": "light"}],
    )
    ob_letter = svc.ink(
        target_type="diary",
        occurred_start="2026-07-20T22:00:00+08:00",
        idempotency_key="ob_migrate:letter_keep_summary",
        segments=[{"content": "准备清掉的回收站旧信。", "sensitivity": "light"}],
        meta={"ob_source_layer": "letters"},
    )
    svc.mend(action="soft_delete", entry_id=ob_letter["entry_id"], reason="cleanup_old_letter")

    # Simulate already-sealed summary & clean job queue (e.g. after soft_delete was already reconciled)
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM jobs")
        conn.execute(
            """
            INSERT INTO summaries (
                granularity, period_key, track, fine_text, coarse_text,
                key_points_json, status, source_hash, entry_count, updated_at
            )
            VALUES ('day', '2026-07-20', 'full', '已封账细摘要', '已封账粗摘要', '[]', 'sealed', 'hash1', 1, '2026-12-28T00:00:00+08:00')
            ON CONFLICT(granularity, period_key, track) DO UPDATE SET
                fine_text = '已封账细摘要',
                coarse_text = '已封账粗摘要',
                status = 'sealed',
                source_hash = 'hash1',
                entry_count = 1
            """
        )

    r_batch = client.post(
        "/api/v1/dashboard/trash/ob-letters/to-postcards",
        json={"dry_run": False, "channel": "talk", "archived": True, "include_dark": True},
        headers=_auth_headers(),
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["migrated_count"] == 1

    with svc.db.read_conn() as conn:
        sum_row = conn.execute(
            "SELECT status, fine_text FROM summaries WHERE granularity = 'day' AND period_key = '2026-07-20' AND track = 'full'"
        ).fetchone()
        assert sum_row is not None
        assert sum_row["status"] == "sealed"
        assert sum_row["fine_text"] == "已封账细摘要"
        queued_summary_jobs = conn.execute(
            "SELECT COUNT(*) AS cnt FROM jobs WHERE job_type = 'refresh_summary'"
        ).fetchone()["cnt"]
        assert queued_summary_jobs == 0



