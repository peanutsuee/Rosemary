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
    assert doc_data["entries"][0]["segments"][0]["content"] == long_dark
