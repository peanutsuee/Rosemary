"""Tests for Dashboard OB maintenance endpoints, preview retry resilience, and UI hooks."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from rosemary import http_app as http_app_mod
from rosemary.config import RosemaryConfig
from rosemary.errors import ValidationError
from rosemary.http_app import create_app
from rosemary.providers import EmbeddingProvider, pack_vector
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_ob_maint_secret_token_2026_abcdefghijklmnopqrstuvwxyz"
DASHBOARD_HTML_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "rosemary"
    / "static"
    / "dashboard.html"
)


class _DummyEmbedProvider(EmbeddingProvider):
    def __init__(self, model_name: str = "dummy-embed-v1", dim: int = 4) -> None:
        self.model_name = model_name
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.25] * self.dim for _ in texts]


def _make_client(
    tmp_path: Path,
    *,
    embed_provider: EmbeddingProvider | None = None,
    allow_external_dark_derivation: bool = True,
) -> tuple[RosemaryService, TestClient]:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[AUTH_TOKEN],
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
        allow_external_dark_derivation=allow_external_dark_derivation,
    )
    svc = RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        embed_provider=embed_provider,
    )
    app = create_app(svc, enable_embedded_worker=False)
    return svc, TestClient(app)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AUTH_TOKEN}"}


# ---------------------------------------------------------------------------
# 1. Embedding Backfill API & Queue Embedding Status
# ---------------------------------------------------------------------------


def test_embedding_backfill_auth_and_unconfigured(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path, embed_provider=None)

    assert client.post("/api/v1/dashboard/embeddings/backfill", json={}).status_code == 401
    assert (
        client.post(
            "/api/v1/dashboard/embeddings/backfill",
            headers={"Authorization": "Bearer wrong_token"},
            json={"include_dark": False},
        ).status_code
        == 401
    )

    res = client.post(
        "/api/v1/dashboard/embeddings/backfill",
        headers=_auth_headers(),
        json={"include_dark": False},
    )
    assert res.status_code == 400
    body = res.json()
    assert body["error"]["code"] == "embed_not_configured"


def test_embedding_backfill_enqueue_and_queue_light_dark_isolation(tmp_path: Path) -> None:
    embed = _DummyEmbedProvider(model_name="bge-m3-test")
    svc, client = _make_client(tmp_path, embed_provider=embed)
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()

    light_res = svc.ink(
        target_type="diary",
        occurred_start=f"{today}T09:00:00+08:00",
        segments=[{"content": "明区测试记忆片段一", "sensitivity": "light"}],
        server_received_at=f"{today}T09:00:00+08:00",
    )
    dark_res = svc.ink(
        target_type="diary",
        occurred_start=f"{today}T22:00:00+08:00",
        segments=[{"content": "暗区测试记忆片段二", "sensitivity": "dark"}],
        server_received_at=f"{today}T22:00:00+08:00",
    )
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM jobs")

    # Queue endpoint reports embedding_status with strict light/dark isolation
    q_light = client.get(
        "/api/v1/dashboard/queue",
        headers=_auth_headers(),
        params={"include_dark": False},
    )
    assert q_light.status_code == 200
    es_light = q_light.json()["embedding_status"]
    assert es_light["configured"] is True
    assert es_light["model_name"] == "bge-m3-test"
    assert es_light["total_parts"] == 1
    assert es_light["indexed_parts"] == 0
    assert es_light["missing_parts"] == 1

    q_dark = client.get(
        "/api/v1/dashboard/queue",
        headers=_auth_headers(),
        params={"include_dark": True},
    )
    assert q_dark.status_code == 200
    es_dark = q_dark.json()["embedding_status"]
    assert es_dark["total_parts"] == 2
    assert es_dark["indexed_parts"] == 0
    assert es_dark["missing_parts"] == 2

    # First backfill call enqueues backfill_embeddings job
    bf1 = client.post(
        "/api/v1/dashboard/embeddings/backfill",
        headers=_auth_headers(),
        json={"include_dark": False},
    )
    assert bf1.status_code == 200
    b1 = bf1.json()
    assert b1["ok"] is True
    assert b1["enqueued"] is True
    assert b1["missing_parts"] == 1

    with svc.db.read_conn() as conn:
        job = conn.execute(
            "SELECT job_type, dedup_key, payload_json, priority, status FROM jobs WHERE dedup_key = ?",
            ("backfill_embeddings:all",),
        ).fetchone()
    assert job is not None
    assert job["job_type"] == "backfill_embeddings"
    assert job["priority"] == 0
    assert job["status"] == "pending"
    assert json.loads(job["payload_json"]) == {"batch_size": 32, "max_parts_per_job": 128}

    # Calling again while already pending skips re-enqueue
    bf2 = client.post(
        "/api/v1/dashboard/embeddings/backfill",
        headers=_auth_headers(),
        json={"include_dark": False},
    )
    assert bf2.status_code == 200
    assert bf2.json()["enqueued"] is False

    # Index the light part and clear jobs -> light mode sees 0 missing and does NOT leak dark missing
    light_part_id = light_res["part_ids"][0]
    dark_part_id = dark_res["part_ids"][0]
    assert light_part_id != dark_part_id
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM jobs")
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, ?, ?, ?)",
            (light_part_id, "bge-m3-test", 4, pack_vector([0.25, 0.25, 0.25, 0.25])),
        )

    bf_light_done = client.post(
        "/api/v1/dashboard/embeddings/backfill",
        headers=_auth_headers(),
        json={"include_dark": False},
    )
    assert bf_light_done.status_code == 200
    assert bf_light_done.json()["missing_parts"] == 0
    assert bf_light_done.json()["enqueued"] is False

    # Dark mode sees the 1 missing dark part and enqueues
    bf_dark = client.post(
        "/api/v1/dashboard/embeddings/backfill",
        headers=_auth_headers(),
        json={"include_dark": True},
    )
    assert bf_dark.status_code == 200
    assert bf_dark.json()["missing_parts"] == 1
    assert bf_dark.json()["enqueued"] is True


# ---------------------------------------------------------------------------
# 2. Recent N Days LLM Semantic Reslice API
# ---------------------------------------------------------------------------


def test_reslice_recent_entries_auth_validation_and_filtering(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # Auth guard
    assert client.post("/api/v1/dashboard/entries/reslice-recent", json={}).status_code == 401

    # Validation guard
    assert (
        client.post(
            "/api/v1/dashboard/entries/reslice-recent",
            headers=_auth_headers(),
            json={"days": 0},
        ).status_code
        in (400, 422)
    )
    with pytest.raises(ValidationError) as exc_info:
        svc.dashboard_reslice_recent_entries(days=400)
    assert exc_info.value.code == "invalid_days"

    today = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    d_recent = (today - timedelta(days=3)).isoformat()
    d_old = (today - timedelta(days=90)).isoformat()

    # 1) Recent pure-light rule_split entry -> SHOULD match in light mode
    e_rule = svc.ink(
        target_type="diary",
        occurred_start=f"{d_recent}T09:00:00+08:00",
        segments=[{"content": "最近一条规则切分明区日记", "sensitivity": "light"}],
        server_received_at=f"{d_recent}T09:00:00+08:00",
    )["entry_id"]

    # 2) Recent pure-light llm_split entry -> SHOULD be skipped when only_rule_split=True
    e_llm = svc.ink(
        target_type="diary",
        occurred_start=f"{d_recent}T11:00:00+08:00",
        segments=[{"content": "最近一条已完成 LLM 切分的日记", "sensitivity": "light"}],
        server_received_at=f"{d_recent}T11:00:00+08:00",
    )["entry_id"]

    # 3) Recent pure-light verbatim_bypass entry -> ALWAYS skipped
    e_verb = svc.ink(
        target_type="diary",
        occurred_start=f"{d_recent}T13:00:00+08:00",
        segments=[{"content": "原话直通片段，不要切段", "sensitivity": "light", "verbatim": True}],
        server_received_at=f"{d_recent}T13:00:00+08:00",
    )["entry_id"]

    # 4) Recent dark rule_split entry -> skipped in light mode, matched in dark mode
    e_dark = svc.ink(
        target_type="diary",
        occurred_start=f"{d_recent}T22:00:00+08:00",
        segments=[{"content": "最近一条暗区规则切分日记", "sensitivity": "dark"}],
        server_received_at=f"{d_recent}T22:00:00+08:00",
    )["entry_id"]

    # 5) Old pure-light rule_split entry outside 35-day window -> skipped
    e_old = svc.ink(
        target_type="diary",
        occurred_start=f"{d_old}T10:00:00+08:00",
        segments=[{"content": "九十天前的老日记", "sensitivity": "light"}],
        server_received_at=f"{d_old}T10:00:00+08:00",
    )["entry_id"]

    with svc.db.write_tx() as conn:
        conn.execute("UPDATE parts SET source = 'rule_split' WHERE entry_id IN (?, ?, ?)", (e_rule, e_dark, e_old))
        conn.execute("UPDATE parts SET source = 'llm_split' WHERE entry_id = ?", (e_llm,))
        conn.execute(
            "UPDATE entries SET derivation_status = 'ready' WHERE id IN (?, ?, ?, ?, ?)",
            (e_rule, e_llm, e_verb, e_dark, e_old),
        )
        conn.execute("DELETE FROM jobs")

    # Light mode + only_rule_split=True -> ONLY e_rule matched
    r_light = client.post(
        "/api/v1/dashboard/entries/reslice-recent",
        headers=_auth_headers(),
        json={"days": 35, "include_dark": False, "only_rule_split": True},
    )
    assert r_light.status_code == 200
    body_l = r_light.json()
    assert body_l["ok"] is True
    assert body_l["days"] == 35
    assert body_l["matched_entries"] == 1
    assert body_l["enqueued_jobs"] == 1

    with svc.db.read_conn() as conn:
        jobs = conn.execute(
            "SELECT job_type, dedup_key, payload_json, priority FROM jobs"
        ).fetchall()
        statuses = {
            str(r["id"]): str(r["derivation_status"])
            for r in conn.execute("SELECT id, derivation_status FROM entries").fetchall()
        }
    assert len(jobs) == 1
    assert jobs[0]["job_type"] == "derive_entry"
    assert jobs[0]["dedup_key"] == f"derive_entry:{e_rule}"
    assert jobs[0]["priority"] == 5
    payload = json.loads(jobs[0]["payload_json"])
    assert payload["entry_id"] == e_rule
    assert payload["skip_conflict_check"] is True
    assert statuses[e_rule] == "pending"
    assert statuses[e_llm] == "ready"
    assert statuses[e_verb] == "ready"
    assert statuses[e_dark] == "ready"
    assert statuses[e_old] == "ready"

    # Dark mode + only_rule_split=False -> matches e_rule, e_llm, e_dark (still skips e_verb & e_old)
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM jobs")
    r_dark = client.post(
        "/api/v1/dashboard/entries/reslice-recent",
        headers=_auth_headers(),
        json={"days": 35, "include_dark": True, "only_rule_split": False},
    )
    assert r_dark.status_code == 200
    body_d = r_dark.json()
    assert body_d["matched_entries"] == 3
    assert body_d["enqueued_jobs"] == 3
    with svc.db.read_conn() as conn:
        dedup_keys = {str(r["dedup_key"]) for r in conn.execute("SELECT dedup_key FROM jobs").fetchall()}
    assert dedup_keys == {
        f"derive_entry:{e_rule}",
        f"derive_entry:{e_llm}",
        f"derive_entry:{e_dark}",
    }


# ---------------------------------------------------------------------------
# 3. Duplicate OB Letters Safe Soft-Delete Cleanup
# ---------------------------------------------------------------------------


def test_cleanup_ob_letters_dry_run_soft_delete_and_isolation(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    assert client.post("/api/v1/dashboard/ob/letters/cleanup", json={}).status_code == 401

    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()

    # Normal session diary entry -> MUST NEVER be touched
    e_normal = svc.ink(
        target_type="diary",
        occurred_start=f"{today}T09:00:00+08:00",
        idempotency_key="ob_migrate:session_2026_001",
        meta={"ob_source_layer": "sessions", "tags": ["ob_session"]},
        segments=[{"content": "正常导入的 session 日记，不能删", "sensitivity": "light"}],
        server_received_at=f"{today}T09:00:00+08:00",
    )["entry_id"]

    # Light OB letter via idempotency_key
    e_letter_light_1 = svc.ink(
        target_type="diary",
        occurred_start=f"{today}T10:00:00+08:00",
        idempotency_key="ob_migrate:letter_101",
        meta={"ob_source_layer": "letters", "tags": ["ob_letter"]},
        segments=[{"content": "重复导入的明区 OB 信件 1", "sensitivity": "light"}],
        server_received_at=f"{today}T10:00:00+08:00",
    )["entry_id"]

    # Light OB letter via meta_json only
    e_letter_light_2 = svc.ink(
        target_type="diary",
        occurred_start=f"{today}T11:00:00+08:00",
        meta={"ob_source_layer": "letters"},
        segments=[{"content": "重复导入的明区 OB 信件 2", "sensitivity": "light"}],
        server_received_at=f"{today}T11:00:00+08:00",
    )["entry_id"]

    # Dark OB letter -> invisible to light mode cleanup
    e_letter_dark = svc.ink(
        target_type="diary",
        occurred_start=f"{today}T22:00:00+08:00",
        idempotency_key="ob_migrate:letter_202",
        meta={"ob_source_layer": "letters", "tags": ["ob_letter"]},
        segments=[{"content": "重复导入的暗区 OB 信件", "sensitivity": "dark"}],
        server_received_at=f"{today}T22:00:00+08:00",
    )["entry_id"]

    # Dry-run in light mode sees ONLY the 2 light letters
    dr_light = client.post(
        "/api/v1/dashboard/ob/letters/cleanup",
        headers=_auth_headers(),
        json={"dry_run": True, "include_dark": False},
    )
    assert dr_light.status_code == 200
    body_dl = dr_light.json()
    assert body_dl["ok"] is True
    assert body_dl["dry_run"] is True
    assert body_dl["count"] == 2
    assert {s["entry_id"] for s in body_dl["samples"]} == {e_letter_light_1, e_letter_light_2}

    # Commit cleanup in light mode -> soft-deletes ONLY the 2 light letters into 30-day trash
    run_light = client.post(
        "/api/v1/dashboard/ob/letters/cleanup",
        headers=_auth_headers(),
        json={"dry_run": False, "include_dark": False},
    )
    assert run_light.status_code == 200
    assert run_light.json() == {"ok": True, "dry_run": False, "deleted_count": 2}

    with svc.db.read_conn() as conn:
        rows = {
            str(r["id"]): (r["deleted_at"], r["purge_after"])
            for r in conn.execute("SELECT id, deleted_at, purge_after FROM entries").fetchall()
        }
    # Normal session & dark letter untouched; light letters soft-deleted with purge_after set
    assert rows[e_normal][0] is None
    assert rows[e_letter_dark][0] is None
    assert rows[e_letter_light_1][0] is not None and rows[e_letter_light_1][1] is not None
    assert rows[e_letter_light_2][0] is not None and rows[e_letter_light_2][1] is not None

    # Dark mode dry-run now sees only the remaining 1 dark letter
    dr_dark = client.post(
        "/api/v1/dashboard/ob/letters/cleanup",
        headers=_auth_headers(),
        json={"dry_run": True, "include_dark": True},
    )
    assert dr_dark.status_code == 200
    assert dr_dark.json()["count"] == 1
    assert dr_dark.json()["samples"][0]["entry_id"] == e_letter_dark

    # Commit cleanup in dark mode -> soft-deletes dark letter, normal session still intact
    run_dark = client.post(
        "/api/v1/dashboard/ob/letters/cleanup",
        headers=_auth_headers(),
        json={"dry_run": False, "include_dark": True},
    )
    assert run_dark.status_code == 200
    assert run_dark.json() == {"ok": True, "dry_run": False, "deleted_count": 1}

    with svc.db.read_conn() as conn:
        normal_row = conn.execute(
            "SELECT deleted_at FROM entries WHERE id = ?", (e_normal,)
        ).fetchone()
        dark_row = conn.execute(
            "SELECT deleted_at, purge_after FROM entries WHERE id = ?", (e_letter_dark,)
        ).fetchone()
    assert normal_row is not None and normal_row["deleted_at"] is None
    assert dark_row is not None and dark_row["deleted_at"] is not None and dark_row["purge_after"] is not None


# ---------------------------------------------------------------------------
# 4. OB Preview Resilience (2h TTL + Retry After Failed Commit + Cleanup on Success)
# ---------------------------------------------------------------------------


def test_ob_preview_commit_preserves_on_failure_and_cleans_up_on_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert http_app_mod._OB_PREVIEW_TTL_SECONDS == 7200.0

    svc, client = _make_client(tmp_path)
    app = client.app

    preview_calls: list[dict[str, Any]] = []
    commit_calls: list[dict[str, Any]] = []

    def fake_preview(source_path: str | Path, *, split_mode: str = "rule", include_letters: bool = False) -> dict[str, Any]:
        preview_calls.append({"path": Path(source_path), "split_mode": split_mode, "include_letters": include_letters})
        return {"total_buckets": 1, "routing_counts": {"diary": 1}, "sensitivity_counts": {"light": 1}, "suspected_sensitive_review": []}

    fail_once = {"should_fail": True}

    def fake_commit(
        source_path: str | Path,
        *,
        split_mode: str = "rule",
        force_dark_ids: Any = None,
        force_light_ids: Any = None,
        skip_superseded: bool = False,
        archive_topics: Any = None,
        include_letters: bool = False,
    ) -> dict[str, Any]:
        p = Path(source_path)
        assert p.is_file()
        commit_calls.append({"path": p, "include_letters": include_letters})
        if fail_once["should_fail"]:
            fail_once["should_fail"] = False
            raise ValidationError("Simulated transient failure", code="transient_commit_error")
        return {"ok": True, "imported_count": 1}

    monkeypatch.setattr(svc, "dashboard_ob_preview", fake_preview)
    monkeypatch.setattr(svc, "dashboard_ob_commit", fake_commit)

    # 1) Upload preview (defaults to include_letters=False)
    r_prev = client.post(
        "/api/v1/dashboard/import/ob/preview?filename=sample.json",
        headers={**_auth_headers(), "Content-Type": "application/octet-stream"},
        content=b'[{"id": "b1", "content": "hello"}]',
    )
    assert r_prev.status_code == 200
    preview_id = r_prev.json()["preview_id"]
    assert len(preview_calls) == 1
    assert preview_calls[0]["include_letters"] is False

    tmpdir = app.state.ob_previews[preview_id]["tmpdir"]
    assert tmpdir.is_dir()

    # 2) First commit fails -> preview & tmpdir MUST remain intact for retry
    r_fail = client.post(
        "/api/v1/dashboard/import/ob/commit",
        headers=_auth_headers(),
        json={"preview_id": preview_id},
    )
    assert r_fail.status_code == 400
    assert r_fail.json()["error"]["code"] == "transient_commit_error"
    assert preview_id in app.state.ob_previews
    assert tmpdir.is_dir()
    assert commit_calls[-1]["include_letters"] is False

    # 3) Retry with SAME preview_id succeeds -> preview & tmpdir cleaned up
    r_ok = client.post(
        "/api/v1/dashboard/import/ob/commit",
        headers=_auth_headers(),
        json={"preview_id": preview_id},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert preview_id not in app.state.ob_previews
    assert not tmpdir.exists()


# ---------------------------------------------------------------------------
# 5. Static Audit of dashboard.html
# ---------------------------------------------------------------------------


def test_dashboard_html_maintenance_buttons_and_format_display_part_text() -> None:
    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")

    # Helper to strip leading [YYYY-MM-DD | ...] bracket prefix in Daily drawer only
    assert "function formatDisplayPartText(text, dateStr)" in html
    assert "formatDisplayPartText(p.text, dateStr)" in html
    assert r"^\[\d{4}-\d{2}-\d{2}(?:\s*\|\s*[^\]]{1,80})?\]\s*" in html

    # Embedding coverage line in Settings queue card
    assert "queue.embedding_status" in html
    assert "向量覆盖：" in html
    assert "未配置 Embedding" in html

    # 3 new maintenance buttons + handlers + API endpoints
    assert "补齐缺失向量" in html
    assert "backfillMissingEmbeddings()" in html
    assert "/api/v1/dashboard/embeddings/backfill" in html

    assert "LLM 重切近 35 天" in html
    assert "resliceRecentEntries(35)" in html
    assert "/api/v1/dashboard/entries/reslice-recent" in html

    assert "清理重复 OB 信件" in html
    assert "cleanupDuplicateObLetters()" in html
    assert "/api/v1/dashboard/ob/letters/cleanup" in html
    assert "没有检测到需要清理的重复 OB 信件" in html
