"""Regression tests for 2026-12-30 P0 Dashboard backend fixes (P0-1, P0-2, P0-5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rosemary import dashboard_service as dash
from rosemary.config import RosemaryConfig
from rosemary.errors import ValidationError
from rosemary.http_app import create_app
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_p0_test_token_2026_abcdefghijklmnopqrstuvwxyz"


class _DummyEmbedProvider:
    model_name = "dummy-embed-v1"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]


def _make_client(
    tmp_path: Path,
    *,
    embed_provider=None,
    **config_overrides,
) -> tuple[RosemaryService, TestClient]:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[AUTH_TOKEN],
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
        **config_overrides,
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
# P0-1: dashboard_patch_part bumps entries.version, returns entry_version,
#       and re-enqueues derive_entry iff status was pending/running
# ---------------------------------------------------------------------------


def test_p0_1_patch_part_bumps_version_and_reenqueues_only_when_pending_or_running(
    tmp_path: Path,
) -> None:
    svc, client = _make_client(tmp_path)
    res = svc.ink(
        target_type="diary",
        occurred_start="2026-12-28T10:00:00+08:00",
        segments=[{"content": "今天在阳台晒太阳喝热可可", "sensitivity": "light"}],
    )
    eid = res["entry_id"]

    with svc.db.read_conn() as conn:
        part_id = str(
            conn.execute("SELECT id FROM parts WHERE entry_id = ?", (eid,)).fetchone()["id"]
        )
        # Newly inked entry has derivation_status='pending' and version=1
        ent0 = conn.execute(
            "SELECT version, derivation_status FROM entries WHERE id = ?", (eid,)
        ).fetchone()
        assert int(ent0["version"]) == 1
        assert ent0["derivation_status"] == "pending"

    # 1) Simulate worker currently running -> patch cues must bump version to 2 and re-enqueue derive_entry(expected_version=2)
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entries SET derivation_status = 'running', derivation_attempts = 2 WHERE id = ?",
            (eid,),
        )
        conn.execute("DELETE FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid}",))

    r_cues = client.patch(
        f"/api/v1/dashboard/parts/{part_id}",
        json={"cues": ["热可可", "阳台"], "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_cues.status_code == 200
    body_cues = r_cues.json()
    assert body_cues["entry_version"] == 2
    assert body_cues["cues"] == ["热可可", "阳台"]

    with svc.db.read_conn() as conn:
        ent1 = conn.execute(
            "SELECT version, derivation_status, derivation_attempts FROM entries WHERE id = ?",
            (eid,),
        ).fetchone()
        assert int(ent1["version"]) == 2
        assert ent1["derivation_status"] == "pending"
        assert int(ent1["derivation_attempts"]) == 0
        job1 = conn.execute(
            "SELECT status, payload_json FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{eid}",),
        ).fetchone()
        assert job1 is not None and job1["status"] == "pending"
        assert json.loads(job1["payload_json"])["expected_version"] == 2

    # 2) Mark entry ready and clear jobs -> patch flags must bump version to 3 and MUST NOT re-enqueue derive_entry
    with svc.db.write_tx() as conn:
        conn.execute("UPDATE entries SET derivation_status = 'ready' WHERE id = ?", (eid,))
        conn.execute("DELETE FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid}",))

    r_flag = client.patch(
        f"/api/v1/dashboard/parts/{part_id}",
        json={"keep_longer": True, "is_verbatim": True, "is_playful": True, "include_dark": False},
        headers=_auth_headers(),
    )
    assert r_flag.status_code == 200
    body_flag = r_flag.json()
    assert body_flag["entry_version"] == 3
    assert body_flag["keep_longer"] is True
    assert body_flag["is_verbatim"] is True
    assert body_flag["is_playful"] is True

    with svc.db.read_conn() as conn:
        ent2 = conn.execute(
            "SELECT version, derivation_status FROM entries WHERE id = ?", (eid,)
        ).fetchone()
        assert int(ent2["version"]) == 3
        assert ent2["derivation_status"] == "ready"
        job2 = conn.execute(
            "SELECT * FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid}",)
        ).fetchone()
        assert job2 is None


# ---------------------------------------------------------------------------
# P0-2: dashboard_manual_slice preserves raw_segments_json, keeps light parts
#       light in mixed night view, preserves untouched segments, inherits
#       flags/allow_resurface/superseded_at, and enqueues backfill_embeddings
# ---------------------------------------------------------------------------


def test_p0_2_manual_slice_preserves_raw_sensitivity_flags_supersession_and_backfills(
    tmp_path: Path,
) -> None:
    svc, client = _make_client(tmp_path, embed_provider=_DummyEmbedProvider())
    res = svc.ink(
        target_type="diary",
        occurred_start="2026-12-28T22:00:00+08:00",
        segments=[
            {
                "content": "明区前半句买了草莓蛋糕，明区后半句拍了晚霞",
                "sensitivity": "light",
                "keep_longer": True,
                "verbatim": True,
                "playful": True,
            },
            {
                "content": "暗区原话保留不动绝对不被破坏",
                "sensitivity": "dark",
            },
        ],
    )
    eid = res["entry_id"]

    with svc.db.read_conn() as conn:
        raw_before = conn.execute(
            "SELECT raw_segments_json, content_sha256 FROM entries WHERE id = ?", (eid,)
        ).fetchone()
        segs_before = json.loads(raw_before["raw_segments_json"])
        light_seg_id = segs_before[0]["seg_id"]
        dark_seg_id = segs_before[1]["seg_id"]

        light_part = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ? AND seg_id = ?", (eid, light_seg_id)
        ).fetchone()
        dark_part = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ? AND seg_id = ?", (eid, dark_seg_id)
        ).fetchone()
        light_pid = str(light_part["id"])
        dark_pid = str(dark_part["id"])

    # Mark light part muted (allow_resurface=0) & superseded, attach cue/embedding to untouched dark part
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            UPDATE parts
            SET allow_resurface = 0,
                superseded_at = '2026-12-29T00:00:00+08:00',
                superseded_by_part_id = 'prt_newer_001',
                supersede_reason = 'conflict_resolved'
            WHERE id = ?
            """,
            (light_pid,),
        )
        conn.execute(
            "UPDATE parts SET cues_json = ? WHERE id = ?",
            (json.dumps(["暗区线索"], ensure_ascii=False), dark_pid),
        )
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, ?, ?, ?)",
            (dark_pid, "dummy-embed-v1", 4, b"\x00" * 16),
        )

    # Night mixed view (include_dark=True, dark_only=False): slice only the light segment via HTTP segment_slices
    r_slice = client.post(
        f"/api/v1/dashboard/entries/{eid}/manual-slice",
        json={
            "segment_slices": [
                {"seg_id": light_seg_id, "text": "明区前半句买了草莓蛋糕"},
                {"seg_id": light_seg_id, "text": "明区后半句拍了晚霞"},
            ],
            "include_dark": True,
            "dark_only": False,
            "expected_version": 1,
        },
        headers=_auth_headers(),
    )
    assert r_slice.status_code == 200
    sliced = r_slice.json()
    assert sliced["version"] == 2
    assert len(sliced["parts"]) == 3

    light_out = [p for p in sliced["parts"] if p["seg_id"] == light_seg_id]
    dark_out = [p for p in sliced["parts"] if p["seg_id"] == dark_seg_id]
    assert len(light_out) == 2
    assert len(dark_out) == 1

    # Light slices MUST stay light (not forced to dark!), inherit flags & allow_resurface=False
    for p in light_out:
        assert p["sensitivity"] == "light"
        assert p["keep_longer"] is True
        assert p["is_verbatim"] is True
        assert p["is_playful"] is True
        assert p["allow_resurface"] is False
        assert p["source"] == "rule_split"

    # Untouched dark part must remain the exact same row with cues & embedding intact
    assert dark_out[0]["part_id"] == dark_pid
    assert dark_out[0]["sensitivity"] == "dark"
    assert dark_out[0]["cues"] == ["暗区线索"]

    with svc.db.read_conn() as conn:
        raw_after = conn.execute(
            "SELECT raw_segments_json, content_sha256 FROM entries WHERE id = ?", (eid,)
        ).fetchone()
        assert raw_after["raw_segments_json"] == raw_before["raw_segments_json"]
        assert raw_after["content_sha256"] == raw_before["content_sha256"]

        # Superseded_at preserved on both new light parts via uniform_by_seg
        light_rows = conn.execute(
            "SELECT superseded_at, superseded_by_part_id, supersede_reason, part_index FROM parts WHERE entry_id = ? AND seg_id = ? ORDER BY part_index ASC",
            (eid, light_seg_id),
        ).fetchall()
        assert [int(r["part_index"]) for r in light_rows] == [0, 1]
        for r in light_rows:
            assert r["superseded_at"] == "2026-12-29T00:00:00+08:00"
            assert r["superseded_by_part_id"] == "prt_newer_001"
            assert r["supersede_reason"] == "conflict_resolved"

        dark_row = conn.execute(
            "SELECT part_index FROM parts WHERE id = ?", (dark_pid,)
        ).fetchone()
        assert int(dark_row["part_index"]) == 2
        assert (
            conn.execute("SELECT 1 FROM part_embeddings WHERE part_id = ?", (dark_pid,)).fetchone()
            is not None
        )

        # backfill_embeddings job enqueued at priority 0
        bf_job = conn.execute(
            "SELECT job_type, status, priority FROM jobs WHERE dedup_key = 'backfill_embeddings:all'"
        ).fetchone()
        assert bf_job is not None
        assert bf_job["job_type"] == "backfill_embeddings"
        assert bf_job["status"] == "pending"
        assert int(bf_job["priority"]) == 0


def test_p0_2_legacy_slices_rejects_ambiguous_mixed_slice(tmp_path: Path) -> None:
    svc, _ = _make_client(tmp_path)
    res = svc.ink(
        target_type="diary",
        occurred_start="2026-12-28T23:00:00+08:00",
        segments=[
            {"content": "明区内容甲", "sensitivity": "light"},
            {"content": "暗区内容乙", "sensitivity": "dark"},
        ],
    )
    eid = res["entry_id"]

    with pytest.raises(ValidationError) as exc_info:
        dash.dashboard_manual_slice(
            svc,
            entry_id=eid,
            slices=["跨段拼出来的未知文本"],
            include_dark=True,
            dark_only=False,
        )
    assert exc_info.value.code == "ambiguous_mixed_slice"


# ---------------------------------------------------------------------------
# P0-5: Legacy dark-locked topic bucket with historical light parts
# ---------------------------------------------------------------------------


def test_p0_5_legacy_dark_bucket_with_light_parts_normalized_in_bucket_and_search(
    tmp_path: Path,
) -> None:
    svc, client = _make_client(tmp_path)
    res = svc.ink(
        target_type="topic",
        target_id="topic:legacy-mixed-bucket",
        title="历史暗区锁死桶",
        category="note",
        segments=[{"content": "历史遗留明区独有关键词星尘秘语", "sensitivity": "light"}],
    )
    doc_id = res["doc_id"]
    eid = res["entry_id"]

    # Simulate legacy DB state: topic upgraded to fixed_sensitivity='dark', while old entry/part still marked light
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE documents SET fixed_sensitivity = 'dark' WHERE id = ?",
            (doc_id,),
        )
        part_id = str(
            conn.execute("SELECT id FROM parts WHERE entry_id = ?", (eid,)).fetchone()["id"]
        )

    # 1) dashboard_get_bucket in dark_only mode must return the bucket with normalized dark sensitivity
    r_bucket = client.get(
        f"/api/v1/dashboard/buckets/{doc_id}?include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    assert r_bucket.status_code == 200
    bdata = r_bucket.json()
    assert len(bdata["entries"]) == 1
    assert bdata["entries"][0]["has_dark"] is True
    assert bdata["entries"][0]["parts"][0]["sensitivity"] == "dark"
    assert bdata["entries"][0]["raw_segments"][0]["sensitivity"] == "dark"

    # 2) dashboard_search in dark_only=true must find it (via recall/substring/part_id/entry_id) and report sensitivity='dark'
    r_search_kw = client.get(
        "/api/v1/dashboard/search?q=星尘秘语&include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    assert r_search_kw.status_code == 200
    kw_hits = [h for h in r_search_kw.json()["hits"] if h.get("doc_id") == doc_id]
    assert len(kw_hits) >= 1
    assert all(h["sensitivity"] == "dark" for h in kw_hits)

    r_search_pid = client.get(
        f"/api/v1/dashboard/search?q={part_id}&include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    assert r_search_pid.status_code == 200
    pid_hits = [h for h in r_search_pid.json()["hits"] if h.get("part_id") == part_id]
    assert len(pid_hits) == 1
    assert pid_hits[0]["sensitivity"] == "dark"

    r_search_eid = client.get(
        f"/api/v1/dashboard/search?q={eid}&include_dark=true&dark_only=true",
        headers=_auth_headers(),
    )
    assert r_search_eid.status_code == 200
    eid_hits = [h for h in r_search_eid.json()["hits"] if h.get("entry_id") == eid]
    assert len(eid_hits) == 1
    assert eid_hits[0]["sensitivity"] == "dark"

    # 3) Light mode (include_dark=false) must strictly hide it
    r_search_light = client.get(
        "/api/v1/dashboard/search?q=星尘秘语&include_dark=false",
        headers=_auth_headers(),
    )
    assert r_search_light.status_code == 200
    assert all(h.get("doc_id") != doc_id for h in r_search_light.json()["hits"])


def test_p0_2_manual_slice_topic_dark_upgrade_does_not_double_bump_version(
    tmp_path: Path,
) -> None:
    svc, client = _make_client(tmp_path)
    first = svc.ink(
        target_type="topic",
        target_id="topic:upgrade-version-check",
        title="待升暗主题桶",
        category="note",
        segments=[{"content": "旧明区条目内容", "sensitivity": "light"}],
    )
    second = svc.ink(
        target_type="topic",
        target_id="topic:upgrade-version-check",
        title="待升暗主题桶",
        category="note",
        segments=[{"content": "第二条明区前半段，第二条明区后半段", "sensitivity": "light"}],
    )
    doc_id = first["doc_id"]
    old_eid = first["entry_id"]
    target_eid = second["entry_id"]

    with svc.db.read_conn() as conn:
        segs = json.loads(
            conn.execute(
                "SELECT raw_segments_json FROM entries WHERE id = ?", (target_eid,)
            ).fetchone()["raw_segments_json"]
        )
        target_seg_id = segs[0]["seg_id"]

    r_slice = client.post(
        f"/api/v1/dashboard/entries/{target_eid}/manual-slice",
        json={
            "segment_slices": [
                {"seg_id": target_seg_id, "text": "第二条明区前半段"},
                {"seg_id": target_seg_id, "text": "第二条明区后半段"},
            ],
            "sensitivity": "dark",
            "include_dark": True,
            "expected_version": 1,
        },
        headers=_auth_headers(),
    )
    assert r_slice.status_code == 200
    body = r_slice.json()
    assert body["version"] == 2

    with svc.db.read_conn() as conn:
        doc_row = conn.execute(
            "SELECT fixed_sensitivity FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        assert doc_row["fixed_sensitivity"] == "dark"

        target_ent = conn.execute(
            "SELECT version, has_dark FROM entries WHERE id = ?", (target_eid,)
        ).fetchone()
        assert int(target_ent["version"]) == body["version"] == 2
        assert int(target_ent["has_dark"]) == 1

        old_ent = conn.execute(
            "SELECT has_dark FROM entries WHERE id = ?", (old_eid,)
        ).fetchone()
        assert int(old_ent["has_dark"]) == 1
        old_parts = conn.execute(
            "SELECT sensitivity FROM parts WHERE entry_id = ? AND deleted_at IS NULL",
            (old_eid,),
        ).fetchall()
        assert old_parts and all(r["sensitivity"] == "dark" for r in old_parts)
