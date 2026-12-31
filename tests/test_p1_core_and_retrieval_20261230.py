"""Regression tests for P1 core fixes and retrieval foundation patches (2026-12-30 audit)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from rosemary.cli import main as cli_main
from rosemary.config import RosemaryConfig
from rosemary.date_hints import extract_explicit_past_date
from rosemary.errors import PermissionDeniedError
from rosemary.providers import EmbeddingProvider
from rosemary.service import FTS_TOKENIZER_VERSION, RosemaryService
from rosemary.worker import DerivationWorker


class _StubEmbedProvider(EmbeddingProvider):
    model_name = "stub-embed-v1"
    dim = 4

    def __init__(self, *, fail_if_called: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail_if_called = fail_if_called

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.fail_if_called:
            raise AssertionError("embed_texts should NOT be called")
        self.calls.append(list(texts))
        out: list[list[float]] = []
        for t in texts:
            if "咖啡" in t or "拿铁" in t:
                out.append([1.0, 0.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0, 0.0])
        return out


def _make_service(
    tmp_path: Path,
    *,
    day_cutoff: str = "04:00",
    allow_external_dark_derivation: bool = False,
    embed_provider: EmbeddingProvider | None = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        backup_dir=tmp_path / "backups",
        user_tz="Asia/Shanghai",
        day_cutoff=day_cutoff,
        allow_external_dark_derivation=allow_external_dark_derivation,
    )
    return RosemaryService(cfg, embed_provider=embed_provider)


# ---------------------------------------------------------------------------
# P1-1: _mend_restore re-enqueues derive_entry & set_sensitivity(dark->light)
#       enqueues backfill_embeddings
# ---------------------------------------------------------------------------


def test_p1_1_restore_requeues_non_ready_entries_and_skips_ready(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    now_str = "2026-12-30T10:00:00+08:00"

    # Entry A: pending (soft-deleted before worker runs)
    e_pending = svc.ink(
        "diary",
        [{"content": "还没派生就被删掉的日记条目。", "sensitivity": "light"}],
        occurred_start=now_str,
        enqueue_summary=False,
    )
    eid_pending = e_pending["entry_id"]

    # Entry B: already ready
    e_ready = svc.ink(
        "diary",
        [{"content": "已经派生完成的日记条目。", "sensitivity": "light"}],
        occurred_start="2026-12-30T11:00:00+08:00",
        enqueue_summary=False,
    )
    eid_ready = e_ready["entry_id"]
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entries SET derivation_status = 'ready' WHERE id = ?",
            (eid_ready,),
        )
        conn.execute("DELETE FROM jobs WHERE dedup_key = ?", (f"derive_entry:{eid_ready}",))
        # Simulate entry A stuck in failed with attempts=2
        conn.execute(
            "UPDATE entries SET derivation_status = 'failed', derivation_attempts = 2, derivation_error = 'timeout' WHERE id = ?",
            (eid_pending,),
        )

    # Soft delete both entries (deletes pending/failed derive_entry jobs)
    svc.mend("soft_delete", entry_id=eid_pending, reason="误删测试", now=now_str)
    svc.mend("soft_delete", entry_id=eid_ready, reason="误删测试", now=now_str)

    # Restore pending/failed entry -> must reset to pending (attempts=0) & enqueue derive_entry
    svc.mend("restore", entry_id=eid_pending, now="2026-12-30T10:05:00+08:00")
    with svc.db.read_conn() as conn:
        row_a = conn.execute(
            "SELECT derivation_status, derivation_attempts, derivation_error, version FROM entries WHERE id = ?",
            (eid_pending,),
        ).fetchone()
        job_a = conn.execute(
            "SELECT job_type, status, payload_json FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{eid_pending}",),
        ).fetchone()
    assert row_a["derivation_status"] == "pending"
    assert int(row_a["derivation_attempts"]) == 0
    assert row_a["derivation_error"] is None
    assert job_a is not None
    assert job_a["status"] == "pending"
    assert json.loads(job_a["payload_json"]) == {
        "entry_id": eid_pending,
        "expected_version": int(row_a["version"]),
    }

    # Restore already-ready entry -> must stay ready and NOT enqueue derive_entry
    svc.mend("restore", entry_id=eid_ready, now="2026-12-30T10:06:00+08:00")
    with svc.db.read_conn() as conn:
        row_b = conn.execute(
            "SELECT derivation_status FROM entries WHERE id = ?",
            (eid_ready,),
        ).fetchone()
        job_b = conn.execute(
            "SELECT id FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{eid_ready}",),
        ).fetchone()
    assert row_b["derivation_status"] == "ready"
    assert job_b is None

    # Whole-document soft_delete + restore also re-enqueues non-ready entries
    e_doc = svc.ink(
        "topic",
        [{"content": "整本软删恢复测试条目。", "sensitivity": "light"}],
        target_id="topic:restore-doc-test",
        title="恢复测试桶",
        occurred_start=now_str,
    )
    doc_id = e_doc["doc_id"]
    doc_eid = e_doc["entry_id"]
    conf = svc.mend("soft_delete", doc_id=doc_id, reason="整本软删", now=now_str)
    svc.mend(
        "soft_delete",
        doc_id=doc_id,
        reason="整本软删",
        confirm_token=conf["confirm_token"],
        now=now_str,
    )
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT id FROM jobs WHERE dedup_key = ?", (f"derive_entry:{doc_eid}",)).fetchone() is None

    svc.mend("restore", doc_id=doc_id, now="2026-12-30T10:10:00+08:00")
    with svc.db.read_conn() as conn:
        doc_job = conn.execute(
            "SELECT status, payload_json FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{doc_eid}",),
        ).fetchone()
    assert doc_job is not None
    assert doc_job["status"] == "pending"


def test_p1_1_declassify_dark_to_light_enqueues_backfill_embeddings(tmp_path: Path) -> None:
    embed = _StubEmbedProvider()
    svc = _make_service(
        tmp_path,
        allow_external_dark_derivation=False,
        embed_provider=embed,
    )
    res = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "原本在暗区后来解密的一段日常。", "sensitivity": "dark"}],
        occurred_start="2026-12-30T21:00:00+08:00",
        enqueue_summary=False,
    )
    eid = res["entry_id"]
    # Mark ready so set_sensitivity doesn't just requeue derive_entry
    with svc.db.write_tx() as conn:
        conn.execute("UPDATE entries SET derivation_status = 'ready' WHERE id = ?", (eid,))
        conn.execute("DELETE FROM jobs")

    # Two-stage declassify dark -> light
    step1 = svc.mend(
        "set_sensitivity",
        entry_id=eid,
        sensitivity="light",
        confirm_declassify=True,
        include_dark=True,
        reason="改为明区",
        now="2026-12-30T21:05:00+08:00",
    )
    svc.mend(
        "set_sensitivity",
        entry_id=eid,
        sensitivity="light",
        confirm_declassify=True,
        confirm_token=step1["confirm_token"],
        include_dark=True,
        reason="改为明区",
        now="2026-12-30T21:05:10+08:00",
    )

    with svc.db.read_conn() as conn:
        bf_job = conn.execute(
            "SELECT job_type, status, priority FROM jobs WHERE dedup_key = 'backfill_embeddings:all'"
        ).fetchone()
    assert bf_job is not None
    assert bf_job["job_type"] == "backfill_embeddings"
    assert bf_job["status"] == "pending"
    assert int(bf_job["priority"]) == 0


# ---------------------------------------------------------------------------
# P1-3: _mend_patch_entry guards mixed-dark entries when include_dark=False
# ---------------------------------------------------------------------------


def test_p1_3_patch_entry_blocks_mixed_dark_without_include_dark(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    mixed = svc.ink(
        "diary",
        [
            {"seg_id": "s_light", "content": "下午去买了一杯美式。", "sensitivity": "light"},
            {"seg_id": "s_dark", "content": "深夜私密记录不可被明区覆盖。", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-30T15:00:00+08:00",
        enqueue_summary=False,
    )
    with pytest.raises(PermissionDeniedError) as exc:
        svc.mend(
            "patch_entry",
            entry_id=mixed["entry_id"],
            expected_version=1,
            patches=[{"old_text": "美式", "new_text": "拿铁"}],
            include_dark=False,
        )
    assert exc.value.code == "dark_access_required"

    # With include_dark=True, patch_entry succeeds normally
    patched = svc.mend(
        "patch_entry",
        entry_id=mixed["entry_id"],
        expected_version=1,
        patches=[{"old_text": "美式", "new_text": "拿铁"}],
        include_dark=True,
    )
    assert patched["version"] == 2
    entry = svc.leaf("get_entry", entry_id=mixed["entry_id"], include_dark=True)["entry"]
    assert "拿铁" in entry["segments"][0]["content"]
    assert entry["segments"][1]["content"] == "深夜私密记录不可被明区覆盖。"


# ---------------------------------------------------------------------------
# P1-5: reminders.due_at normalized to user_tz & date_hints d <= cut
# ---------------------------------------------------------------------------


def test_p1_5_reminder_due_at_normalized_to_user_tz_and_date_hints_inclusive_cutoff(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    rem_utc = svc.remind(
        "upsert",
        title="跨时区UTC提醒",
        due_at="2026-05-01T22:00:00Z",
        now="2026-05-01T10:00:00+08:00",
    )["reminder"]
    assert rem_utc["due_at"] == "2026-05-02T06:00:00+08:00"

    rem_jp = svc.remind(
        "upsert",
        title="跨时区东京提醒",
        due_at="2026-05-02T09:00:00+09:00",
        now="2026-05-01T10:00:00+08:00",
    )["reminder"]
    assert rem_jp["due_at"] == "2026-05-02T08:00:00+08:00"

    # date_hints: cutoff_date itself is inclusive, while reference_date itself is still excluded
    assert (
        extract_explicit_past_date(
            "2026-12-09 那天聊了什么",
            reference_date=date(2026, 12, 13),
            cutoff_date=date(2026, 12, 9),
        )
        == "2026-12-09"
    )
    assert (
        extract_explicit_past_date(
            "2026-12-10 那天聊了什么",
            reference_date=date(2026, 12, 13),
            cutoff_date=date(2026, 12, 9),
        )
        is None
    )
    assert (
        extract_explicit_past_date(
            "2026-12-13 今天的事",
            reference_date=date(2026, 12, 13),
            cutoff_date=None,
        )
        is None
    )


# ---------------------------------------------------------------------------
# P1-6: recurrence change resets anchor_due_at & wake(record_wake_state=False)
# ---------------------------------------------------------------------------


def test_p1_6_recurrence_change_resets_anchor_due_at(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    rem = svc.remind(
        "upsert",
        title="换滤芯",
        due_at="2026-01-01T09:00:00+08:00",
        recurrence="weekly",
        now="2026-01-01T08:00:00+08:00",
    )["reminder"]
    rem_id = rem["id"]

    # Complete once -> due_at advances to 2026-01-08, anchor_due_at remains 2026-01-01
    c1 = svc.remind("complete", reminder_id=rem_id, now="2026-01-01T10:00:00+08:00")
    assert c1["next_due_at"] == "2026-01-08T09:00:00+08:00"
    assert c1["reminder"]["anchor_due_at"] == "2026-01-01T09:00:00+08:00"

    # Change recurrence to every_n_days=10 WITHOUT resending due_at -> anchor must reset to 2026-01-08
    upd = svc.remind(
        "upsert",
        reminder_id=rem_id,
        recurrence="every_n_days",
        recurrence_interval=10,
        now="2026-01-02T10:00:00+08:00",
    )["reminder"]
    assert upd["due_at"] == "2026-01-08T09:00:00+08:00"
    assert upd["anchor_due_at"] == "2026-01-08T09:00:00+08:00"

    # Completing on 2026-01-08 advances by 10 days from 2026-01-08 -> 2026-01-18
    c2 = svc.remind("complete", reminder_id=rem_id, now="2026-01-08T10:00:00+08:00")
    assert c2["next_due_at"] == "2026-01-18T09:00:00+08:00"


def test_p1_6_wake_preview_does_not_overwrite_cross_day_state(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, day_cutoff="04:00")

    # Real session wakes on 2026-12-29
    svc.wake(mode="day", now="2026-12-29T23:30:00+08:00", lazy_seal=False)

    # Dashboard preview wakes after day_cutoff on 2026-12-30 with record_wake_state=False
    svc.wake(mode="day", now="2026-12-30T05:00:00+08:00", lazy_seal=False, record_wake_state=False)

    # Old session inks after day_cutoff -> MUST still receive cross_day_reminder!
    ink_res = svc.ink(
        "diary",
        [{"content": "熬夜聊完归档一下。", "sensitivity": "light"}],
        server_received_at="2026-12-30T05:10:00+08:00",
        enqueue_summary=False,
    )
    assert ink_res["cross_day_reminder"] is not None
    assert "2026-12-29" in ink_res["cross_day_reminder"]


# ---------------------------------------------------------------------------
# P1-8: postcard(write) accepts include_dark
# ---------------------------------------------------------------------------


def test_p1_8_postcard_write_accepts_include_dark(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    res = svc.postcard(
        "write",
        channel="talk",
        content="夜晚暗区明信片交接",
        sensitivity="dark",
        include_dark=True,
        now="2026-12-30T23:00:00+08:00",
    )
    assert res["postcard"]["sensitivity"] == "dark"
    assert res["postcard"]["channel"] == "talk"

    # Also remains allowed with include_dark=False (consistent with bookmark/remind)
    res2 = svc.postcard(
        "write",
        channel="talk",
        content="暗区明信片不传include_dark也能写",
        sensitivity="dark",
        include_dark=False,
        now="2026-12-30T23:05:00+08:00",
    )
    assert res2["postcard"]["sensitivity"] == "dark"


# ---------------------------------------------------------------------------
# Part 3.1: FTS year/month tokens, bitemporal date_to superseded recall,
#           rebuild_fts() & CLI rebuild-fts
# ---------------------------------------------------------------------------


def test_part3_fts_date_tokens_for_year_and_month_queries(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    # Content intentionally omits any year/month text
    e_nov = svc.ink(
        "diary",
        [{"content": "去植物园看了银杏叶，喝了热栗子拿铁。", "sensitivity": "light"}],
        occurred_start="2025-11-18T15:00:00+08:00",
        enqueue_summary=False,
    )
    e_may = svc.ink(
        "diary",
        [{"content": "买了一把新的机械键盘，手感很脆。", "sensitivity": "light"}],
        occurred_start="2025-05-06T20:00:00+08:00",
        enqueue_summary=False,
    )

    for q in ("2025年11月", "2025-11", "11月"):
        hits = svc.recall(query=q)["results"]
        assert any(h["entry_id"] == e_nov["entry_id"] for h in hits), f"FTS query {q!r} missed Nov entry"

    for q in ("5月", "05月", "2025-05"):
        hits = svc.recall(query=q)["results"]
        assert any(h["entry_id"] == e_may["entry_id"] for h in hits), f"FTS query {q!r} missed May entry"

    # Worker derivation preserves date tokens too
    worker = DerivationWorker(svc)
    worker.run_once(now="2025-11-18T15:05:00+08:00")
    hits_after_worker = svc.recall(query="2025年11月")["results"]
    assert any(h["entry_id"] == e_nov["entry_id"] for h in hits_after_worker)


def test_part3_bitemporal_date_to_recalls_superseded_in_fts_and_vector(tmp_path: Path) -> None:
    embed = _StubEmbedProvider()
    svc = _make_service(tmp_path, embed_provider=embed)

    e_old = svc.ink(
        "diary",
        [{"content": "那时候每天早上都喝冰美式咖啡。", "sensitivity": "light"}],
        occurred_start="2025-11-10T09:00:00+08:00",
        enqueue_summary=False,
    )
    old_pid = e_old["part_ids"][0]

    # Run worker to populate embeddings, then mark old part superseded on 2026-02-01
    worker = DerivationWorker(svc, embed_provider=embed)
    worker.drain()
    with svc.db.write_tx() as conn:
        latest_pid = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ? AND deleted_at IS NULL LIMIT 1",
            (e_old["entry_id"],),
        ).fetchone()["id"]
        conn.execute(
            "UPDATE parts SET superseded_at = '2026-02-01T10:00:00+08:00', supersede_reason = '改喝热茶' WHERE id = ?",
            (latest_pid,),
        )
    assert old_pid

    # 1. Default recall (no date_to) excludes superseded part
    assert svc.recall(query="咖啡")["results"] == []

    # 2. Historical date_to BEFORE supersession date -> returns the part (FTS + vector)
    hist_fts = svc.recall(query="咖啡", date_to="2025-12-31")
    assert any(h["entry_id"] == e_old["entry_id"] for h in hist_fts["results"])

    # Vector-only query ("拿铁" not in text, but stub embed maps both "咖啡" and "拿铁" to [1,0,0,0])
    hist_vec = svc.recall(query="拿铁", date_to="2025-12-31", min_vector_similarity=0.5)
    assert hist_vec["used_vector"] is True
    assert any(h["entry_id"] == e_old["entry_id"] for h in hist_vec["results"])

    # 3. date_to AFTER supersession date -> still excluded
    after_sup = svc.recall(query="咖啡", date_to="2026-02-10")
    assert after_sup["results"] == []


def test_part3_rebuild_fts_and_cli_no_external_api(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    embed_guard = _StubEmbedProvider(fail_if_called=True)
    svc = _make_service(tmp_path, embed_provider=embed_guard)
    e = svc.ink(
        "diary",
        [{"content": "在海边看了一场落日。", "sensitivity": "light"}],
        occurred_start="2025-08-14T19:00:00+08:00",
        enqueue_summary=False,
    )
    pid = e["part_ids"][0]

    # Simulate legacy FTS index lacking date tokens and old/missing fts_tokenizer_version
    with svc.db.write_tx() as conn:
        conn.execute("DELETE FROM parts_fts")
        conn.execute(
            "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
            (pid, svc.tokenizer.tokenize_for_fts("在海边看了一场落日。")),
        )
        conn.execute("DELETE FROM system_meta WHERE key = 'fts_tokenizer_version'")

    assert svc.recall(query="2025年8月")["results"] == []

    # Direct service.rebuild_fts()
    res = svc.rebuild_fts(now="2026-12-30T12:00:00+08:00")
    assert res == {"rebuilt_parts": 1, "fts_tokenizer_version": FTS_TOKENIZER_VERSION}
    assert any(h["entry_id"] == e["entry_id"] for h in svc.recall(query="2025年8月")["results"])
    with svc.db.read_conn() as conn:
        meta = conn.execute(
            "SELECT value FROM system_meta WHERE key = 'fts_tokenizer_version'"
        ).fetchone()
    assert meta is not None and meta["value"] == FTS_TOKENIZER_VERSION

    # CLI `rosemary rebuild-fts`
    exit_code = cli_main(["--db", str(tmp_path / "rosemary.db"), "rebuild-fts"])
    assert exit_code == 0
    captured = capsys.readouterr()
    cli_payload = json.loads(captured.out)
    assert cli_payload["rebuilt_parts"] == 1
    assert cli_payload["fts_tokenizer_version"] == FTS_TOKENIZER_VERSION
