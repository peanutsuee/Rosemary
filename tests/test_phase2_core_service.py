"""Phase 2 unit tests: Core Service Layer (ink, leaf, mend, zero-window guard, ratchet, trash/purge)."""

from __future__ import annotations

import json
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rosemary.config import RosemaryConfig
from rosemary.errors import (
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    RosemaryError,
    ValidationError,
)
from rosemary.service import RosemaryService
from rosemary.time_utils import iso_week_key, parse_iso
from rosemary.tokenizer import ChineseTokenizer, escape_fts_query, tokenize_for_fts


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "rosemary.db",
    user_tz: str = "Asia/Shanghai",
    day_cutoff: str = "00:00",
    trash_retention_days: int = 30,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz=user_tz,
        day_cutoff=day_cutoff,
        trash_retention_days=trash_retention_days,
    )
    return RosemaryService(cfg)


# ---------------------------------------------------------------------------
# 1. Errors & Tokenizer tests
# ---------------------------------------------------------------------------


def test_error_hierarchy_and_serialization() -> None:
    err_v = ValidationError("bad input", code="bad_field", details={"field": "segments"})
    err_p = PermissionDeniedError("forbidden")
    err_n = NotFoundError("missing")
    err_c = ConflictError("stale version", details={"expected": 1, "actual": 2})

    assert isinstance(err_v, RosemaryError)
    assert err_v.status_code == 400
    assert err_p.status_code == 403
    assert err_n.status_code == 404
    assert err_c.status_code == 409
    assert err_v.to_dict() == {
        "code": "bad_field",
        "message": "bad input",
        "status_code": 400,
        "details": {"field": "segments"},
    }


def test_tokenizer_custom_dict_bigrams_and_fts_escape(tmp_path: Path) -> None:
    tok = ChineseTokenizer(custom_terms=["迷迭香库"], isolated=True)
    assert "迷迭香库" in tok.custom_terms
    tokens = tok.tokenize("今天在迷迭香库写了Rosemary检索测试")
    assert "迷迭香库" in tokens
    # Contiguous CJK 2-gram supplement ensures cross-boundary 2-char queries match
    assert "迭香" in tokens
    assert "rosemary" in tokens

    # Real SQLite FTS5 MATCH validation against nasty inputs
    svc = _make_service(tmp_path)
    res = svc.ink(
        "diary",
        [{"content": "今天在迷迭香记忆库完成了分词与FTS5测试", "sensitivity": "light"}],
        server_received_at="2026-12-09T20:00:00+08:00",
    )
    assert len(res["part_ids"]) == 1

    with svc.db.read_conn() as conn:
        # 2-gram substring search succeeds via FTS5 unicode61
        q_bigram = escape_fts_query("迭香")
        hits = conn.execute(
            "SELECT part_id FROM parts_fts WHERE parts_fts MATCH ?",
            (q_bigram,),
        ).fetchall()
        assert [r["part_id"] for r in hits] == res["part_ids"]

        # Nasty FTS5 syntax / operators never raise OperationalError
        nasty_queries = [
            'foo:bar -baz* "unclosed',
            "AND OR NOT NEAR/3",
            "迷迭香 (记忆库) ^test+1",
            "col:val [bracket] {brace}",
        ]
        for raw_q in nasty_queries:
            safe_q = escape_fts_query(raw_q)
            assert safe_q != ""
            conn.execute("SELECT part_id FROM parts_fts WHERE parts_fts MATCH ?", (safe_q,)).fetchall()

        # Pure punctuation returns empty string
        assert escape_fts_query("*** --- ::: () []") == ""
        assert tokenize_for_fts("迷迭香") != ""


# ---------------------------------------------------------------------------
# 2. ink: deduplication, boot protection, topic reactivation, wordlist floor
# ---------------------------------------------------------------------------


def test_ink_idempotency_conflict_and_5min_dedup(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    t0 = "2026-12-09T14:00:00+08:00"
    segs = [
        {"content": "今天喝了热拿铁", "sensitivity": "light", "verbatim": True},
        {"content": "下午写了核心服务层", "sensitivity": "light"},
    ]

    first = svc.ink(
        "diary",
        segs,
        idempotency_key="req-001",
        server_received_at=t0,
    )
    assert first["deduplicated"] is False
    assert first["seq"] == 1
    assert first["version"] == 1
    assert first["diary_date"] == "2026-12-09"

    # Verify verbatim_bypass vs raw_fallback parts & derive_entry job
    with svc.db.read_conn() as conn:
        parts = conn.execute(
            "SELECT seg_id, source, is_verbatim FROM parts WHERE entry_id = ? ORDER BY part_index",
            (first["entry_id"],),
        ).fetchall()
        assert [(p["source"], p["is_verbatim"]) for p in parts] == [
            ("verbatim_bypass", 1),
            ("raw_fallback", 0),
        ]
        job = conn.execute(
            "SELECT job_type, payload_json, status FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{first['entry_id']}",),
        ).fetchone()
        assert job is not None
        assert job["status"] == "pending"
        assert json.loads(job["payload_json"])["expected_version"] == 1

    # 1. Same idempotency_key + same content -> deduplicated
    dup_idem = svc.ink(
        "diary",
        segs,
        idempotency_key="req-001",
        server_received_at="2026-12-09T14:01:00+08:00",
    )
    assert dup_idem["deduplicated"] is True
    assert dup_idem["entry_id"] == first["entry_id"]

    # 2. Same idempotency_key + DIFFERENT content -> 409 ConflictError (never silently swallowed!)
    with pytest.raises(ConflictError) as exc_info:
        svc.ink(
            "diary",
            [{"content": "完全不同的内容", "sensitivity": "light"}],
            idempotency_key="req-001",
            server_received_at="2026-12-09T14:01:30+08:00",
        )
    assert exc_info.value.status_code == 409

    # 3. 5-minute window fingerprint dedup (no idempotency_key, same doc + same content within 5 min)
    dup_5m = svc.ink(
        "diary",
        segs,
        server_received_at="2026-12-09T14:04:59+08:00",
    )
    assert dup_5m["deduplicated"] is True
    assert dup_5m["entry_id"] == first["entry_id"]

    # 4. Beyond 5-minute window -> creates a brand-new entry with seq=2
    after_5m = svc.ink(
        "diary",
        segs,
        server_received_at="2026-12-09T14:06:00+08:00",
    )
    assert after_5m["deduplicated"] is False
    assert after_5m["entry_id"] != first["entry_id"]
    assert after_5m["seq"] == 2

    # 5. Soft-deleted entry must NOT trigger 5-minute dedup
    svc.mend("soft_delete", entry_id=after_5m["entry_id"], reason="测试删后重写", now="2026-12-09T14:06:30+08:00")
    after_del = svc.ink(
        "diary",
        segs,
        server_received_at="2026-12-09T14:07:00+08:00",
    )
    assert after_del["deduplicated"] is False
    assert after_del["entry_id"] != after_5m["entry_id"]
    assert after_del["seq"] == 3


def test_ink_boot_protection_and_archived_topic_reactivation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # 1. Boot doc: first ink succeeds, second ink rejected with 409
    b1 = svc.ink(
        "boot",
        [{"content": "喜欢清淡口味，偏好简洁代码", "sensitivity": "light"}],
        target_id="profile",
        idempotency_key="boot-init-1",
        server_received_at="2026-12-09T10:00:00+08:00",
    )
    assert b1["doc_slug"] == "boot:profile"

    # Retrying identical idempotency_key on boot still deduplicates cleanly
    b1_retry = svc.ink(
        "boot",
        [{"content": "喜欢清淡口味，偏好简洁代码", "sensitivity": "light"}],
        target_id="boot:profile",
        idempotency_key="boot-init-1",
        server_received_at="2026-12-09T10:00:05+08:00",
    )
    assert b1_retry["deduplicated"] is True
    assert b1_retry["entry_id"] == b1["entry_id"]

    # Second ink with new content on existing boot doc -> 409 ConflictError
    with pytest.raises(ConflictError) as exc_boot:
        svc.ink(
            "boot",
            [{"content": "新增一行底色", "sensitivity": "light"}],
            target_id="boot:profile",
        )
    assert exc_boot.value.status_code == 409
    assert "patch_entry" in exc_boot.value.message

    # Boot single-sensitivity enforcement: dark segment in light boot -> 400
    with pytest.raises(ValidationError):
        svc.ink(
            "boot",
            [{"content": "暗区内容", "sensitivity": "dark"}],
            target_id="boot:rules",
        )

    # Boot explicit wordlist floor on light boot -> 400 guiding to boot:intimate
    with pytest.raises(ValidationError) as exc_explicit:
        svc.ink(
            "boot",
            [{"content": "记录一次BDSM偏好", "sensitivity": "light"}],
            target_id="boot:rules",
        )
    assert "boot:intimate" in exc_explicit.value.message

    # Dark boot accepts dark explicit content cleanly
    b_dark = svc.ink(
        "boot",
        [{"content": "私密偏好：BDSM安全词设置", "sensitivity": "dark"}],
        target_id="intimate",
    )
    assert b_dark["doc_slug"] == "boot:intimate"
    assert b_dark["has_dark"] is True

    # Custom boot doc creation
    b_custom = svc.ink(
        "boot",
        [{"content": "家庭成员与宠物名字", "sensitivity": "light"}],
        target_id="family",
        title="家人与宠物",
        boot_profiles=["day", "night"],
        fixed_sensitivity="light",
    )
    assert b_custom["doc_slug"] == "boot:family"

    # 2. Topic archiving & automatic reactivation on ink
    t1 = svc.ink(
        "topic",
        [{"content": "搭建 Phase 2 核心服务层", "sensitivity": "light"}],
        target_id="rosemary",
        summary_hint="下一代记忆库开发",
    )
    assert t1["doc_slug"] == "topic:rosemary"
    assert t1["reactivated"] is False

    svc.mend("set_doc_status", doc_id="topic:rosemary", status="archived")
    docs_active = svc.leaf("list_docs", doc_type="topic", include_archived=False)
    assert [d["slug"] for d in docs_active["documents"]] == []
    docs_all = svc.leaf("list_docs", doc_type="topic", include_archived=True)
    assert [d["slug"] for d in docs_all["documents"]] == ["topic:rosemary"]

    # Writing to archived topic reactivates it automatically
    t2 = svc.ink(
        "topic",
        [{"content": "继续补充单元测试", "sensitivity": "light"}],
        target_id="rosemary",
    )
    assert t2["reactivated"] is True
    assert "notice" in t2
    docs_after = svc.leaf("list_docs", doc_type="topic", include_archived=False)
    assert [d["slug"] for d in docs_after["documents"]] == ["topic:rosemary"]
    assert docs_after["documents"][0]["status"] == "active"


def test_ink_wordlist_auto_upgrade_and_pure_dark_no_light_summary(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    res = svc.ink(
        "diary",
        [
            {"seg_id": "s1", "content": "昨晚聊到做爱的细节", "sensitivity": "light"},
        ],
        server_received_at="2026-12-09T22:00:00+08:00",
    )
    assert res["has_dark"] is True
    assert res["auto_upgraded_segments"] == [{"seg_id": "s1", "matched_terms": ["做爱"]}]

    # Verify DB part is dark AND zero light summary row was created for this pure-dark day
    with svc.db.read_conn() as conn:
        part = conn.execute("SELECT sensitivity FROM parts WHERE entry_id = ?", (res["entry_id"],)).fetchone()
        assert part["sensitivity"] == "dark"

        light_sum = conn.execute(
            "SELECT * FROM summaries WHERE period_key = '2026-12-09' AND track = 'light'"
        ).fetchone()
        full_sum = conn.execute(
            "SELECT * FROM summaries WHERE period_key = '2026-12-09' AND track = 'full'"
        ).fetchone()
        assert light_sum is None
        assert full_sum is not None
        assert full_sum["status"] == "dirty"


# ---------------------------------------------------------------------------
# 3. Overnight Backfill & Timezone Non-Retroactivity
# ---------------------------------------------------------------------------


def test_overnight_backfill_breaks_sealed_summary_and_tz_non_retroactivity(tmp_path: Path) -> None:
    db_file = tmp_path / "tz_backfill.db"
    svc_sh = RosemaryService(
        RosemaryConfig(db_path=db_file, user_tz="Asia/Shanghai", day_cutoff="00:00")
    )

    # Seed a sealed summary for 2026-12-09 and its ISO week 2026-W50
    week_key = iso_week_key("2026-12-09")
    with svc_sh.db.write_tx() as conn:
        for gran, pkey in (("day", "2026-12-09"), ("week", week_key)):
            for track in ("light", "full"):
                conn.execute(
                    """
                    INSERT INTO summaries (
                        granularity, period_key, track, fine_text, coarse_text,
                        key_points_json, status, entry_count, updated_at
                    )
                    VALUES (?, ?, ?, 'old fine', 'old coarse', '[]', 'sealed', 1, '2026-12-10T00:05:00+08:00')
                    """,
                    (gran, pkey, track),
                )

    # Next morning (2026-12-10 09:30) backfill entry that occurred last night (2026-12-09 23:40)
    backfill = svc_sh.ink(
        "diary",
        [{"content": "昨晚临睡前聊了很久", "sensitivity": "light"}],
        occurred_start="2026-12-09T23:40:00+08:00",
        server_received_at="2026-12-10T09:30:00+08:00",
    )
    assert backfill["diary_date"] == "2026-12-09"
    assert backfill["doc_slug"] == "diary:2026-12-09"
    assert backfill["occurred_start"] == "2026-12-09T23:40:00+08:00"
    assert backfill["created_at"] == "2026-12-10T09:30:00+08:00"
    assert backfill["recorded_tz"] == "Asia/Shanghai"

    # Sealed summaries for 2026-12-09 and 2026-W50 must have broken lock -> dirty
    with svc_sh.db.read_conn() as conn:
        rows = conn.execute(
            "SELECT granularity, track, status FROM summaries WHERE period_key IN ('2026-12-09', ?)",
            (week_key,),
        ).fetchall()
        assert len(rows) == 4
        assert all(r["status"] == "dirty" for r in rows)

    # Now user switches timezone to America/New_York
    svc_ny = RosemaryService(
        RosemaryConfig(db_path=db_file, user_tz="America/New_York", day_cutoff="00:00")
    )
    ny_entry = svc_ny.ink(
        "diary",
        [{"content": "纽约当地时间写的新条目", "sensitivity": "light"}],
        server_received_at="2026-12-10T18:00:00Z",  # 2026-12-10T13:00:00-05:00
    )
    assert ny_entry["recorded_tz"] == "America/New_York"
    assert ny_entry["occurred_start"] == "2026-12-10T13:00:00-05:00"
    assert ny_entry["diary_date"] == "2026-12-10"

    # Past Shanghai entry MUST remain untouched with original tz, offset, and diary_date
    fetched = svc_ny.leaf("get_entry", entry_id=backfill["entry_id"])
    assert fetched["entry"]["occurred_start"] == "2026-12-09T23:40:00+08:00"
    assert fetched["entry"]["recorded_tz"] == "Asia/Shanghai"
    assert fetched["entry"]["diary_date"] == "2026-12-09"
    assert fetched["entry"]["occurred_display"] == "2026-12-09T23:40:00+08:00 (Asia/Shanghai)"
    assert fetched["entry"]["created_at"] == "2026-12-10T09:30:00+08:00"


# ---------------------------------------------------------------------------
# 4. Zero-Window Sensitivity Guard & One-Way Ratchet
# ---------------------------------------------------------------------------


def test_zero_window_light_to_dark_with_and_without_remaining_light(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    day = "2026-12-09"
    week_key = iso_week_key(day)

    e1 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "上午散步看银杏", "sensitivity": "light"}],
        server_received_at="2026-12-09T10:00:00+08:00",
    )
    e2 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "晚上偷偷说了一件私密心事", "sensitivity": "light"}],
        server_received_at="2026-12-09T21:00:00+08:00",
    )

    # Populate both light and full day/week summaries with existing sealed rows
    with svc.db.write_tx() as conn:
        for gran, pkey in (("day", day), ("week", week_key)):
            for track in ("light", "full"):
                conn.execute(
                    """
                    INSERT INTO summaries (
                        granularity, period_key, track, fine_text, coarse_text,
                        key_points_json, status, entry_count, updated_at
                    ) VALUES (?, ?, ?, '包含私密心事的旧摘要', '旧粗摘要', '["锚点"]', 'sealed', 2, '2026-12-14T10:00:00+08:00')
                    ON CONFLICT(granularity, period_key, track) DO UPDATE SET
                        fine_text = excluded.fine_text,
                        coarse_text = excluded.coarse_text,
                        key_points_json = excluded.key_points_json,
                        status = excluded.status,
                        entry_count = excluded.entry_count,
                        updated_at = excluded.updated_at
                    """,
                    (gran, pkey, track),
                )

    # Case 1: Convert e2 to dark while e1 STILL remains light on that day & finished week (2026-W50 ends 2026-12-13)
    post_week_now = "2026-12-15T10:00:00+08:00"
    svc.mend("set_sensitivity", entry_id=e2["entry_id"], sensitivity="dark", now=post_week_now)

    with svc.db.read_conn() as conn:
        for gran, pkey in (("day", day), ("week", week_key)):
            lsum = conn.execute(
                "SELECT fine_text, coarse_text, key_points_json, status, entry_count "
                "FROM summaries WHERE granularity = ? AND period_key = ? AND track = 'light'",
                (gran, pkey),
            ).fetchone()
            # ZERO WINDOW: stale light summary text wiped immediately and marked dirty
            assert lsum["fine_text"] is None
            assert lsum["coarse_text"] is None
            assert lsum["key_points_json"] is None
            assert lsum["status"] == "dirty"
            assert lsum["entry_count"] == 1

            # Recompute job enqueued for remaining light content
            job = conn.execute(
                "SELECT status FROM jobs WHERE dedup_key = ?",
                (f"refresh_summary:{gran}:{pkey}:light",),
            ).fetchone()
            assert job is not None and job["status"] == "pending"

            fsum = conn.execute(
                "SELECT status FROM summaries WHERE granularity = ? AND period_key = ? AND track = 'full'",
                (gran, pkey),
            ).fetchone()
            assert fsum["status"] == "dirty"

    # Case 2: Convert the last remaining light entry (e1) to dark -> ZERO remaining light parts
    svc.mend("set_sensitivity", entry_id=e1["entry_id"], sensitivity="dark", now=post_week_now)

    with svc.db.read_conn() as conn:
        for gran, pkey in (("day", day), ("week", week_key)):
            lsum = conn.execute(
                "SELECT fine_text, coarse_text, key_points_json, status, entry_count "
                "FROM summaries WHERE granularity = ? AND period_key = ? AND track = 'light'",
                (gran, pkey),
            ).fetchone()
            assert lsum["fine_text"] is None
            assert lsum["coarse_text"] is None
            assert lsum["key_points_json"] == "[]"
            assert lsum["entry_count"] == 0
            assert lsum["status"] == "sealed"

            # Previously pending light summary refresh job MUST be removed (zero trace!)
            job = conn.execute(
                "SELECT id FROM jobs WHERE dedup_key = ?",
                (f"refresh_summary:{gran}:{pkey}:light",),
            ).fetchone()
            assert job is None


def test_one_way_ratchet_and_non_declassification(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    ts = "2026-12-09T18:00:00+08:00"

    e1 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "最初标为明区的记录", "sensitivity": "light"}],
        server_received_at=ts,
    )
    e2 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "另一条参考记录", "sensitivity": "light"}],
        server_received_at="2026-12-09T19:00:00+08:00",
    )
    p1 = e1["part_ids"][0]
    p2 = e2["part_ids"][0]

    # Seed direct + transitive linked objects across bookmarks, reminders, postcards, conflicts
    with svc.db.write_tx() as conn:
        # Direct source_entry_id links
        conn.execute(
            """
            INSERT INTO bookmarks (id, title, kind, scope, sensitivity, source_entry_id, updated_at)
            VALUES ('bm-direct', '近况书签', 'since', 'talk', 'light', ?, ?)
            """,
            (e1["entry_id"], ts),
        )
        conn.execute(
            """
            INSERT INTO reminders (id, title, sensitivity, source_entry_id, updated_at)
            VALUES ('rem-direct', '待办提醒', 'light', ?, ?)
            """,
            (e1["entry_id"], ts),
        )
        conn.execute(
            """
            INSERT INTO postcards (id, channel, content, sensitivity, source_entry_id, created_at)
            VALUES ('pc-direct', 'talk', '交接纸条', 'light', ?, ?)
            """,
            (e1["entry_id"], ts),
        )
        # Direct conflict referencing p1
        conn.execute(
            """
            INSERT INTO conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at)
            VALUES ('conf-1', ?, ?, '冲突证据', 'light', 'pending', ?)
            """,
            (p1, p2, ts),
        )
        # Indirect/transitive objects only reachable via sensitivity_links graph:
        # entry(e1) -> bookmark(bm-hop1) -> postcard(pc-hop2)
        # part(p1)  -> reminder(rem-hop1)
        conn.execute(
            """
            INSERT INTO bookmarks (id, title, kind, scope, sensitivity, source_entry_id, updated_at)
            VALUES ('bm-hop1', '关联书签', 'ongoing', 'global', 'light', NULL, ?)
            """,
            (ts,),
        )
        conn.execute(
            """
            INSERT INTO postcards (id, channel, content, sensitivity, source_entry_id, created_at)
            VALUES ('pc-hop2', 'talk', '二级传播纸条', 'light', NULL, ?)
            """,
            (ts,),
        )
        conn.execute(
            """
            INSERT INTO reminders (id, title, sensitivity, source_entry_id, updated_at)
            VALUES ('rem-hop1', '切片关联提醒', 'light', NULL, ?)
            """,
            (ts,),
        )
        conn.executemany(
            "INSERT INTO sensitivity_links (source_type, source_id, target_type, target_id) VALUES (?, ?, ?, ?)",
            [
                ("entry", e1["entry_id"], "bookmark", "bm-hop1"),
                ("bookmark", "bm-hop1", "postcard", "pc-hop2"),
                ("part", p1, "reminder", "rem-hop1"),
            ],
        )

    # Upgrade e1 light -> dark
    res = svc.mend("set_sensitivity", entry_id=e1["entry_id"], sensitivity="dark")
    assert set(res["ratcheted"]["bookmarks"]) == {"bm-direct", "bm-hop1"}
    assert set(res["ratcheted"]["reminders"]) == {"rem-direct", "rem-hop1"}
    assert set(res["ratcheted"]["postcards"]) == {"pc-direct", "pc-hop2"}
    assert res["ratcheted"]["conflicts"] == ["conf-1"]

    with svc.db.read_conn() as conn:
        for tbl, oid in (
            ("bookmarks", "bm-direct"),
            ("bookmarks", "bm-hop1"),
            ("reminders", "rem-direct"),
            ("reminders", "rem-hop1"),
            ("postcards", "pc-direct"),
            ("postcards", "pc-hop2"),
            ("conflicts", "conf-1"),
        ):
            row = conn.execute(f"SELECT sensitivity FROM {tbl} WHERE id = ?", (oid,)).fetchone()
            assert row["sensitivity"] == "dark", f"{tbl}:{oid} should have been ratcheted to dark"

    # Declassification guard: include_dark=False hides dark entry (404); missing reason -> 400; two-stage confirm_token required
    with pytest.raises(NotFoundError):
        svc.mend("set_sensitivity", entry_id=e1["entry_id"], sensitivity="light", reason="误判")
    with pytest.raises(ValidationError):
        svc.mend("set_sensitivity", entry_id=e1["entry_id"], sensitivity="light", confirm_declassify=True, include_dark=True)

    # Boot doc rejects set_sensitivity outright
    b_entry = svc.ink(
        "boot",
        [{"content": "基础底色", "sensitivity": "light"}],
        target_id="boot:profile",
    )
    with pytest.raises(PermissionDeniedError):
        svc.mend("set_sensitivity", entry_id=b_entry["entry_id"], sensitivity="dark")

    # Confirmed declassification dark -> light MUST NOT declassify linked objects (ONE-WAY RATCHET)
    decl_s1 = svc.mend(
        "set_sensitivity",
        entry_id=e1["entry_id"],
        sensitivity="light",
        confirm_declassify=True,
        reason="确认误标，降回明区",
        include_dark=True,
    )
    assert decl_s1["requires_confirmation"] is True
    svc.mend(
        "set_sensitivity",
        entry_id=e1["entry_id"],
        sensitivity="light",
        reason="确认误标，降回明区",
        confirm_token=decl_s1["confirm_token"],
        include_dark=True,
    )
    with svc.db.read_conn() as conn:
        part_after = conn.execute("SELECT sensitivity FROM parts WHERE id = ?", (p1,)).fetchone()
        assert part_after["sensitivity"] == "light"
        for tbl, oid in (
            ("bookmarks", "bm-direct"),
            ("bookmarks", "bm-hop1"),
            ("reminders", "rem-direct"),
            ("reminders", "rem-hop1"),
            ("postcards", "pc-direct"),
            ("postcards", "pc-hop2"),
            ("conflicts", "conf-1"),
        ):
            row = conn.execute(f"SELECT sensitivity FROM {tbl} WHERE id = ?", (oid,)).fetchone()
            assert row["sensitivity"] == "dark", f"One-way ratchet violated: {tbl}:{oid} was declassified!"


# ---------------------------------------------------------------------------
# 5. patch_entry, edit_entry, undo_entry & Revision Retention Policy
# ---------------------------------------------------------------------------


def test_patch_entry_strict_matching_rollback_and_version_lock(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    e = svc.ink(
        "topic",
        [
            {"seg_id": "s1", "content": "第一段：重复词 和 唯一锚点A", "sensitivity": "light"},
            {"seg_id": "s2", "content": "第二段：重复词 和 唯一锚点B", "sensitivity": "light"},
        ],
        target_id="rosemary",
    )
    eid = e["entry_id"]

    # Wrong expected_version -> 409
    with pytest.raises(ConflictError):
        svc.mend(
            "patch_entry",
            entry_id=eid,
            expected_version=99,
            patches=[{"old_text": "唯一锚点A", "new_text": "新A"}],
        )

    # Patch #1 matches once, Patch #2 has 0 matches -> 409 & FULL ROLLBACK (zero partial edits)
    with pytest.raises(ConflictError) as exc_zero:
        svc.mend(
            "patch_entry",
            entry_id=eid,
            expected_version=1,
            patches=[
                {"old_text": "唯一锚点A", "new_text": "不该落盘的修改"},
                {"old_text": "根本不存在的文本", "new_text": "x"},
            ],
        )
    assert exc_zero.value.code == "patch_no_match"

    # Patch #1 matches once, Patch #2 matches TWICE across segments -> 409 & FULL ROLLBACK
    with pytest.raises(ConflictError) as exc_multi:
        svc.mend(
            "patch_entry",
            entry_id=eid,
            expected_version=1,
            patches=[
                {"old_text": "唯一锚点A", "new_text": "不该落盘的修改"},
                {"old_text": "重复词", "new_text": "替换"},
            ],
        )
    assert exc_multi.value.code == "patch_ambiguous_match"

    # Match twice WITHIN the same segment -> 409 & FULL ROLLBACK
    e_same_seg = svc.ink(
        "topic",
        [{"seg_id": "s1", "content": "甲乙甲 独一无二", "sensitivity": "light"}],
        target_id="rosemary-single-seg",
    )
    with pytest.raises(ConflictError) as exc_same:
        svc.mend(
            "patch_entry",
            entry_id=e_same_seg["entry_id"],
            expected_version=1,
            patches=[
                {"old_text": "独一无二", "new_text": "回滚测试"},
                {"old_text": "甲", "new_text": "丙"},
            ],
        )
    assert exc_same.value.code == "patch_ambiguous_match"
    assert "独一无二" in svc.leaf("get_entry", entry_id=e_same_seg["entry_id"])["entry"]["segments"][0]["content"]

    # Patching explicit content into a light diary entry auto-upgrades to dark + seals light summary + ratchets
    d_patch = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "今晚聊天占位文本", "sensitivity": "light"}],
        server_received_at="2026-12-11T21:00:00+08:00",
    )
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE summaries SET fine_text = '占位摘要', status = 'sealed' "
            "WHERE granularity = 'day' AND period_key = '2026-12-11' AND track = 'light'"
        )
        conn.execute(
            "INSERT INTO postcards (id, channel, content, sensitivity, source_entry_id, created_at) "
            "VALUES ('pc-patch', 'talk', '关联纸条', 'light', ?, '2026-12-11T21:05:00+08:00')",
            (d_patch["entry_id"],),
        )
    patched_dark = svc.mend(
        "patch_entry",
        entry_id=d_patch["entry_id"],
        expected_version=1,
        patches=[{"old_text": "占位文本", "new_text": "提到了做爱"}],
    )
    assert patched_dark["has_dark"] is True
    assert patched_dark["auto_upgraded_segments"] == [{"seg_id": "s1", "matched_terms": ["做爱"]}]
    assert patched_dark["ratcheted"]["postcards"] == ["pc-patch"]
    with svc.db.read_conn() as conn:
        lsum = conn.execute(
            "SELECT fine_text, status, entry_count FROM summaries "
            "WHERE granularity = 'day' AND period_key = '2026-12-11' AND track = 'light'"
        ).fetchone()
        assert lsum["fine_text"] is None and lsum["status"] == "sealed" and lsum["entry_count"] == 0
        pc = conn.execute("SELECT sensitivity FROM postcards WHERE id = 'pc-patch'").fetchone()
        assert pc["sensitivity"] == "dark"

    # Verify entry is 100% untouched at version 1
    current = svc.leaf("get_entry", entry_id=eid)
    assert current["entry"]["version"] == 1
    assert "唯一锚点A" in current["entry"]["segments"][0]["content"]
    assert "不该落盘的修改" not in current["entry"]["segments"][0]["content"]

    # Valid multi-patch succeeds atomically
    patched = svc.mend(
        "patch_entry",
        entry_id=eid,
        expected_version=1,
        patches=[
            {"old_text": "唯一锚点A", "new_text": "已更新A"},
            {"old_text": "唯一锚点B", "new_text": "已更新B"},
        ],
        reason="精准修补两处",
    )
    assert patched["version"] == 2
    after = svc.leaf("get_entry", entry_id=eid)
    assert "已更新A" in after["entry"]["segments"][0]["content"]
    assert "已更新B" in after["entry"]["segments"][1]["content"]

    # Verify FTS5 updated immediately for patched text
    with svc.db.read_conn() as conn:
        hits = conn.execute(
            "SELECT part_id FROM parts_fts WHERE parts_fts MATCH ?",
            (escape_fts_query("已更新A"),),
        ).fetchall()
        assert len(hits) == 1
        job = conn.execute(
            "SELECT payload_json FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{eid}",),
        ).fetchone()
        assert json.loads(job["payload_json"])["expected_version"] == 2


def test_edit_entry_dark_removal_guard_and_undo_monotonic_version(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    e = svc.ink(
        "diary",
        [
            {"seg_id": "s1", "content": "白天吃了火锅", "sensitivity": "light"},
            {"seg_id": "s2", "content": "深夜私密记录", "sensitivity": "dark"},
        ],
        server_received_at="2026-12-09T23:00:00+08:00",
    )
    eid = e["entry_id"]

    # Editing a mixed entry without include_dark=True -> 403 dark_access_required
    with pytest.raises(PermissionDeniedError) as exc_dark:
        svc.mend(
            "edit_entry",
            entry_id=eid,
            expected_version=1,
            segments=[{"seg_id": "s1", "content": "白天吃了火锅", "sensitivity": "light"}],
        )
    assert exc_dark.value.status_code == 403
    assert exc_dark.value.code == "dark_access_required"

    # Regression: dropping existing dark seg s2 while turning s1 dark MUST require two-stage confirm_token
    swap_s1 = svc.mend(
        "edit_entry",
        entry_id=eid,
        expected_version=1,
        segments=[{"seg_id": "s1", "content": "冒充暗段覆盖", "sensitivity": "dark"}],
        include_dark=True,
    )
    assert swap_s1["requires_confirmation"] is True

    # Regression: bool values must be rejected for integer version & pagination fields
    with pytest.raises(ValidationError):
        svc.mend(
            "patch_entry",
            entry_id=eid,
            expected_version=True,  # type: ignore[arg-type]
            patches=[{"old_text": "火锅", "new_text": "烧烤"}],
        )
    with pytest.raises(ValidationError):
        svc.mend(
            "edit_entry",
            entry_id=eid,
            expected_version=True,  # type: ignore[arg-type]
            segments=[{"seg_id": "s1", "content": "x", "sensitivity": "light"}],
        )
    with pytest.raises(ValidationError):
        svc.mend("undo_entry", entry_id=eid, expected_version=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        svc.leaf("list_docs", limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        svc.leaf("list_docs", offset=False)  # type: ignore[arg-type]

    # Editing dark text while keeping dark segment requires NO confirm_token (just include_dark=True)
    v2 = svc.mend(
        "edit_entry",
        entry_id=eid,
        expected_version=1,
        segments=[
            {"seg_id": "s1", "content": "白天吃了麻辣火锅", "sensitivity": "light"},
            {"seg_id": "s2", "content": "深夜私密记录（补充细节）", "sensitivity": "dark"},
        ],
        include_dark=True,
    )
    assert v2["version"] == 2

    # Explicitly confirming dark removal via two-stage confirm_token succeeds -> v3
    v3_s1 = svc.mend(
        "edit_entry",
        entry_id=eid,
        expected_version=2,
        segments=[{"seg_id": "s1", "content": "只保留白天火锅", "sensitivity": "light"}],
        confirm_remove_dark=True,
        reason="手动清理暗段",
        include_dark=True,
    )
    assert v3_s1["requires_confirmation"] is True
    v3 = svc.mend(
        "edit_entry",
        entry_id=eid,
        expected_version=2,
        segments=[{"seg_id": "s1", "content": "只保留白天火锅", "sensitivity": "light"}],
        reason="手动清理暗段",
        confirm_token=v3_s1["confirm_token"],
        include_dark=True,
    )
    assert v3["version"] == 3
    assert v3["has_dark"] is False

    # undo_entry restores v2 as strictly monotonic v4 (prevents stale writes)
    v4 = svc.mend("undo_entry", entry_id=eid, expected_version=3, include_dark=True)
    assert v4["version"] == 4
    assert v4["restored_from_version"] == 2
    assert v4["has_dark"] is True

    # Regression: target_version=True must be rejected as non-int bool
    with pytest.raises(ValidationError):
        svc.mend("undo_entry", entry_id=eid, expected_version=4, target_version=True, include_dark=True)  # type: ignore[arg-type]

    # undo_entry with explicit target_version=1 restores v1 as v5
    v5 = svc.mend("undo_entry", entry_id=eid, expected_version=4, target_version=1, include_dark=True)
    assert v5["version"] == 5
    assert v5["restored_from_version"] == 1
    restored = svc.leaf("get_entry", entry_id=eid, include_dark=True)
    assert restored["entry"]["segments"][0]["content"] == "白天吃了火锅"


def test_revision_retention_normal_5_vs_boot_30_and_90d(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # 1. Normal diary/topic entry keeps only latest 5 revisions
    t = svc.ink(
        "topic",
        [{"seg_id": "s1", "content": "v1", "sensitivity": "light"}],
        target_id="notes",
        server_received_at="2026-12-09T10:00:00+08:00",
    )
    tid = t["entry_id"]
    for ver in range(1, 8):  # v1 -> v8 (8 total revisions)
        svc.mend(
            "edit_entry",
            entry_id=tid,
            expected_version=ver,
            segments=[{"seg_id": "s1", "content": f"v{ver + 1}", "sensitivity": "light"}],
            now="2026-12-09T10:05:00+08:00",
        )
    with svc.db.read_conn() as conn:
        topic_vers = [
            r["version"]
            for r in conn.execute(
                "SELECT version FROM entry_revisions WHERE entry_id = ? ORDER BY version ASC",
                (tid,),
            ).fetchall()
        ]
    assert topic_vers == [4, 5, 6, 7, 8]

    # 2. Boot entry: >= 30 revisions AND never delete any revision within last 90 days
    base_old = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    now_recent = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone(timedelta(hours=8)))  # >190 days later

    b = svc.ink(
        "boot",
        [{"seg_id": "s1", "content": "boot v1", "sensitivity": "light"}],
        target_id="boot:profile",
        server_received_at=base_old,
    )
    bid = b["entry_id"]
    cur_ver = 1

    # Create 9 more old revisions (versions 2..10, all >90 days old)
    for idx in range(9):
        res = svc.mend(
            "edit_entry",
            entry_id=bid,
            expected_version=cur_ver,
            segments=[{"seg_id": "s1", "content": f"boot v{cur_ver + 1}", "sensitivity": "light"}],
            now=base_old + timedelta(minutes=idx + 1),
        )
        cur_ver = res["version"]
    assert cur_ver == 10

    # All 10 old revisions kept because total <= 30
    with svc.db.read_conn() as conn:
        cnt_10 = conn.execute(
            "SELECT COUNT(*) AS c FROM entry_revisions WHERE entry_id = ?", (bid,)
        ).fetchone()["c"]
    assert cnt_10 == 10

    # Now add 25 recent revisions (versions 11..35, all created today; total created = 35)
    # Versions 1..5 are BOTH outside latest 30 (6..35) AND >90 days old -> pruned!
    # Versions 6..10 are within latest 30 -> KEPT despite being >90 days old!
    for idx in range(25):
        res = svc.mend(
            "edit_entry",
            entry_id=bid,
            expected_version=cur_ver,
            segments=[{"seg_id": "s1", "content": f"boot v{cur_ver + 1}", "sensitivity": "light"}],
            now=now_recent + timedelta(minutes=idx),
        )
        cur_ver = res["version"]
    assert cur_ver == 35

    with svc.db.read_conn() as conn:
        vers_after_old_prune = [
            r["version"]
            for r in conn.execute(
                "SELECT version FROM entry_revisions WHERE entry_id = ? ORDER BY version ASC",
                (bid,),
            ).fetchall()
        ]
    assert len(vers_after_old_prune) == 30
    assert vers_after_old_prune[0] == 6
    assert vers_after_old_prune[-1] == 35

    # Now add 10 MORE recent revisions (versions 36..45, all within 90 days; now 35 recent revs exist)
    # Versions 11..45 are ALL within 90 days -> ALL 35 recent revisions MUST be kept (plus none >90d remain)!
    for idx in range(10):
        res = svc.mend(
            "edit_entry",
            entry_id=bid,
            expected_version=cur_ver,
            segments=[{"seg_id": "s1", "content": f"boot v{cur_ver + 1}", "sensitivity": "light"}],
            now=now_recent + timedelta(hours=1, minutes=idx),
        )
        cur_ver = res["version"]
    assert cur_ver == 45

    with svc.db.read_conn() as conn:
        vers_within_90d = [
            r["version"]
            for r in conn.execute(
                "SELECT version FROM entry_revisions WHERE entry_id = ? ORDER BY version ASC",
                (bid,),
            ).fetchall()
        ]
    assert vers_within_90d == list(range(11, 46))
    assert len(vers_within_90d) == 35


# ---------------------------------------------------------------------------
# 6. 30-Day Soft Delete, Restore, mend(purge) Rejection, Trash & Human Purge
# ---------------------------------------------------------------------------


def test_soft_delete_restore_preserves_embeddings_and_human_purge(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    t_write = "2026-12-09T12:00:00+08:00"
    t_del = "2026-12-10T12:00:00+08:00"

    # mend MUST NEVER expose purge
    with pytest.raises(PermissionDeniedError) as exc_purge:
        svc.mend("purge", entry_id="ent_any")
    assert exc_purge.value.status_code == 403

    e_light = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "准备去公园野餐的明区日记", "sensitivity": "light"}],
        server_received_at=t_write,
    )
    e_dark = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "纯暗区日记条目", "sensitivity": "dark"}],
        server_received_at="2026-12-09T23:00:00+08:00",
    )
    pid_light = e_light["part_ids"][0]
    pid_dark = e_dark["part_ids"][0]

    # Attach an embedding vector to pid_light + a conflict & bookmark to verify restore & purge behavior
    vec_blob = struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)
    with svc.db.write_tx() as conn:
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, 'BAAI/bge-m3', 4, ?)",
            (pid_light, vec_blob),
        )
        conn.execute(
            "INSERT INTO bookmarks (id, title, kind, scope, sensitivity, source_entry_id, updated_at) "
            "VALUES ('bm-1', '野餐计划', 'ongoing', 'talk', 'light', ?, ?)",
            (e_light["entry_id"], t_write),
        )
        conn.execute(
            "INSERT INTO conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at) "
            "VALUES ('cf-1', ?, ?, '测试冲突', 'dark', 'pending', ?)",
            (pid_light, pid_dark, t_write),
        )
        conn.execute(
            "UPDATE summaries SET fine_text = '野餐摘要', coarse_text = '野餐', status = 'sealed' "
            "WHERE period_key = '2026-12-09' AND track = 'light'"
        )

    # soft_delete requires non-empty reason
    with pytest.raises(ValidationError):
        svc.mend("soft_delete", entry_id=e_light["entry_id"], reason="   ")

    # Soft delete light entry
    sd = svc.mend("soft_delete", entry_id=e_light["entry_id"], reason="误写删除", now=t_del)
    assert sd["deleted_at"] == t_del
    assert parse_iso(sd["purge_after"]) == parse_iso(t_del) + timedelta(days=30)

    # Verify parts_fts physically deleted, part_embeddings preserved, light summary zero-trace sealed
    with svc.db.read_conn() as conn:
        fts_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM parts_fts WHERE part_id = ?", (pid_light,)
        ).fetchone()["c"]
        emb_row = conn.execute(
            "SELECT vector FROM part_embeddings WHERE part_id = ? AND model_name = 'BAAI/bge-m3'",
            (pid_light,),
        ).fetchone()
        lsum = conn.execute(
            "SELECT fine_text, status, entry_count FROM summaries "
            "WHERE granularity = 'day' AND period_key = '2026-12-09' AND track = 'light'"
        ).fetchone()
        assert fts_cnt == 0
        assert emb_row is not None and emb_row["vector"] == vec_blob
        assert lsum["fine_text"] is None
        assert lsum["status"] == "sealed"
        assert lsum["entry_count"] == 0

    # Also soft-delete dark entry and check get_trash_summary zero leakage
    svc.mend("soft_delete", entry_id=e_dark["entry_id"], reason="清理暗区", include_dark=True, now="2026-12-10T10:00:00+08:00")
    trash_light = svc.get_trash_summary(include_dark=False, now="2026-12-15T12:00:00+08:00")
    trash_dark = svc.get_trash_summary(include_dark=True, now="2026-12-15T12:00:00+08:00")
    assert trash_light["count"] == 1
    assert trash_light["earliest_days_remaining"] == 25
    assert "1 条" in (trash_light["notice"] or "")
    assert trash_dark["count"] == 2

    # Restore light entry: parts_fts re-indexed, part_embeddings untouched, summary dirty
    restored = svc.mend("restore", entry_id=e_light["entry_id"], now="2026-12-15T13:00:00+08:00")
    assert restored["restored"] is True
    assert restored["restored_part_count"] == 1
    with svc.db.read_conn() as conn:
        hits = conn.execute(
            "SELECT part_id FROM parts_fts WHERE parts_fts MATCH ?",
            (escape_fts_query("公园野餐"),),
        ).fetchall()
        assert [h["part_id"] for h in hits] == [pid_light]
        emb_after = conn.execute(
            "SELECT vector FROM part_embeddings WHERE part_id = ?", (pid_light,)
        ).fetchone()
        assert emb_after is not None and emb_after["vector"] == vec_blob
        lsum_after = conn.execute(
            "SELECT status FROM summaries WHERE granularity = 'day' AND period_key = '2026-12-09' AND track = 'light'"
        ).fetchone()
        assert lsum_after["status"] == "dirty"

    # Human-only irreversible purge_entry removes all rows cleanly & detaches bookmark FK
    purged = svc.purge_entry(e_light["entry_id"], now="2026-12-15T14:00:00+08:00")
    assert purged["purged"] is True
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT id FROM entries WHERE id = ?", (e_light["entry_id"],)).fetchone() is None
        assert conn.execute("SELECT id FROM parts WHERE entry_id = ?", (e_light["entry_id"],)).fetchone() is None
        assert conn.execute("SELECT id FROM entry_revisions WHERE entry_id = ?", (e_light["entry_id"],)).fetchone() is None
        assert conn.execute("SELECT part_id FROM part_embeddings WHERE part_id = ?", (pid_light,)).fetchone() is None
        assert conn.execute("SELECT part_id FROM parts_fts WHERE part_id = ?", (pid_light,)).fetchone() is None
        assert conn.execute("SELECT id FROM conflicts WHERE id = 'cf-1'").fetchone() is None
        bm = conn.execute("SELECT source_entry_id FROM bookmarks WHERE id = 'bm-1'").fetchone()
        assert bm is not None and bm["source_entry_id"] is None

    # Expired trash GC: before 30d -> nothing purged; after 30d -> e_dark purged
    gc_early = svc.purge_expired_trash(now="2027-01-08T00:00:00+08:00")
    assert gc_early["purged_count"] == 0
    gc_due = svc.purge_expired_trash(now="2027-01-10T00:00:00+08:00")
    assert gc_due["purged_entry_ids"] == [e_dark["entry_id"]]

    # Document-level soft_delete & restore cascade preserves embeddings and re-indexes FTS
    t_e1 = svc.ink("topic", [{"content": "主题第一条内容", "sensitivity": "light"}], target_id="cascade")
    t_e2 = svc.ink("topic", [{"content": "主题第二条内容", "sensitivity": "light"}], target_id="cascade")
    with svc.db.write_tx() as conn:
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, 'BAAI/bge-m3', 4, ?)",
            (t_e1["part_ids"][0], vec_blob),
        )
    sd_doc_s1 = svc.mend("soft_delete", doc_id="topic:cascade", reason="整本软删", now="2026-12-20T10:00:00+08:00")
    assert sd_doc_s1["requires_confirmation"] is True
    sd_doc = svc.mend(
        "soft_delete",
        doc_id="topic:cascade",
        reason="整本软删",
        confirm_token=sd_doc_s1["confirm_token"],
        now="2026-12-20T10:00:00+08:00",
    )
    assert set(sd_doc["entry_ids"]) == {t_e1["entry_id"], t_e2["entry_id"]}
    with pytest.raises(NotFoundError):
        svc.leaf("get_doc", doc_id="topic:cascade")
    res_doc = svc.mend("restore", doc_id="topic:cascade", now="2026-12-21T10:00:00+08:00")
    assert set(res_doc["entry_ids"]) == {t_e1["entry_id"], t_e2["entry_id"]}
    assert res_doc["restored_part_count"] == 2
    with svc.db.read_conn() as conn:
        emb_kept = conn.execute(
            "SELECT vector FROM part_embeddings WHERE part_id = ?", (t_e1["part_ids"][0],)
        ).fetchone()
        assert emb_kept is not None and emb_kept["vector"] == vec_blob
        fts_back = conn.execute(
            "SELECT part_id FROM parts_fts WHERE parts_fts MATCH ?",
            (escape_fts_query("主题第二条"),),
        ).fetchall()
        assert [r["part_id"] for r in fts_back] == t_e2["part_ids"]


# ---------------------------------------------------------------------------
# 7. leaf: Zero Dark Existence Leakage & retry_derivation
# ---------------------------------------------------------------------------


def test_leaf_zero_dark_existence_leakage_and_retry_derivation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Dark-only diary day: 2026-12-08
    e_dark_only = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "完全暗区的一天", "sensitivity": "dark"}],
        server_received_at="2026-12-08T22:00:00+08:00",
    )
    # Mixed diary day: 2026-12-09 (1 pure dark entry + 1 mixed entry)
    e_pure_dark_09 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "2026-12-09纯暗区条目", "sensitivity": "dark"}],
        server_received_at="2026-12-09T09:00:00+08:00",
    )
    e_mixed_09 = svc.ink(
        "diary",
        [
            {"seg_id": "s1", "content": "明区午餐记录", "sensitivity": "light"},
            {"seg_id": "s2", "content": "暗区私密补充", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-09T12:30:00+08:00",
        server_received_at="2026-12-09T13:00:00+08:00",
    )
    # Pure light entry for derivation status check
    e_light_09 = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "明区下午散步", "sensitivity": "light"}],
        server_received_at="2026-12-09T16:00:00+08:00",
    )

    # Simulate failed derivations on both a dark entry and a light entry
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entries SET derivation_status = 'failed', derivation_attempts = 3, "
            "derivation_error = 'SECRET_DARK_ERROR_SNIPPET' WHERE id = ?",
            (e_dark_only["entry_id"],),
        )
        conn.execute(
            "UPDATE entries SET derivation_status = 'failed', derivation_attempts = 3, "
            "derivation_error = 'timeout on light entry' WHERE id = ?",
            (e_light_09["entry_id"],),
        )

    # 1. Dark boot doc hidden in light mode
    with pytest.raises(NotFoundError):
        svc.leaf("get_doc", doc_id="boot:intimate", include_dark=False)
    boot_dark_ok = svc.leaf("get_doc", doc_id="boot:intimate", include_dark=True)
    assert boot_dark_ok["document"]["slug"] == "boot:intimate"

    # 2. Dark-only diary date completely hidden in list_docs AND get_doc when include_dark=False
    light_docs = svc.leaf("list_docs", include_dark=False)
    light_slugs = [d["slug"] for d in light_docs["documents"]]
    assert "boot:intimate" not in light_slugs
    assert "diary:2026-12-08" not in light_slugs
    assert "diary:2026-12-09" in light_slugs
    # Visible entry count on diary:2026-12-09 must be 2 (mixed + light), NOT 3!
    d09_meta = next(d for d in light_docs["documents"] if d["slug"] == "diary:2026-12-09")
    assert d09_meta["entry_count"] == 2

    with pytest.raises(NotFoundError):
        svc.leaf("get_doc", doc_id="diary:2026-12-08", include_dark=False)

    # 3. Pure-dark entry hidden on get_entry; mixed entry returns ONLY light segment & primary occurred_start
    with pytest.raises(NotFoundError):
        svc.leaf("get_entry", entry_id=e_pure_dark_09["entry_id"], include_dark=False)

    mixed_light_view = svc.leaf("get_entry", entry_id=e_mixed_09["entry_id"], include_dark=False)
    assert len(mixed_light_view["entry"]["segments"]) == 1
    assert mixed_light_view["entry"]["segments"][0]["content"] == "明区午餐记录"
    assert "has_dark" not in mixed_light_view["entry"]
    assert mixed_light_view["entry"]["occurred_start"] == "2026-12-09T12:30:00+08:00"
    assert mixed_light_view["entry"]["recorded_tz"] == "Asia/Shanghai"
    assert mixed_light_view["entry"]["occurred_display"] == "2026-12-09T12:30:00+08:00 (Asia/Shanghai)"
    assert mixed_light_view["entry"]["created_at"] == "2026-12-09T13:00:00+08:00"

    # Dark view sees everything
    mixed_dark_view = svc.leaf("get_entry", entry_id=e_mixed_09["entry_id"], include_dark=True)
    assert len(mixed_dark_view["entry"]["segments"]) == 2
    assert mixed_dark_view["entry"]["has_dark"] is True

    # 4. derivation_status when include_dark=False NEVER reveals dark entries or dark errors
    ds_light = svc.leaf("derivation_status", include_dark=False)
    assert ds_light["counts"]["failed"] == 1
    assert ds_light["total"] == 1
    assert [e["entry_id"] for e in ds_light["entries"]] == [e_light_09["entry_id"]]
    assert "SECRET_DARK_ERROR_SNIPPET" not in json.dumps(ds_light, ensure_ascii=False)

    ds_dark = svc.leaf("derivation_status", include_dark=True)
    assert ds_dark["counts"]["failed"] == 2
    assert ds_dark["total"] == 4

    # 5. retry_derivation resets failed light entry back to pending & re-enqueues job
    retried = svc.mend("retry_derivation", entry_id=e_light_09["entry_id"])
    assert retried["derivation_status"] == "pending"
    ds_after = svc.leaf("derivation_status", entry_id=e_light_09["entry_id"], include_dark=False)
    assert ds_after["entries"][0]["derivation_status"] == "pending"
    assert ds_after["entries"][0]["derivation_attempts"] == 0
    assert ds_after["entries"][0]["derivation_error"] is None
