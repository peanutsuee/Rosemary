"""Phase 5 test suite: Markdown exporter, embedding reindex, OB migration, CLI, and ops/docs templates."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from rosemary.backup import verify_sqlite_integrity
from rosemary.cli import main as cli_main
from rosemary.config import RosemaryConfig
from rosemary.exporter import export_markdown
from rosemary.migrate_ob import (
    dry_run_ob_migration,
    load_ob_buckets,
    run_ob_migration,
)
from rosemary.reindex import reindex_embeddings
from rosemary.service import RosemaryService

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeEmbedProvider:
    """Deterministic local EmbeddingProvider recording all batch sizes for tests."""

    def __init__(self, model_name: str, *, dim: int = 4, bias: float = 0.0) -> None:
        self.model_name = model_name
        self.dim = dim
        self.bias = bias
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            if "咖啡" in text or "latte" in text.lower() or "星巴克" in text:
                vec = [1.0, 0.1 + self.bias, 0.0, 0.0]
            elif "量子" in text or "物理" in text:
                vec = [0.0, 0.0, 1.0, 0.1 + self.bias]
            else:
                vec = [0.2, 0.8, 0.2, 0.1 + self.bias]
            vectors.append(vec[: self.dim])
        return vectors


def _make_service(tmp_path: Path, *, db_name: str = "rosemary.db", **cfg_overrides: Any) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        **cfg_overrides,
    )
    return RosemaryService(cfg)


# ---------------------------------------------------------------------------
# 1. Light/Dark Separated Markdown Export
# ---------------------------------------------------------------------------


def test_export_markdown_strict_light_dark_separation_and_primary_occurred_timestamp(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Populate light & dark boot docs
    svc.ink(
        target_type="boot",
        target_id="boot:profile",
        segments=[{"content": "名字叫小晴，喜欢喝手冲咖啡。", "sensitivity": "light"}],
        occurred_start="2026-12-01T10:00:00+08:00",
        server_received_at="2026-12-01T10:00:00+08:00",
    )
    svc.ink(
        target_type="boot",
        target_id="boot:intimate",
        segments=[{"content": "SECRET_DARK_BOOT_PREF_ALPHA", "sensitivity": "dark"}],
        occurred_start="2026-12-01T10:05:00+08:00",
        server_received_at="2026-12-01T10:05:00+08:00",
    )

    # Mixed diary (backfilled overnight: occurred yesterday, archived today!)
    svc.ink(
        target_type="diary",
        segments=[
            {"content": "昨晚一起去了海边看日落。", "sensitivity": "light", "keep_longer": True},
            {"content": "SECRET_DARK_DIARY_SEG_BETA", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-08T21:30:00+08:00",
        server_received_at="2026-12-09T09:15:00+08:00",
    )

    # Dark-only diary (MUST NOT create a file under light/diary/)
    svc.ink(
        target_type="diary",
        segments=[{"content": "SECRET_DARK_ONLY_DIARY_GAMMA", "sensitivity": "dark"}],
        occurred_start="2026-12-07T23:45:00+08:00",
        server_received_at="2026-12-07T23:50:00+08:00",
    )

    # Active topic + archived topic + dark-only topic
    svc.ink(
        target_type="topic",
        target_id="topic:rosemary",
        title="Rosemary Project",
        segments=[{"content": "完成了 Phase 5 导出器设计。", "sensitivity": "light", "verbatim": True}],
        occurred_start="2026-12-09T11:00:00+08:00",
        server_received_at="2026-12-09T11:00:00+08:00",
    )
    svc.ink(
        target_type="topic",
        target_id="topic:old-archived",
        title="Old Archived Project",
        segments=[{"content": "已归档的历史项目笔记。", "sensitivity": "light"}],
        occurred_start="2026-11-01T11:00:00+08:00",
        server_received_at="2026-11-01T11:00:00+08:00",
    )
    svc.mend(action="set_doc_status", doc_id="topic:old-archived", status="archived")

    svc.ink(
        target_type="topic",
        target_id="topic:dark-only-topic",
        segments=[{"content": "SECRET_DARK_ONLY_TOPIC_DELTA", "sensitivity": "dark"}],
        occurred_start="2026-12-06T22:00:00+08:00",
        server_received_at="2026-12-06T22:00:00+08:00",
    )

    # Soft-deleted entry should be excluded when include_deleted=False
    del_entry = svc.ink(
        target_type="diary",
        segments=[{"content": "TRASHED_LIGHT_ENTRY_SHOULD_NOT_EXPORT", "sensitivity": "light"}],
        occurred_start="2026-12-05T12:00:00+08:00",
        server_received_at="2026-12-05T12:00:00+08:00",
    )
    svc.mend(action="soft_delete", entry_id=del_entry["entry_id"], reason="cleanup")

    # A. Light-only export (default include_dark=False)
    out_light_only = tmp_path / "export_light_only"
    res_light = export_markdown(svc, out_light_only, include_dark=False, include_archived=True)

    assert res_light["include_dark"] is False
    assert res_light["dark"] is None
    assert not (out_light_only / "dark").exists()

    light_root = out_light_only / "light"
    assert (light_root / "boot" / "profile.md").exists()
    assert not (light_root / "boot" / "intimate.md").exists()
    assert (light_root / "diary" / "2026-12-08.md").exists()
    assert not (light_root / "diary" / "2026-12-07.md").exists()  # zero dark-only diary files!
    assert not (light_root / "diary" / "2026-12-05.md").exists()  # soft-deleted excluded!
    assert (light_root / "topics" / "rosemary.md").exists()
    assert (light_root / "topics" / "old-archived.md").exists()
    assert not (light_root / "topics" / "dark-only-topic.md").exists()

    # Verify ZERO dark strings anywhere in light/
    for md_file in light_root.rglob("*.md"):
        body = md_file.read_text(encoding="utf-8")
        assert "SECRET_DARK_" not in body
        assert "TRASHED_LIGHT_ENTRY" not in body

    # Verify primary occurred_start + recorded_tz appears BEFORE secondary created_at
    diary_08_text = (light_root / "diary" / "2026-12-08.md").read_text(encoding="utf-8")
    assert "2026-12-08T21:30:00+08:00 (Asia/Shanghai)" in diary_08_text
    assert "2026-12-09T09:15:00+08:00" in diary_08_text
    assert diary_08_text.index("2026-12-08T21:30:00+08:00") < diary_08_text.index("2026-12-09T09:15:00+08:00")
    assert "keep_longer" in diary_08_text

    # B. Export with include_dark=True and include_archived=False
    out_both = tmp_path / "export_both"
    res_both = export_markdown(svc, out_both, include_dark=True, include_archived=False)

    assert res_both["dark"] is not None
    assert not (out_both / "light" / "topics" / "old-archived.md").exists()

    # light/ STILL has zero dark leakage
    for md_file in (out_both / "light").rglob("*.md"):
        assert "SECRET_DARK_" not in md_file.read_text(encoding="utf-8")

    # dark/ has separated dark boot, dark-only diary, mixed diary dark segment, and dark-only topic
    dark_root = out_both / "dark"
    assert (dark_root / "boot" / "intimate.md").exists()
    assert "SECRET_DARK_BOOT_PREF_ALPHA" in (dark_root / "boot" / "intimate.md").read_text(encoding="utf-8")
    assert (dark_root / "diary" / "2026-12-07.md").exists()
    assert "SECRET_DARK_ONLY_DIARY_GAMMA" in (dark_root / "diary" / "2026-12-07.md").read_text(encoding="utf-8")
    mixed_dark_text = (dark_root / "diary" / "2026-12-08.md").read_text(encoding="utf-8")
    assert "SECRET_DARK_DIARY_SEG_BETA" in mixed_dark_text
    assert "海边看日落" not in mixed_dark_text  # clean separation: no light segment duplicated into dark/
    assert "2026-12-08T21:30:00+08:00 (Asia/Shanghai)" in mixed_dark_text
    assert (dark_root / "topics" / "dark-only-topic.md").exists()


# ---------------------------------------------------------------------------
# 2. Embedding Reindex (model-a -> model-b, live BM25 fallback, cleanup)
# ---------------------------------------------------------------------------


def test_reindex_embeddings_model_transition_live_bm25_fallback_and_cleanup(tmp_path: Path) -> None:
    model_a = FakeEmbedProvider("model-a", bias=0.0)
    model_b = FakeEmbedProvider("model-b", bias=0.2)

    svc = _make_service(tmp_path)
    svc.embed_provider = model_a

    # Create 5 entries across light & dark
    for idx, text in enumerate(
        [
            "上午去喝了拿铁咖啡，心情很好。",
            "下午研究量子物理实验笔记。",
            "晚上散步时买了一杯星巴克。",
            "今天整理了书架和备忘录。",
            "周末打算去海边吹风。",
        ],
        start=1,
    ):
        svc.ink(
            target_type="diary",
            segments=[{"content": text, "sensitivity": "light"}],
            occurred_start=f"2026-12-0{idx}T10:00:00+08:00",
            server_received_at=f"2026-12-0{idx}T10:00:00+08:00",
        )

    # Index under model-a first
    res_a = reindex_embeddings(svc, model_a, batch_size=2, clear_old_models=False)
    assert res_a["model_name"] == "model-a"
    assert res_a["indexed_parts"] == 5
    assert res_a["batches"] == 3  # ceil(5 / 2)
    assert [len(c) for c in model_a.calls] == [2, 2, 1]

    # Switch live service to model-b BEFORE reindexing -> recall MUST stay live & degrade to BM25!
    svc.embed_provider = model_b
    degraded = svc.recall("咖啡", mode="hybrid", limit=5)
    assert degraded["degraded_to_bm25"] is True
    assert degraded["used_vector"] is False
    assert degraded["embed_model"] == "model-b"
    assert degraded["total"] >= 1
    assert any("咖啡" in hit["content"] for hit in degraded["results"])

    # Build model-b embeddings FIRST without clearing model-a yet
    res_b = reindex_embeddings(svc, model_b, batch_size=2, clear_old_models=False)
    assert res_b["model_name"] == "model-b"
    assert res_b["indexed_parts"] == 5
    assert res_b["batches"] == 3
    assert res_b["cleared_old_models"] == 0

    with svc.db.read_conn() as conn:
        counts = dict(
            conn.execute(
                "SELECT model_name, COUNT(*) FROM part_embeddings GROUP BY model_name"
            ).fetchall()
        )
    assert counts == {"model-a": 5, "model-b": 5}

    # Recall under model-b now hits vectors (even for semantic match "latte" -> "咖啡"/"星巴克")
    vec_hit = svc.recall("latte", mode="hybrid", limit=5, min_vector_similarity=0.45)
    assert vec_hit["used_vector"] is True
    assert vec_hit["degraded_to_bm25"] is False
    assert vec_hit["embed_model"] == "model-b"
    assert any("vector" in hit["matched_via"] for hit in vec_hit["results"])
    assert any("咖啡" in hit["content"] or "星巴克" in hit["content"] for hit in vec_hit["results"])

    # Reindex with clear_old_models=True cleans up model-a AFTER model-b succeeds
    res_b_clean = reindex_embeddings(svc, model_b, batch_size=4, clear_old_models=True)
    assert res_b_clean["cleared_old_models"] == 5
    assert res_b_clean["indexed_parts"] == 5

    with svc.db.read_conn() as conn:
        counts_after = dict(
            conn.execute(
                "SELECT model_name, COUNT(*) FROM part_embeddings GROUP BY model_name"
            ).fetchall()
        )
    assert counts_after == {"model-b": 5}


# ---------------------------------------------------------------------------
# 3. OB 700+ Bucket Migration (JSON / JSONL / SQLite, Dry-Run, Rules, Idempotency)
# ---------------------------------------------------------------------------


def _build_synthetic_ob_buckets() -> list[dict[str, Any]]:
    long_content = (
        "# 第一部分 背景\n"
        + ("这是一段很长的历史专题记录，用于测试超过八百字时的规则切分与大模型切分分支。" * 18)
        + "\n\n# 第二部分 进展\n"
        + ("我们在第二部分继续记录详细方案和踩坑总结，确保按标题段落拆成多个检索片段。" * 18)
    )
    assert len(long_content) > 800

    return [
        # 1 & 2: Two pinned light profile buckets -> merged cleanly into boot:profile
        {
            "id": "ob_pin_1",
            "kind": "pinned",
            "title": "基础信息",
            "content": "用户住在上海，喜欢极简本地工具。",
            "sensitivity": "light",
            "created_at": "2026-08-01T10:00:00+08:00",
        },
        {
            "id": "ob_pin_2",
            "kind": "pinned",
            "title": "饮食偏好",
            "content": "不吃香菜，喜欢美式和乌龙茶。",
            "sensitivity": "light",
            "created_at": "2026-08-02T10:00:00+08:00",
        },
        # 3: Pinned code rules -> boot:code_rules
        {
            "id": "ob_pin_code",
            "kind": "pinned",
            "tags": ["code_rules"],
            "title": "工程规矩",
            "content": "Python 项目统一使用类型标注和 pytest 临时库测试。",
            "sensitivity": "light",
            "created_at": "2026-08-03T10:00:00+08:00",
        },
        # 4: Pinned dark -> boot:intimate
        {
            "id": "ob_pin_dark",
            "kind": "pinned",
            "title": "私密偏好",
            "content": "OB_DARK_BOOT_PREFERENCE_ONLY_IN_INTIMATE",
            "sensitivity": "dark",
            "created_at": "2026-08-04T10:00:00+08:00",
        },
        # 5: Topic/project (>800 chars) -> topic:apollo-engine
        {
            "id": "ob_topic_long",
            "kind": "project",
            "project": "Apollo Engine",
            "title": "Apollo 架构长笔记",
            "content": long_content,
            "sensitivity": "light",
            "created_at": "2026-11-20T15:00:00+08:00",
        },
        # 6: Recent diary (within 35 days of 2026-12-09) -> gets summary jobs
        {
            "id": "ob_diary_recent",
            "kind": "session",
            "title": "周末咖啡馆",
            "content": "最近一起去新开的独立咖啡馆写了半天代码，气氛很放松。",
            "sensitivity": "light",
            "created_at": "2026-12-01T14:30:00+08:00",
            "keep_longer": True,
        },
        # 7: Old diary (> 35 days before 2026-12-09) -> NO summary jobs!
        {
            "id": "ob_diary_old",
            "kind": "diary",
            "title": "秋游记录",
            "content": "两个月前去杭州西湖边散步拍了很多胶片照片。",
            "sensitivity": "light",
            "created_at": "2026-09-15T16:00:00+08:00",
        },
        # 8: Superseded bucket -> imported & immediately marked parts.superseded_at (or skipped)
        {
            "id": "ob_superseded_1",
            "kind": "diary",
            "status": "superseded",
            "title": "旧住址",
            "content": "曾经住在浦东旧公寓（已搬家过期）。",
            "sensitivity": "light",
            "created_at": "2026-07-10T09:00:00+08:00",
            "superseded_at": "2026-10-01T09:00:00+08:00",
        },
        # 9: Sealed bucket -> conservatively forced to dark!
        {
            "id": "ob_sealed_1",
            "kind": "diary",
            "status": "sealed",
            "title": "封存日记",
            "content": "OB_SEALED_CONTENT_MUST_BE_DARK",
            "sensitivity": "light",  # even if source erroneously says light, sealed overrides to dark!
            "created_at": "2026-10-20T22:00:00+08:00",
        },
        # 10: Ambiguous / unknown kind & missing timestamp -> conservatively forced to dark & flagged in anomalies!
        {
            "id": "ob_ambiguous_1",
            "kind": "mystery_fragment",
            "title": "模糊碎片",
            "content": "OB_AMBIGUOUS_CONTENT_MUST_BE_DARK",
        },
    ]


def test_load_ob_buckets_supports_json_jsonl_and_sqlite(tmp_path: Path) -> None:
    sample = _build_synthetic_ob_buckets()[:4]

    # 1. JSON array
    json_file = tmp_path / "ob.json"
    json_file.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    assert len(load_ob_buckets(json_file)) == 4

    # 2. JSONL
    jsonl_file = tmp_path / "ob.jsonl"
    jsonl_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sample), encoding="utf-8")
    assert len(load_ob_buckets(jsonl_file)) == 4

    # 3. SQLite `memories` table
    sqlite_mem = tmp_path / "ob_memories.db"
    conn = sqlite3.connect(str(sqlite_mem))
    conn.execute(
        "CREATE TABLE memories (id TEXT, kind TEXT, title TEXT, content TEXT, sensitivity TEXT, tags TEXT, created_at TEXT)"
    )
    for row in sample:
        conn.execute(
            "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                row["id"],
                row.get("kind"),
                row.get("title"),
                row.get("content"),
                row.get("sensitivity"),
                json.dumps(row.get("tags", []), ensure_ascii=False),
                row.get("created_at"),
            ),
        )
    conn.commit()
    conn.close()
    loaded_mem = load_ob_buckets(sqlite_mem)
    assert len(loaded_mem) == 4
    assert loaded_mem[2]["tags"] == ["code_rules"]

    # 4. SQLite `buckets` table
    sqlite_bkt = tmp_path / "ob_buckets.sqlite"
    conn2 = sqlite3.connect(str(sqlite_bkt))
    conn2.execute("CREATE TABLE buckets (id TEXT, type TEXT, content TEXT, created_at TEXT)")
    conn2.execute("INSERT INTO buckets VALUES ('b1', 'diary', 'hello sqlite bucket', '2026-12-01T10:00:00+08:00')")
    conn2.commit()
    conn2.close()
    loaded_bkt = load_ob_buckets(sqlite_bkt)
    assert len(loaded_bkt) == 1
    assert loaded_bkt[0]["id"] == "b1"


def test_ob_migration_dry_run_routing_idempotency_35d_cutoff_and_queue_protection(tmp_path: Path) -> None:
    buckets = _build_synthetic_ob_buckets()
    source_file = tmp_path / "ob_export.json"
    source_file.write_text(json.dumps(buckets, ensure_ascii=False), encoding="utf-8")

    now_iso_str = "2026-12-09T12:00:00+08:00"
    cfg = RosemaryConfig(db_path=tmp_path / "rosemary.db", user_tz="Asia/Shanghai", day_cutoff="00:00")

    # 1. Dry-Run Report Verification (read-only, DB doesn't even exist yet!)
    report = dry_run_ob_migration(source_file, cfg, split_mode="rule", skip_superseded=False, now=now_iso_str)
    assert not (tmp_path / "rosemary.db").exists()
    assert report["dry_run"] is True
    assert report["total_buckets"] == 10
    assert report["summary_cutoff_date"] == "2026-11-04"
    assert report["routing_counts"]["boot"] == 4
    assert report["routing_counts"]["topic"] == 1
    assert report["routing_counts"]["diary"] == 5  # recent + old + superseded + sealed + ambiguous
    assert report["routing_counts"]["superseded"] == 1
    assert report["routing_counts"]["skipped"] == 0
    assert report["sensitivity_counts"]["conservative_dark"] == 2  # sealed + ambiguous
    assert len(report["samples"]["conservative_dark_review"]) == 2
    assert any(a["ob_id"] == "ob_ambiguous_1" for a in report["anomalies"]["missing_timestamps"])
    assert any(a["ob_id"] == "ob_topic_long" for a in report["anomalies"]["oversized_buckets"])
    assert report["boot_merge_plan"]["boot:profile"] == ["ob_pin_1", "ob_pin_2"]
    assert report["boot_merge_plan"]["boot:code_rules"] == ["ob_pin_code"]
    assert report["boot_merge_plan"]["boot:intimate"] == ["ob_pin_dark"]
    assert report["estimated_derivation"]["short_rule_direct_count"] == 9
    assert report["estimated_derivation"]["long_bucket_count"] == 1
    assert report["estimated_derivation"]["estimated_llm_split_jobs"] == 0
    assert report["estimated_derivation"]["recent_35d_summary_days"] == 1  # 2026-12-01 only (undated skips 35d)
    assert report["estimated_derivation"]["older_than_35d_diary_days"] == 4  # 2026-09-15, 2026-07-10, 2026-10-20, 1970-01-01
    assert report["estimated_derivation"]["estimated_embedding_batches"] >= 1

    # 2. Execute migration in rule mode with FakeEmbedProvider (batch_size=4)
    svc = RosemaryService(cfg)
    embedder = FakeEmbedProvider("embed-v1")
    res1 = run_ob_migration(
        svc,
        source_file,
        split_mode="rule",
        skip_superseded=False,
        embed_provider=embedder,
        embed_batch_size=4,
        now=now_iso_str,
    )

    assert res1["imported"] == 10
    assert res1["deduplicated"] == 0
    assert res1["skipped"] == 0
    assert res1["superseded_marked"] == 1
    assert res1["llm_derive_jobs_enqueued"] == 0
    assert res1["embedded_parts"] >= 10
    assert res1["embedding_batches"] >= 3
    assert all(len(call) <= 4 for call in embedder.calls)
    assert "2026-12-01" in res1["recent_35d_summary_days"]
    assert "2026-09-15" in res1["older_diary_days_no_summary"]

    # Verify boot merge: boot:profile has 1 entry containing BOTH ob_pin_1 and ob_pin_2
    profile_doc = svc.leaf("get_doc", doc_id="boot:profile")
    assert profile_doc["total"] == 1
    profile_text = profile_doc["entries"][0]["segments"][0]["content"]
    assert "基础信息" in profile_text and "饮食偏好" in profile_text
    assert profile_doc["entries"][0]["meta"]["ob_ids"] == ["ob_pin_1", "ob_pin_2"]

    # Verify boot:code_rules & boot:intimate isolation
    code_doc = svc.leaf("get_doc", doc_id="boot:code_rules")
    assert code_doc["total"] == 1
    assert "pytest" in code_doc["entries"][0]["segments"][0]["content"]
    dark_boot = svc.leaf("get_doc", doc_id="boot:intimate", include_dark=True)
    assert "OB_DARK_BOOT_PREFERENCE_ONLY_IN_INTIMATE" in dark_boot["entries"][0]["segments"][0]["content"]

    # Verify >800-char topic was rule-split into multiple `rule_split` parts with derivation_status='ready'
    with svc.db.read_conn() as conn:
        topic_entry = conn.execute(
            "SELECT * FROM entries WHERE idempotency_key = 'ob_migrate:ob_topic_long'"
        ).fetchone()
        assert topic_entry is not None
        assert topic_entry["derivation_status"] == "ready"
        topic_parts = conn.execute(
            "SELECT source, content FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (topic_entry["id"],),
        ).fetchall()
        assert len(topic_parts) >= 2
        assert all(p["source"] == "rule_split" for p in topic_parts)
        assert all("Apollo" in p["content"] for p in topic_parts)

        # Verify <=800-char diary got 1:1 rule_split part with date/title context & derivation_status='ready'
        recent_entry = conn.execute(
            "SELECT * FROM entries WHERE idempotency_key = 'ob_migrate:ob_diary_recent'"
        ).fetchone()
        assert recent_entry is not None
        assert recent_entry["derivation_status"] == "ready"
        recent_meta = json.loads(recent_entry["meta_json"])
        assert recent_meta["source"] == "ob_migrate"
        assert recent_meta["ob_id"] == "ob_diary_recent"
        recent_parts = conn.execute(
            "SELECT source, content FROM parts WHERE entry_id = ?",
            (recent_entry["id"],),
        ).fetchall()
        assert len(recent_parts) == 1
        assert recent_parts[0]["source"] == "rule_split"
        assert "2026-12-01" in recent_parts[0]["content"]
        assert "周末咖啡馆" in recent_parts[0]["content"]

        # Verify superseded bucket has parts.superseded_at set immediately
        sup_parts = conn.execute(
            """
            SELECT p.superseded_at, p.supersede_reason
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            WHERE e.idempotency_key = 'ob_migrate:ob_superseded_1'
            """
        ).fetchall()
        assert len(sup_parts) == 1
        assert sup_parts[0]["superseded_at"] == "2026-10-01T09:00:00+08:00"
        assert sup_parts[0]["supersede_reason"] == "ob_migrated_superseded"

        # Verify sealed & ambiguous buckets were conservatively routed to dark!
        for dark_key in ("ob_migrate:ob_sealed_1", "ob_migrate:ob_ambiguous_1"):
            erow = conn.execute(
                "SELECT has_dark, raw_segments_json FROM entries WHERE idempotency_key = ?",
                (dark_key,),
            ).fetchone()
            assert erow is not None
            assert int(erow["has_dark"]) == 1
            segs = json.loads(erow["raw_segments_json"])
            assert all(s["sensitivity"] == "dark" for s in segs)

        # Verify 35-day summary cutoff: recent 2026-12-01 HAS summary rows/jobs, older 2026-09-15/07-10/10-20 have NONE!
        summary_periods = {
            (r["granularity"], r["period_key"])
            for r in conn.execute("SELECT granularity, period_key FROM summaries").fetchall()
        }
        assert ("day", "2026-12-01") in summary_periods
        assert ("day", "2026-09-15") not in summary_periods
        assert ("day", "2026-07-10") not in summary_periods
        assert ("day", "2026-10-20") not in summary_periods

        # Verify QUEUE PROTECTION: ALL jobs queued by migration have priority=10 AND skip_conflict_check=True!
        all_jobs = conn.execute("SELECT job_type, priority, payload_json FROM jobs").fetchall()
        assert len(all_jobs) > 0
        assert all(j["job_type"] == "refresh_summary" for j in all_jobs)  # zero LLM derive_entry in rule mode
        for job in all_jobs:
            assert int(job["priority"]) == 10
            payload = json.loads(job["payload_json"])
            assert payload.get("skip_conflict_check") is True
            assert payload.get("period_key") not in {"2026-09-15", "2026-07-10", "2026-10-20"}

    # 3. Verify 100% resumable idempotency: re-running exact same source creates ZERO duplicates!
    res2 = run_ob_migration(
        svc,
        source_file,
        split_mode="rule",
        skip_superseded=False,
        embed_provider=embedder,
        embed_batch_size=4,
        now=now_iso_str,
    )
    assert res2["imported"] == 0
    assert res2["deduplicated"] == 10
    assert res2["embedded_parts"] == 0

    with svc.db.read_conn() as conn:
        # 3 boot entries (profile merged + code_rules + intimate) + 1 topic + 5 diaries = 9 entries
        entry_total = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    assert entry_total == 9


def test_ob_migration_llm_split_mode_and_skip_superseded(tmp_path: Path) -> None:
    buckets = _build_synthetic_ob_buckets()
    source_file = tmp_path / "ob_llm.json"
    source_file.write_text(json.dumps(buckets, ensure_ascii=False), encoding="utf-8")

    svc = _make_service(tmp_path, db_name="llm_mode.db")
    res = run_ob_migration(
        svc,
        source_file,
        split_mode="llm",
        skip_superseded=True,
        now="2026-12-09T12:00:00+08:00",
    )

    assert res["skipped"] == 1  # ob_superseded_1 skipped
    assert res["superseded_marked"] == 0
    assert res["llm_derive_jobs_enqueued"] == 1  # ONLY ob_topic_long (>800 chars)

    with svc.db.read_conn() as conn:
        sup_exists = conn.execute(
            "SELECT COUNT(*) FROM entries WHERE idempotency_key = 'ob_migrate:ob_superseded_1'"
        ).fetchone()[0]
        assert sup_exists == 0

        derive_jobs = conn.execute(
            "SELECT priority, payload_json FROM jobs WHERE job_type = 'derive_entry'"
        ).fetchall()
        assert len(derive_jobs) == 1
        assert int(derive_jobs[0]["priority"]) == 10
        payload = json.loads(derive_jobs[0]["payload_json"])
        assert payload["skip_conflict_check"] is True

        # Every single job in queue has priority == 10 & skip_conflict_check == True
        for row in conn.execute("SELECT priority, payload_json FROM jobs").fetchall():
            assert int(row["priority"]) == 10
            assert json.loads(row["payload_json"]).get("skip_conflict_check") is True


# ---------------------------------------------------------------------------
# 4. Operations CLI Tests
# ---------------------------------------------------------------------------


def test_cli_backup_export_purge_gc_trash_migrate_and_seal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_test.db"
    svc = _make_service(tmp_path, db_name="cli_test.db")

    # Seed data: light + dark entries, a trashed expired entry, and a past diary day
    e1 = svc.ink(
        target_type="diary",
        segments=[
            {"content": "CLI 测试明区记录", "sensitivity": "light"},
            {"content": "CLI_DARK_SECRET", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-08T18:00:00+08:00",
        server_received_at="2026-12-08T18:00:00+08:00",
    )
    e_trash = svc.ink(
        target_type="diary",
        segments=[{"content": "即将过期的回收站记录", "sensitivity": "light"}],
        occurred_start="2026-11-01T10:00:00+08:00",
        server_received_at="2026-11-01T10:00:00+08:00",
    )
    svc.mend(
        action="soft_delete",
        entry_id=e_trash["entry_id"],
        reason="old note",
        now="2026-11-02T10:00:00+08:00",
    )

    # 1. `backup` -> VACUUM INTO + PRAGMA integrity_check + updates last_backup_at + prints SHA-256
    snap_path = tmp_path / "snapshots" / "backup.db"
    rc = cli_main(["--db", str(db_path), "backup", "--output", str(snap_path), "--now", "2026-12-09T12:00:00+08:00"])
    assert rc == 0
    backup_out = json.loads(capsys.readouterr().out)
    assert backup_out["ok"] is True
    assert len(backup_out["sha256"]) == 64
    assert backup_out["integrity_check"] == "ok"
    assert backup_out["last_backup_at"] == "2026-12-09T12:00:00+08:00"
    assert snap_path.exists()
    assert verify_sqlite_integrity(snap_path) == "ok"
    assert svc.get_backup_status(now="2026-12-09T12:05:00+08:00")["last_backup_at"] == "2026-12-09T12:00:00+08:00"

    # 2. `export` (light-only & with --include-dark)
    exp_dir = tmp_path / "cli_export"
    rc = cli_main(["--db", str(db_path), "export", "--output", str(exp_dir), "--include-dark"])
    assert rc == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["light"]["total_files"] >= 1
    assert exp_out["dark"]["total_files"] >= 1
    assert "CLI_DARK_SECRET" not in (exp_dir / "light" / "diary" / "2026-12-08.md").read_text(encoding="utf-8")
    assert "CLI_DARK_SECRET" in (exp_dir / "dark" / "diary" / "2026-12-08.md").read_text(encoding="utf-8")

    # 3. `seal-summaries` & `worker --drain`
    rc = cli_main(["--db", str(db_path), "seal-summaries", "--now", "2026-12-09T12:00:00+08:00"])
    assert rc == 0
    seal_out = json.loads(capsys.readouterr().out)
    assert seal_out["current_business_date"] == "2026-12-09"
    assert any(day == "2026-12-08" for day, _ in seal_out["sealed_days"])

    rc = cli_main(["--db", str(db_path), "worker", "--drain", "--max-jobs", "20", "--now", "2026-12-09T12:00:00+08:00"])
    assert rc == 0
    worker_out = json.loads(capsys.readouterr().out)
    assert worker_out["mode"] == "drain"

    # 4. `gc-trash` purges expired trash entry (deleted 2026-11-02 -> purge_after 2026-12-02 <= 2026-12-09)
    rc = cli_main(["--db", str(db_path), "gc-trash", "--now", "2026-12-09T12:00:00+08:00"])
    assert rc == 0
    gc_out = json.loads(capsys.readouterr().out)
    assert e_trash["entry_id"] in gc_out["purged_entry_ids"]

    # 5. `purge` MUST refuse without --yes, and completely purge all tables WITH --yes
    rc_refused = cli_main(["--db", str(db_path), "purge", "--entry-id", e1["entry_id"]])
    captured_refused = capsys.readouterr()
    assert rc_refused != 0
    assert "--yes" in captured_refused.err
    # Entry still exists!
    assert svc.leaf("get_entry", entry_id=e1["entry_id"])["entry"]["id"] == e1["entry_id"]

    # Add a dummy embedding on e1's part to verify purge cleans part_embeddings too
    with svc.db.write_tx() as conn:
        pids = [r["id"] for r in conn.execute("SELECT id FROM parts WHERE entry_id = ?", (e1["entry_id"],)).fetchall()]
        assert pids
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, 'test-m', 1, X'0000803f')",
            (pids[0],),
        )

    rc_purged = cli_main(["--db", str(db_path), "purge", "--entry-id", e1["entry_id"], "--yes"])
    assert rc_purged == 0
    purge_out = json.loads(capsys.readouterr().out)
    assert purge_out["purged"] is True

    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM entries WHERE id = ?", (e1["entry_id"],)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM entry_revisions WHERE entry_id = ?", (e1["entry_id"],)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM parts WHERE entry_id = ?", (e1["entry_id"],)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM parts_fts WHERE part_id = ?", (pids[0],)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM part_embeddings WHERE part_id = ?", (pids[0],)).fetchone()[0] == 0

    # 6. `migrate-ob --dry-run`
    ob_fixture = tmp_path / "cli_ob.json"
    ob_fixture.write_text(
        json.dumps(
            [{"id": "ob_1", "kind": "diary", "content": "一条测试老桶", "sensitivity": "light", "created_at": "2026-12-02T10:00:00+08:00"}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rc_mig = cli_main(["--db", str(db_path), "migrate-ob", "--source", str(ob_fixture), "--dry-run"])
    assert rc_mig == 0
    mig_out = json.loads(capsys.readouterr().out)
    assert mig_out["dry_run"] is True
    assert mig_out["total_buckets"] == 1


def test_cli_installed_entrypoint_smoke() -> None:
    exe_path = Path(sys.executable).parent / ("rosemary.exe" if sys.platform == "win32" else "rosemary")
    assert exe_path.exists(), f"Expected installed CLI script at {exe_path}"
    proc = subprocess.run(
        [str(exe_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0
    for subcmd in (
        "serve",
        "stdio",
        "worker",
        "backup",
        "export",
        "purge",
        "gc-trash",
        "reindex-embeddings",
        "migrate-ob",
        "seal-summaries",
    ):
        assert subcmd in proc.stdout


# ---------------------------------------------------------------------------
# 5. Ops Script, Docs & Container Sanity Assertions
# ---------------------------------------------------------------------------


def test_ops_script_prompt_env_dockerfile_and_readme_templates() -> None:
    # scripts/backup.sh
    backup_sh = REPO_ROOT / "scripts" / "backup.sh"
    assert backup_sh.exists()
    raw_sh = backup_sh.read_bytes()
    assert b"\r\n" not in raw_sh, "scripts/backup.sh must use LF line endings"
    sh_text = raw_sh.decode("utf-8")
    for token in (
        "VACUUM INTO",
        "PRAGMA integrity_check",
        "gzip",
        'age -r "$AGE_RECIPIENT"',
        "trap ",
        "BACKUP_ALERT_WEBHOOK",
        "last_backup_at",
        "PRIVATE key",
    ):
        assert token in sh_text

    # PROMPT.md
    prompt_md = REPO_ROOT / "PROMPT.md"
    assert prompt_md.exists()
    prompt_text = prompt_md.read_text(encoding="utf-8")
    for token in (
        "wake",
        "ink",
        "leaf",
        "recall",
        "mend",
        "occurred_start",
        "boot:intimate",
        "patch_entry",
        "keep_longer",
        "verbatim",
        "playful",
        "30 天",
        "purge",
    ):
        assert token in prompt_text

    # .env.example
    env_example = REPO_ROOT / ".env.example"
    assert env_example.exists()
    env_text = env_example.read_text(encoding="utf-8")
    assert "ROSEMARY_BACKUP_ENDPOINT_ENABLED=false" in env_text
    assert "ROSEMARY_AUTH_TOKENS=" in env_text
    assert "ROSEMARY_LLM_BASE_URL=" in env_text
    assert "ROSEMARY_EMBED_BASE_URL=" in env_text
    assert "AGE_RECIPIENT=" in env_text
    assert "BACKUP_ALERT_WEBHOOK=" in env_text
    assert "sk-" not in env_text  # zero real API keys

    # Dockerfile
    dockerfile = REPO_ROOT / "Dockerfile"
    assert dockerfile.exists()
    docker_text = dockerfile.read_text(encoding="utf-8")
    assert "EXPOSE 8000" in docker_text
    assert "HEALTHCHECK" in docker_text
    assert "/health" in docker_text
    assert "mkdir -p /data" in docker_text
    assert "ROSEMARY_DB_PATH=/data/rosemary.db" in docker_text
    assert ".db" not in docker_text.replace("/data/rosemary.db", "")

    # README.md (Simplified Chinese default) & README_EN.md (English)
    readme = REPO_ROOT / "README.md"
    assert readme.exists()
    readme_text = readme.read_text(encoding="utf-8")
    for token in (
        "age",
        "scripts/backup.sh",
        "至少 2 处",
        "每月一次",
        "ROSEMARY_BACKUP_ENDPOINT_ENABLED=false",
        "dark",
    ):
        assert token in readme_text

    readme_en = REPO_ROOT / "README_EN.md"
    assert readme_en.exists()
    readme_en_lower = readme_en.read_text(encoding="utf-8").lower()
    for token in (
        "age",
        "scripts/backup.sh",
        "at least two",
        "monthly",
        "rosemary_backup_endpoint_enabled=false",
        "dark",
    ):
        assert token in readme_en_lower


def test_ob_plain_tar_duplicate_ob_id_disambiguation_boot_isolation_and_idempotent_rerun(
    tmp_path: Path,
) -> None:
    """Duplicate ob_id within one .obplain.tar (active vs archive, pinned boot vs archive, exact dup) must not crash."""
    import io
    import tarfile

    tar_path = tmp_path / "dup_ids.obplain.tar"
    files = {
        # 1. Pinned permanent bucket -> boot:profile, shares id `1564263fb043` with archive snapshot
        "data/permanent/core_1564263fb043.md": (
            "---\n"
            "id: 1564263fb043\n"
            "name: 核心设定\n"
            "pinned: true\n"
            "sealed: false\n"
            "created: 2026-08-01T10:00:00+08:00\n"
            "---\n"
            "最新版核心个人设定内容。\n"
        ),
        "data/archive/core_old_1564263fb043.md": (
            "---\n"
            "id: 1564263fb043\n"
            "name: 核心设定旧版\n"
            "sealed: false\n"
            "created: 2026-07-01T10:00:00+08:00\n"
            "---\n"
            "早期旧版本核心设定快照，内容不同。\n"
        ),
        # 2. Active dynamic bucket + archive snapshot sharing id `abc123456789` with different content
        "data/dynamic/project_abc123456789.md": (
            "---\n"
            "id: abc123456789\n"
            "name: 迁徙项目\n"
            "domain: [编程]\n"
            "sealed: false\n"
            "created: 2026-10-10T10:00:00+08:00\n"
            "---\n"
            "最新活跃版项目进展记录。\n"
        ),
        "data/archive/project_old_abc123456789.md": (
            "---\n"
            "id: abc123456789\n"
            "name: 迁徙项目旧版\n"
            "sealed: false\n"
            "created: 2026-09-10T10:00:00+08:00\n"
            "---\n"
            "归档目录里的早期项目草稿内容。\n"
        ),
        # 3. Exact duplicate content sharing id `dup999999999` across feel and archive -> second skipped
        "data/feel/note_dup999999999.md": (
            "---\n"
            "id: dup999999999\n"
            "name: 相同笔记\n"
            "sealed: false\n"
            "created: 2026-11-01T12:00:00+08:00\n"
            "---\n"
            "一模一样的重复正文内容。\n"
        ),
        "data/archive/note_dup999999999.md": (
            "---\n"
            "id: dup999999999\n"
            "name: 相同笔记\n"
            "sealed: false\n"
            "created: 2026-11-01T12:00:00+08:00\n"
            "---\n"
            "一模一样的重复正文内容。\n"
        ),
    }

    with tarfile.open(tar_path, "w") as tf:
        for rel_name, text in files.items():
            raw = text.encode("utf-8")
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))

    svc = _make_service(tmp_path)
    now_str = "2026-12-27T23:00:00+08:00"

    # Dry-run transparently surfaces exact duplicates skipped and differing duplicates disambiguated
    preview = dry_run_ob_migration(tar_path, svc.config, split_mode="rule", now=now_str)
    assert preview["dry_run"] is True
    assert preview["routing_counts"]["skipped"] == 1
    assert [x["ob_id"] for x in preview["anomalies"]["duplicate_ob_ids_skipped"]] == ["dup999999999"]
    disamb_ids = {x["ob_id"] for x in preview["anomalies"]["duplicate_ob_ids_disambiguated"]}
    assert disamb_ids == {"1564263fb043", "abc123456789"}

    # First run succeeds cleanly with zero ConflictError
    res1 = run_ob_migration(svc, tar_path, split_mode="rule", now=now_str)
    assert res1["imported"] == 5
    assert res1["deduplicated"] == 0
    assert res1["skipped"] == 1

    with svc.db.read_conn() as conn:
        rows = conn.execute(
            """
            SELECT d.doc_type, d.slug, e.idempotency_key
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.deleted_at IS NULL
            ORDER BY e.idempotency_key ASC
            """
        ).fetchall()
    keys = [str(r["idempotency_key"]) for r in rows]
    assert len(keys) == 5
    assert len(set(keys)) == 5
    # Boot entry uses isolated ob_migrate:boot:<slug>:<token> namespace
    assert any(k.startswith("ob_migrate:boot:boot:profile:1564263fb043") for k in keys)
    # Active dynamic topic retains bare ob_migrate:<ob_id>, while archive snapshot is deterministically disambiguated
    assert "ob_migrate:abc123456789" in keys
    assert any(k.startswith("ob_migrate:abc123456789:") for k in keys)
    assert any(k.startswith("ob_migrate:1564263fb043:") for k in keys)
    assert "ob_migrate:dup999999999" in keys

    # Second run on the exact same archive is 100% idempotent with zero conflicts
    res2 = run_ob_migration(svc, tar_path, split_mode="rule", now=now_str)
    assert res2["imported"] == 0
    assert res2["deduplicated"] == 5
    assert res2["skipped"] == 1
