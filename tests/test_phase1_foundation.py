"""Phase 1 unit tests: Foundation, Config, Timezone/Sensitivity Rules, SQLite Schema."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from rosemary.config import RosemaryConfig
from rosemary.db import Database
from rosemary.sensitivity import SensitivityScanner
from rosemary.time_utils import (
    compute_diary_date,
    format_absolute_date,
    iso_week_key,
    monday_of,
    now_iso,
    parse_day_cutoff,
    parse_iso,
    to_user_tz,
)


# ---------------------------------------------------------------------------
# 1. Config tests
# ---------------------------------------------------------------------------


def test_config_defaults() -> None:
    cfg = RosemaryConfig()
    assert cfg.user_tz == "Asia/Shanghai"
    assert cfg.day_cutoff == "00:00"
    assert cfg.trash_retention_days == 30
    assert cfg.auth_tokens == []
    assert cfg.llm_api_key == ""
    assert cfg.embed_api_key == ""
    assert cfg.sensitive_wordlist_path is None


def test_config_from_env_multitoken_and_custom_openai_providers(tmp_path: Path) -> None:
    wordlist = tmp_path / "custom_wordlist.json"
    env = {
        "ROSEMARY_DB_PATH": str(tmp_path / "rosemary.db"),
        "USER_TZ": "Asia/Tokyo",
        "DAY_CUTOFF": "03:30",
        "ROSEMARY_AUTH_TOKENS": " alpha-token , beta-token, , alpha-token , gamma ",
        "LLM_BASE_URL": "http://localhost:11434/v1",
        "LLM_API_KEY": "ollama-local-no-prefix",
        "LLM_MODEL": "deepseek-chat",
        "EMBED_BASE_URL": "https://api.siliconflow.cn/v1",
        "EMBED_API_KEY": "non-sk-custom-key-999",
        "EMBED_MODEL": "BAAI/bge-m3",
        "SENSITIVE_WORDLIST_PATH": str(wordlist),
        "TRASH_RETENTION_DAYS": "45",
    }
    cfg = RosemaryConfig.from_env(env)
    assert cfg.db_path == tmp_path / "rosemary.db"
    assert cfg.user_tz == "Asia/Tokyo"
    assert cfg.day_cutoff == "03:30"
    assert cfg.auth_tokens == ["alpha-token", "beta-token", "gamma"]
    assert cfg.llm_base_url == "http://localhost:11434/v1"
    assert cfg.llm_api_key == "ollama-local-no-prefix"
    assert cfg.llm_model == "deepseek-chat"
    assert cfg.embed_base_url == "https://api.siliconflow.cn/v1"
    assert cfg.embed_api_key == "non-sk-custom-key-999"
    assert cfg.embed_model == "BAAI/bge-m3"
    assert cfg.sensitive_wordlist_path == wordlist
    assert cfg.trash_retention_days == 45

    # Explicit overrides beat env vars
    overridden = RosemaryConfig.from_env(env, user_tz="UTC", day_cutoff="00:00", auth_tokens=["only-one"])
    assert overridden.user_tz == "UTC"
    assert overridden.day_cutoff == "00:00"
    assert overridden.auth_tokens == ["only-one"]


@pytest.mark.parametrize("bad_cutoff", ["24:00", "25:00", "12:60", "-01:00", "3:00", "abc", ""])
def test_config_rejects_invalid_day_cutoff(bad_cutoff: str) -> None:
    with pytest.raises(ValidationError):
        RosemaryConfig(day_cutoff=bad_cutoff)


def test_config_rejects_invalid_timezone_and_retention() -> None:
    with pytest.raises(ValidationError):
        RosemaryConfig(user_tz="NotA/RealTimezone")
    with pytest.raises(ValidationError):
        RosemaryConfig(trash_retention_days=0)


# ---------------------------------------------------------------------------
# 2. Timezone & Diary Date tests
# ---------------------------------------------------------------------------


def test_now_iso_and_parse_iso() -> None:
    ts = now_iso("Asia/Shanghai")
    assert ts.endswith("+08:00")
    parsed = parse_iso(ts)
    assert parsed.tzinfo is not None

    # Z suffix and naive timestamps
    utc_dt = parse_iso("2026-12-09T12:00:00Z")
    assert utc_dt.utcoffset() == timezone.utc.utcoffset(None)
    assert to_user_tz(utc_dt, "Asia/Shanghai").hour == 20

    naive_dt = parse_iso("2026-12-09T10:00:00", default_tz="Asia/Shanghai")
    assert naive_dt.isoformat() == "2026-12-09T10:00:00+08:00"


def test_compute_diary_date_cutoffs_and_backfill() -> None:
    # 00:00 cutoff
    assert compute_diary_date("2026-12-09T23:59:59+08:00", "Asia/Shanghai", "00:00") == "2026-12-09"
    assert compute_diary_date("2026-12-10T00:00:00+08:00", "Asia/Shanghai", "00:00") == "2026-12-10"

    # 03:00 cutoff (late-night schedule)
    assert compute_diary_date("2026-12-10T02:59:59+08:00", "Asia/Shanghai", "03:00") == "2026-12-09"
    assert compute_diary_date("2026-12-10T03:00:00+08:00", "Asia/Shanghai", "03:00") == "2026-12-10"

    # Overnight backfill: occurred last night, server receives next morning
    assert (
        compute_diary_date(
            occurred_start="2026-12-09T23:45:00+08:00",
            user_tz="Asia/Shanghai",
            day_cutoff="00:00",
            server_received_at="2026-12-10T09:30:00+08:00",
        )
        == "2026-12-09"
    )
    # Without occurred_start, falls back to server_received_at
    assert (
        compute_diary_date(
            occurred_start=None,
            user_tz="Asia/Shanghai",
            day_cutoff="00:00",
            server_received_at="2026-12-10T09:30:00+08:00",
        )
        == "2026-12-10"
    )

    # UTC timestamp converted into user_tz before applying cutoff
    # 2026-12-09T18:30:00Z == 2026-12-10T02:30:00+08:00
    assert compute_diary_date("2026-12-09T18:30:00Z", "Asia/Shanghai", "00:00") == "2026-12-10"
    assert compute_diary_date("2026-12-09T18:30:00Z", "Asia/Shanghai", "03:00") == "2026-12-09"


def test_timezone_change_is_non_retroactive(tmp_path: Path) -> None:
    db = Database(tmp_path / "tz_test.db", user_tz="Asia/Shanghai")
    db.init_db()

    instant_utc = datetime(2026, 12, 9, 18, 30, 0, tzinfo=timezone.utc)
    # Recorded when user is in Asia/Shanghai -> 2026-12-10T02:30:00+08:00 -> diary_date 2026-12-10
    shanghai_iso = to_user_tz(instant_utc, "Asia/Shanghai").isoformat(timespec="seconds")
    shanghai_date = compute_diary_date(shanghai_iso, "Asia/Shanghai", "00:00")
    assert shanghai_date == "2026-12-10"

    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, doc_type, slug, title, diary_date, created_at, updated_at)
            VALUES ('doc-1', 'diary', 'diary:2026-12-10', '2026-12-10', ?, ?, ?)
            """,
            (shanghai_date, shanghai_iso, shanghai_iso),
        )
        conn.execute(
            """
            INSERT INTO entries (
                id, doc_id, seq, content_sha256, occurred_start, recorded_tz,
                author, raw_segments_json, created_at, updated_at
            )
            VALUES ('ent-1', 'doc-1', 1, 'abc', ?, 'Asia/Shanghai', 'mixed', '[]', ?, ?)
            """,
            (shanghai_iso, shanghai_iso, shanghai_iso),
        )

    # Later user switches config to America/New_York
    new_cfg = RosemaryConfig(db_path=tmp_path / "tz_test.db", user_tz="America/New_York", day_cutoff="00:00")
    ny_iso = to_user_tz(instant_utc, new_cfg.user_tz).isoformat(timespec="seconds")
    ny_date = compute_diary_date(ny_iso, new_cfg.user_tz, new_cfg.day_cutoff)
    assert ny_date == "2026-12-09"

    # Stored past entry retains its original recorded_tz, offset, and diary_date untouched
    with db.read_conn() as conn:
        row = conn.execute(
            """
            SELECT e.occurred_start, e.recorded_tz, d.diary_date
            FROM entries e JOIN documents d ON d.id = e.doc_id
            WHERE e.id = 'ent-1'
            """
        ).fetchone()
    assert row["occurred_start"] == "2026-12-10T02:30:00+08:00"
    assert row["recorded_tz"] == "Asia/Shanghai"
    assert row["diary_date"] == "2026-12-10"


def test_format_absolute_date_and_week_helpers() -> None:
    assert format_absolute_date("2026-12-06") == "2026-12-06 (Sun)"
    assert format_absolute_date(date(2026, 12, 7)) == "2026-12-07 (Mon)"
    assert format_absolute_date("2026-12-09") == "2026-12-09 (Wed)"

    # All days Mon..Sun of week 2026-W50 map to Monday 2026-12-07
    for day_num in range(7, 14):
        d = date(2026, 12, day_num)
        assert monday_of(d) == date(2026, 12, 7)
        assert iso_week_key(d) == "2026-W50"

    assert parse_day_cutoff("03:15").total_seconds() == 3 * 3600 + 15 * 60


# ---------------------------------------------------------------------------
# 3. Sensitivity Scanner tests
# ---------------------------------------------------------------------------


def test_sensitivity_scanner_conservative_defaults() -> None:
    scanner = SensitivityScanner()

    # Conservative explicit Chinese & English terms trigger
    assert "做爱" in scanner.scan("昨晚他们做爱了")
    assert "口交" in scanner.scan("提到了口交细节")
    assert "bdsm" in scanner.scan("Tried some BDSM roleplay tonight")
    assert "masturbate" in scanner.scan("Talked about how to masturbate")

    # Ambiguous single Chinese characters MUST NOT trigger
    safe_daily = [
        "今天去亲戚家吃饭，顺便亲了一下小猫",
        "早上赖床到十点才起床，铺好床单",
        "晚上看了一场电影，剧情到了最高潮的地方很精彩",
        "买了新睡衣，准备早点睡觉",
    ]
    for sentence in safe_daily:
        assert scanner.scan(sentence) == [], f"Unexpected hit on: {sentence}"

    # Meta-discussion words MUST NOT trigger
    meta_sentences = [
        "我们来讨论一下明暗分区和暗区隔离设计",
        "亲密关系需要尊重边界，NSFW内容走暗区",
        "这个敏感词表只包含高置信度词，不会误伤明暗规则",
    ]
    for sentence in meta_sentences:
        assert scanner.scan(sentence) == [], f"Unexpected meta hit on: {sentence}"

    # ASCII word boundary prevents substring false positives
    assert scanner.scan("abdsme and notbdsmword should not match") == []

    # Verify default wordlist contains no single Chinese character
    for term in scanner.terms:
        assert not (len(term) == 1 and "\u4e00" <= term <= "\u9fff"), f"Single CJK char in default list: {term}"


def test_sensitivity_scanner_custom_wordlist_and_whitelist(tmp_path: Path) -> None:
    custom_path = tmp_path / "wordlist.json"
    custom_path.write_text(
        json.dumps(
            {
                "add": ["自定义私密词", "customexplicit"],
                "remove": ["裸聊"],
                "whitelist": ["BDSM科普", "自慰"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    scanner = SensitivityScanner(wordlist_path=custom_path)

    # Added terms work
    assert scanner.scan("这里出现自定义私密词") == ["自定义私密词"]
    assert scanner.scan("mentions CUSTOMEXPLICIT term") == ["customexplicit"]

    # Removed term no longer triggers
    assert scanner.scan("提到了裸聊") == []

    # Exact whitelisted term no longer triggers
    assert scanner.scan("健康课提到自慰") == []

    # Whitelisted phrase masks only the phrase, not unwhitelisted occurrence elsewhere
    assert scanner.scan("今天读了一篇BDSM科普文章") == []
    assert scanner.scan("先看BDSM科普，后面聊到真实BDSM体验") == ["bdsm"]


# ---------------------------------------------------------------------------
# 4. SQLite Schema, Pragmas, Boot Seeding & Transaction tests
# ---------------------------------------------------------------------------


def test_schema_pragmas_and_boot_idempotency(tmp_path: Path) -> None:
    db_file = tmp_path / "rosemary.db"
    db = Database(db_file)
    db.init_db()

    with db.read_conn() as conn:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        query_only = conn.execute("PRAGMA query_only").fetchone()[0]

        assert journal_mode.lower() == "wal"
        assert foreign_keys == 1
        assert busy_timeout == 5000
        assert query_only == 1

        # read_conn forbids writes
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM documents")

        # Verify all expected tables exist
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        expected_tables = {
            "documents",
            "entries",
            "entry_revisions",
            "parts",
            "parts_fts",
            "part_embeddings",
            "summaries",
            "bookmarks",
            "bookmark_logs",
            "reminders",
            "postcards",
            "conflicts",
            "sensitivity_links",
            "jobs",
        }
        assert expected_tables.issubset(tables)

        boot_rows = conn.execute(
            "SELECT slug, fixed_sensitivity, boot_profiles_json, created_at FROM documents WHERE doc_type='boot' ORDER BY slug"
        ).fetchall()

    assert len(boot_rows) == 4
    by_slug = {
        row["slug"]: (row["fixed_sensitivity"], json.loads(row["boot_profiles_json"]), row["created_at"])
        for row in boot_rows
    }
    assert by_slug["boot:profile"][:2] == ("light", ["day", "night", "code"])
    assert by_slug["boot:rules"][:2] == ("light", ["day", "night", "code"])
    assert by_slug["boot:code_rules"][:2] == ("light", ["code"])
    assert by_slug["boot:intimate"][:2] == ("dark", ["night"])

    # Calling init_db() again is completely idempotent
    db.init_db()
    with db.read_conn() as conn:
        boot_rows_after = conn.execute(
            "SELECT slug, created_at FROM documents WHERE doc_type='boot'"
        ).fetchall()
    assert len(boot_rows_after) == 4
    for row in boot_rows_after:
        assert row["created_at"] == by_slug[row["slug"]][2]


def test_foreign_keys_check_constraints_and_fts5(tmp_path: Path) -> None:
    db = Database(tmp_path / "constraints.db")
    db.init_db()
    ts = now_iso()

    # Invalid doc_type
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                "INSERT INTO documents (id, doc_type, slug, title, created_at, updated_at) VALUES ('d1', 'invalid', 'x', 't', ?, ?)",
                (ts, ts),
            )

    # Boot doc missing fixed_sensitivity
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                "INSERT INTO documents (id, doc_type, slug, title, fixed_sensitivity, created_at, updated_at) VALUES ('b1', 'boot', 'boot:extra', 'Extra', NULL, ?, ?)",
                (ts, ts),
            )

    # Foreign key violation on entries.doc_id
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO entries (
                    id, doc_id, seq, content_sha256, occurred_start, recorded_tz,
                    author, raw_segments_json, created_at, updated_at
                )
                VALUES ('e1', 'missing-doc', 1, 'sha', ?, 'Asia/Shanghai', 'mixed', '[]', ?, ?)
                """,
                (ts, ts, ts),
            )

    # Valid document + entry + UNIQUE(doc_id, seq) + UNIQUE(idempotency_key)
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO documents (id, doc_type, slug, title, diary_date, created_at, updated_at) VALUES ('doc-d', 'diary', 'diary:2026-12-09', '2026-12-09', '2026-12-09', ?, ?)",
            (ts, ts),
        )
        conn.execute(
            """
            INSERT INTO entries (
                id, doc_id, seq, idempotency_key, content_sha256, occurred_start, recorded_tz,
                author, raw_segments_json, created_at, updated_at
            )
            VALUES ('e1', 'doc-d', 1, 'idem-1', 'sha1', ?, 'Asia/Shanghai', 'assistant', '[]', ?, ?)
            """,
            (ts, ts, ts),
        )

    # Duplicate (doc_id, seq) fails
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO entries (
                    id, doc_id, seq, idempotency_key, content_sha256, occurred_start, recorded_tz,
                    author, raw_segments_json, created_at, updated_at
                )
                VALUES ('e2', 'doc-d', 1, 'idem-2', 'sha2', ?, 'Asia/Shanghai', 'assistant', '[]', ?, ?)
                """,
                (ts, ts, ts),
            )

    # Duplicate idempotency_key fails
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO entries (
                    id, doc_id, seq, idempotency_key, content_sha256, occurred_start, recorded_tz,
                    author, raw_segments_json, created_at, updated_at
                )
                VALUES ('e3', 'doc-d', 2, 'idem-1', 'sha3', ?, 'Asia/Shanghai', 'assistant', '[]', ?, ?)
                """,
                (ts, ts, ts),
            )

    # Invalid author CHECK fails
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO entries (
                    id, doc_id, seq, content_sha256, occurred_start, recorded_tz,
                    author, raw_segments_json, created_at, updated_at
                )
                VALUES ('e4', 'doc-d', 2, 'sha4', ?, 'Asia/Shanghai', 'unknown_author', '[]', ?, ?)
                """,
                (ts, ts, ts),
            )

    # summaries UNIQUE(granularity, period_key, track) and CHECK constraints
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO summaries (granularity, period_key, track, status, updated_at)
            VALUES ('day', '2026-12-09', 'light', 'draft', ?)
            """,
            (ts,),
        )
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO summaries (granularity, period_key, track, status, updated_at)
                VALUES ('day', '2026-12-09', 'light', 'sealed', ?)
                """,
                (ts,),
            )

    # FTS5 insert + match works cleanly
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO parts (id, entry_id, doc_id, seg_id, part_index, source, content, sensitivity, created_at)
            VALUES ('p1', 'e1', 'doc-d', 's1', 0, 'raw_fallback', '迷迭香 记忆库 测试', 'light', ?)
            """,
            (ts,),
        )
        conn.execute(
            "INSERT INTO parts_fts (part_id, tokens) VALUES ('p1', '迷迭香 记忆库 测试')"
        )
    with db.read_conn() as conn:
        fts_hits = conn.execute(
            "SELECT part_id FROM parts_fts WHERE parts_fts MATCH '迷迭香'"
        ).fetchall()
    assert [row["part_id"] for row in fts_hits] == ["p1"]


def test_write_tx_uses_begin_immediate_and_rolls_back_on_error(tmp_path: Path) -> None:
    db_file = tmp_path / "tx_test.db"
    db = Database(db_file)
    db.init_db()
    ts = now_iso()

    # 1. Prove write_tx acquires RESERVED write lock immediately via BEGIN IMMEDIATE
    #    before any DML statement is executed.
    with db.write_tx() as conn:
        assert conn.in_transaction is True
        other = sqlite3.connect(str(db_file), isolation_level=None)
        try:
            other.execute("PRAGMA busy_timeout = 0")
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        finally:
            other.close()

    # 2. Prove rollback on exception leaves database clean
    with pytest.raises(RuntimeError, match="boom"):
        with db.write_tx() as conn:
            conn.execute(
                "INSERT INTO documents (id, doc_type, slug, title, created_at, updated_at) VALUES ('topic-fail', 'topic', 'topic:fail', 'Fail', ?, ?)",
                (ts, ts),
            )
            raise RuntimeError("boom")

    with db.read_conn() as conn:
        row = conn.execute("SELECT id FROM documents WHERE id = 'topic-fail'").fetchone()
    assert row is None
