"""Stage 1 v1.1 Foundation Tests:
- Schema v2 -> v3 zero-loss smooth migration & lazy boot:preferences defaults
- Dual-slot LLM config fallback (gate / summary -> default llm_*) & slot builders
- Embedding model floor calibration table, explicit overrides, and uncalibrated detection
- OpenAI-compatible provider extensions (cues split, gate filter, short query rewrite)
- Cues derivation -> parts_fts + part_cue_embeddings + reindex / soft_delete / restore / purge / edit cleanup
- allow_resurface persistence & mend(action="set_resurface") across Service / MCP / REST
- Zero-vector deterministic preference/taboo notes matching, caching, and dark isolation
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from rosemary.config import (
    EMBEDDING_FLOOR_CALIBRATION,
    RosemaryConfig,
    lookup_calibrated_vector_floor,
)
from rosemary.db import CURRENT_SCHEMA_VERSION, DEFAULT_BOOT_DOCS, Database
from rosemary.errors import NotFoundError, PermissionDeniedError, ValidationError
from rosemary.http_app import create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.preferences import clear_preference_notes_cache, parse_preference_lines
from rosemary.providers import (
    OpenAICompatibleLLMProvider,
    RuleBasedLLMProvider,
    build_gate_llm_provider,
    build_llm_provider,
    build_summary_llm_provider,
    clear_thinking_param_cache,
    normalize_cues,
    pack_vector,
)
from rosemary.reindex import reindex_embeddings
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "v11.db",
    llm_provider: Any = None,
    embed_provider: Any = None,
    gate_llm_provider: Any = None,
    summary_llm_provider: Any = None,
    **cfg_overrides: Any,
) -> RosemaryService:
    defaults: dict[str, Any] = {
        "db_path": tmp_path / db_name,
        "user_tz": "Asia/Shanghai",
        "day_cutoff": "00:00",
        "backup_monitor_enabled": False,
    }
    defaults.update(cfg_overrides)
    cfg = RosemaryConfig(**defaults)
    return RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm_provider,
        embed_provider=embed_provider,
        gate_llm_provider=gate_llm_provider,
        summary_llm_provider=summary_llm_provider,
    )


class _CueLLMProvider(RuleBasedLLMProvider):
    """Test LLM provider returning deterministic cues alongside split parts."""

    def __init__(self, cues_map: dict[str, list[str]] | None = None) -> None:
        super().__init__()
        self.cues_map = cues_map or {}
        self.calls: list[str] = []

    def split_segment_with_cues(self, content: str, *, context_hint: str = "") -> list[dict[str, Any]]:
        self.calls.append(content)
        for needle, cues in self.cues_map.items():
            if needle in content:
                return [{"content": content.strip(), "cues": list(cues)}]
        return [{"content": content.strip(), "cues": []}]


class _DeterministicEmbedder:
    """Deterministic lightweight embedding provider tracking every embedded text."""

    def __init__(self, model_name: str = "bge-m3", *, dim: int = 4) -> None:
        self.model_name = model_name
        self.dim = dim
        self.seen_texts: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.seen_texts.extend(texts)
        vecs: list[list[float]] = []
        for idx, text in enumerate(texts):
            seed = sum(ord(ch) for ch in text) % 97 + 1
            vecs.append([float((seed + j + idx) % 13 + 1) / 13.0 for j in range(self.dim)])
        return vecs


# ---------------------------------------------------------------------------
# 1. Schema v2 -> v3 Smooth Zero-Loss Migration & Lazy boot:preferences
# ---------------------------------------------------------------------------


def test_schema_v2_to_v3_zero_loss_migration_and_constraints(tmp_path: Path) -> None:
    assert CURRENT_SCHEMA_VERSION == 5
    assert len(DEFAULT_BOOT_DOCS) == 4

    v2_path = tmp_path / "legacy_v2.db"
    raw = sqlite3.connect(str(v2_path))
    raw.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE documents (
            id                 TEXT PRIMARY KEY,
            doc_type           TEXT NOT NULL CHECK (doc_type IN ('diary', 'topic', 'boot')),
            slug               TEXT UNIQUE,
            title              TEXT NOT NULL,
            summary_hint       TEXT,
            category           TEXT DEFAULT 'code',
            boot_profiles_json TEXT,
            fixed_sensitivity  TEXT CHECK (fixed_sensitivity IN ('light', 'dark')),
            diary_date         TEXT,
            status             TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
            deleted_at         TEXT,
            purge_after        TEXT,
            created_at         TEXT NOT NULL,
            updated_at         TEXT NOT NULL
        );
        CREATE TABLE entries (
            id                  TEXT PRIMARY KEY,
            doc_id              TEXT NOT NULL REFERENCES documents(id),
            seq                 INTEGER NOT NULL,
            idempotency_key     TEXT UNIQUE,
            content_sha256      TEXT NOT NULL,
            window_id           TEXT,
            occurred_start      TEXT NOT NULL,
            occurred_end        TEXT,
            recorded_tz         TEXT NOT NULL,
            author              TEXT NOT NULL,
            raw_segments_json   TEXT NOT NULL,
            has_dark            INTEGER NOT NULL DEFAULT 0,
            version             INTEGER NOT NULL DEFAULT 1,
            derivation_status   TEXT NOT NULL DEFAULT 'ready',
            derivation_attempts INTEGER NOT NULL DEFAULT 0,
            derivation_error    TEXT,
            meta_json           TEXT,
            deleted_at          TEXT,
            purge_after         TEXT,
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL
        );
        CREATE TABLE parts (
            id                    TEXT PRIMARY KEY,
            entry_id              TEXT NOT NULL REFERENCES entries(id),
            doc_id                TEXT NOT NULL REFERENCES documents(id),
            seg_id                TEXT NOT NULL,
            part_index            INTEGER NOT NULL,
            source                TEXT NOT NULL,
            content               TEXT NOT NULL,
            sensitivity           TEXT NOT NULL,
            is_verbatim           INTEGER NOT NULL DEFAULT 0,
            is_playful            INTEGER NOT NULL DEFAULT 0,
            keep_longer           INTEGER NOT NULL DEFAULT 0,
            superseded_at         TEXT,
            superseded_by_part_id TEXT,
            supersede_reason      TEXT,
            deleted_at            TEXT,
            created_at            TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE parts_fts USING fts5(part_id UNINDEXED, tokens, tokenize='unicode61');
        CREATE TABLE part_embeddings (
            part_id    TEXT NOT NULL REFERENCES parts(id),
            model_name TEXT NOT NULL,
            dim        INTEGER NOT NULL,
            vector     BLOB NOT NULL,
            PRIMARY KEY (part_id, model_name)
        );
        CREATE TABLE entry_revisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id TEXT NOT NULL REFERENCES entries(id),
            version INTEGER NOT NULL,
            raw_segments_json TEXT NOT NULL,
            reason TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            granularity TEXT NOT NULL,
            period_key TEXT NOT NULL,
            track TEXT NOT NULL,
            fine_text TEXT,
            coarse_text TEXT,
            key_points_json TEXT,
            status TEXT NOT NULL,
            source_hash TEXT,
            entry_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            UNIQUE (granularity, period_key, track)
        );
        CREATE TABLE bookmarks (
            id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, title TEXT NOT NULL,
            kind TEXT NOT NULL, scope TEXT NOT NULL DEFAULT 'global',
            anchor_date TEXT, expires_at TEXT, sensitivity TEXT NOT NULL DEFAULT 'light',
            source_entry_id TEXT REFERENCES entries(id), closed_at TEXT, updated_at TEXT NOT NULL
        );
        CREATE TABLE bookmark_logs (
            id TEXT PRIMARY KEY, bookmark_id TEXT NOT NULL REFERENCES bookmarks(id),
            idempotency_key TEXT UNIQUE, content TEXT NOT NULL,
            sensitivity TEXT NOT NULL DEFAULT 'light', source_entry_id TEXT REFERENCES entries(id),
            window_id TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE reminders (
            id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, title TEXT NOT NULL,
            notes TEXT, due_at TEXT, recurrence TEXT, recurrence_interval INTEGER,
            sensitivity TEXT NOT NULL DEFAULT 'light', source_entry_id TEXT REFERENCES entries(id),
            completed_at TEXT, snoozed_until TEXT, deleted_at TEXT, updated_at TEXT NOT NULL
        );
        CREATE TABLE postcards (
            id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, channel TEXT NOT NULL,
            content TEXT NOT NULL, sensitivity TEXT NOT NULL DEFAULT 'light',
            source_entry_id TEXT REFERENCES entries(id), archived_at TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE conflicts (
            id TEXT PRIMARY KEY, new_part_id TEXT NOT NULL REFERENCES parts(id),
            existing_part_id TEXT NOT NULL REFERENCES parts(id), evidence TEXT,
            sensitivity TEXT NOT NULL DEFAULT 'light', status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL
        );
        CREATE TABLE sensitivity_links (
            source_type TEXT NOT NULL, source_id TEXT NOT NULL,
            target_type TEXT NOT NULL, target_id TEXT NOT NULL,
            PRIMARY KEY (source_type, source_id, target_type, target_id)
        );
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY, job_type TEXT NOT NULL, dedup_key TEXT UNIQUE,
            payload_json TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3, next_run_at TEXT NOT NULL,
            last_error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE system_meta (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        PRAGMA user_version = 2;
        """
    )
    raw.execute(
        """
        INSERT INTO documents (id, doc_type, slug, title, diary_date, status, created_at, updated_at)
        VALUES ('diary:2026-12-01', 'diary', 'diary:2026-12-01', '2026-12-01', '2026-12-01', 'active',
                '2026-12-01T10:00:00+08:00', '2026-12-01T10:00:00+08:00')
        """
    )
    raw.execute(
        """
        INSERT INTO entries (
            id, doc_id, seq, content_sha256, occurred_start, recorded_tz, author,
            raw_segments_json, has_dark, version, derivation_status, created_at, updated_at
        )
        VALUES (
            'ent_v2_keep', 'diary:2026-12-01', 1, 'sha_v2', '2026-12-01T10:00:00+08:00', 'Asia/Shanghai', 'mixed',
            '[{"seg_id":"seg_1","content":"旧库v2重要回忆不能丢","sensitivity":"light","verbatim":false,"playful":false,"keep_longer":false}]',
            0, 1, 'ready', '2026-12-01T10:00:00+08:00', '2026-12-01T10:00:00+08:00'
        )
        """
    )
    raw.execute(
        """
        INSERT INTO parts (
            id, entry_id, doc_id, seg_id, part_index, source, content, sensitivity, created_at
        )
        VALUES (
            'prt_v2_keep', 'ent_v2_keep', 'diary:2026-12-01', 'seg_1', 0, 'llm_split',
            '旧库v2重要回忆不能丢', 'light', '2026-12-01T10:00:00+08:00'
        )
        """
    )
    raw.execute(
        "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES ('prt_v2_keep', 'bge-m3', 2, ?)",
        (pack_vector([0.5, 0.5]),),
    )
    raw.commit()
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 2
    raw.close()

    # Smooth migration v2 -> v3
    db = Database(v2_path)
    db.init_db()
    # Re-running init_db() must be completely idempotent
    db.init_db()

    with db.read_conn() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 5

        # Existing rows preserved with default allow_resurface=1 and cues_json=NULL
        e_row = conn.execute("SELECT id, allow_resurface FROM entries WHERE id = 'ent_v2_keep'").fetchone()
        assert e_row is not None and int(e_row["allow_resurface"]) == 1

        p_row = conn.execute("SELECT id, content, allow_resurface, cues_json FROM parts WHERE id = 'prt_v2_keep'").fetchone()
        assert p_row is not None
        assert p_row["content"] == "旧库v2重要回忆不能丢"
        assert int(p_row["allow_resurface"]) == 1
        assert p_row["cues_json"] is None

        # part_embeddings PK untouched and old row intact
        pe_pk = [
            r["name"]
            for r in sorted(
                conn.execute("PRAGMA table_info(part_embeddings)").fetchall(),
                key=lambda x: x["pk"],
            )
            if r["pk"] > 0
        ]
        assert pe_pk == ["part_id", "model_name"]
        assert conn.execute("SELECT COUNT(*) FROM part_embeddings WHERE part_id = 'prt_v2_keep'").fetchone()[0] == 1

        # New side tables and indexes exist
        tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "part_cue_embeddings" in tables
        assert "recall_logs" in tables

        indexes = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_recall_logs_created" in indexes
        assert "idx_recall_logs_mode_created" in indexes

        # Default boot count remains strictly 4 (Resolution 2A)
        boot_cnt = conn.execute("SELECT COUNT(*) FROM documents WHERE doc_type = 'boot'").fetchone()[0]
        assert boot_cnt == 4

    # CHECK constraints enforced on migrated DB
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO recall_logs (mode, query_preview, gate_status, created_at)
                VALUES ('invalid_mode', 'hi', 'skipped', '2026-12-25T10:00:00+08:00')
                """
            )


def test_boot_preferences_lazy_creation_defaults_and_wake_exclusion(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Reject dark boot:preferences
    with pytest.raises(ValidationError) as exc_info:
        svc.ink(
            "boot",
            [{"content": "- [雷区] 暗区雷区 | 触发词: 秘密", "sensitivity": "dark"}],
            target_id="boot:preferences",
            fixed_sensitivity="dark",
        )
    assert exc_info.value.code == "boot_sensitivity_mismatch"

    # Lazy light creation gets canonical title, fixed_sensitivity='light', and boot_profiles=[]
    res = svc.ink(
        "boot",
        [{"content": "- [忌口] 不吃香菜 | 触发词: 香菜", "sensitivity": "light"}],
        target_id="boot:preferences",
    )
    assert res["doc_slug"] == "boot:preferences"

    doc_view = svc.leaf("get_doc", doc_id="boot:preferences")["document"]
    assert doc_view["title"] == "喜好与雷区便签"
    assert doc_view["fixed_sensitivity"] == "light"
    assert doc_view["boot_profiles"] == []

    # Never injected into wake static prefix for day, night, or code
    for mode in ("day", "night", "code"):
        w = svc.wake(mode=mode, now="2026-12-25T10:00:00+08:00")
        assert all(b["slug"] != "boot:preferences" for b in w["boot_docs"])
        assert "不吃香菜" not in w["static_text"]


# ---------------------------------------------------------------------------
# 2. Dual-Slot LLM Configuration & Fallback
# ---------------------------------------------------------------------------


def test_dual_slot_llm_config_fallback_and_provider_builders() -> None:
    # A. Legacy single-slot env smoothly populates both gate & summary slots
    cfg_legacy = RosemaryConfig.from_env(
        {
            "ROSEMARY_LLM_BASE_URL": "https://api.example.com/v1",
            "ROSEMARY_LLM_API_KEY": "legacy-key",
            "ROSEMARY_LLM_MODEL": "deepseek-chat",
        }
    )
    gate_slot = cfg_legacy.resolve_gate_llm_config()
    summary_slot = cfg_legacy.resolve_summary_llm_config()
    assert gate_slot.base_url == "https://api.example.com/v1"
    assert gate_slot.api_key == "legacy-key"
    assert gate_slot.model == "deepseek-chat"
    assert summary_slot == gate_slot

    # B. Partial gate override (only GATE_LLM_MODEL) inherits base_url & api_key from default slot
    cfg_partial = RosemaryConfig.from_env(
        {
            "LLM_BASE_URL": "https://api.siliconflow.cn/v1",
            "LLM_API_KEY": "shared-sf-key",
            "LLM_MODEL": "deepseek-ai/DeepSeek-V3",
            "GATE_LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        }
    )
    assert cfg_partial.resolve_gate_llm_config().base_url == "https://api.siliconflow.cn/v1"
    assert cfg_partial.resolve_gate_llm_config().api_key == "shared-sf-key"
    assert cfg_partial.resolve_gate_llm_config().model == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg_partial.resolve_summary_llm_config().model == "deepseek-ai/DeepSeek-V3"

    # C. Separate full gate & summary slots + slot-aware builders
    cfg_dual = RosemaryConfig.from_env(
        {
            "ROSEMARY_GATE_LLM_BASE_URL": "https://gate.example.com/v1",
            "ROSEMARY_GATE_LLM_API_KEY": "gate-secret",
            "ROSEMARY_GATE_LLM_MODEL": "gemini-2.5-flash-lite",
            "ROSEMARY_SUMMARY_LLM_BASE_URL": "https://summary.example.com/v1",
            "ROSEMARY_SUMMARY_LLM_API_KEY": "summary-secret",
            "ROSEMARY_SUMMARY_LLM_MODEL": "deepseek-chat",
            "ROSEMARY_RECALL_HOOK_GATE_TIMEOUT_SECONDS": "4.5",
        }
    )
    assert build_llm_provider(cfg_dual) is None  # default slot unset
    gate_p = build_gate_llm_provider(cfg_dual)
    summary_p = build_summary_llm_provider(cfg_dual)
    assert isinstance(gate_p, OpenAICompatibleLLMProvider)
    assert isinstance(summary_p, OpenAICompatibleLLMProvider)
    assert gate_p.model_name == "gemini-2.5-flash-lite"
    assert gate_p.temperature == 0.0
    assert gate_p.timeout == 4.5
    assert summary_p.model_name == "deepseek-chat"
    assert build_llm_provider(cfg_dual, slot="gate") is not None
    assert build_llm_provider(cfg_dual, slot="summary") is not None


# ---------------------------------------------------------------------------
# 3. Embedding Floor Calibration Table & Uncalibrated Detection
# ---------------------------------------------------------------------------


def test_embedding_floor_calibration_explicit_table_and_uncalibrated() -> None:
    assert EMBEDDING_FLOOR_CALIBRATION["gemini-embedding-2"] == pytest.approx(0.61)
    assert EMBEDDING_FLOOR_CALIBRATION["bge-m3"] == pytest.approx(0.45)
    assert EMBEDDING_FLOOR_CALIBRATION["bge-small-zh-v1.5"] == pytest.approx(0.50)
    assert EMBEDDING_FLOOR_CALIBRATION["text-embedding-3-small"] == pytest.approx(0.30)
    assert EMBEDDING_FLOOR_CALIBRATION["text-embedding-3-large"] == pytest.approx(0.35)

    # Substring & vendor-prefix normalization matching
    assert lookup_calibrated_vector_floor("BAAI/bge-m3") == ("bge-m3", 0.45)
    assert lookup_calibrated_vector_floor("models/gemini-embedding-2-001") == ("gemini-embedding-2", 0.61)
    assert lookup_calibrated_vector_floor("OpenAI/text-embedding-3-small") == ("text-embedding-3-small", 0.30)
    assert lookup_calibrated_vector_floor("my-unknown-custom-embed-v9") is None

    # 1. Calibrated table hit when user did not explicitly set min_vector_similarity
    cfg_cal = RosemaryConfig.from_env({"ROSEMARY_EMBED_MODEL": "models/gemini-embedding-2-001"})
    assert cfg_cal.min_vector_similarity_is_explicit is False
    res_cal = cfg_cal.resolve_vector_similarity_floor()
    assert res_cal.calibrated is True
    assert res_cal.source == "calibrated_table"
    assert res_cal.threshold == pytest.approx(0.61)
    assert res_cal.matched_calibration_key == "gemini-embedding-2"

    # 2. Explicit env or kwarg overrides table AND marks unknown models calibrated
    cfg_exp = RosemaryConfig.from_env(
        {
            "ROSEMARY_EMBED_MODEL": "my-unknown-embed",
            "ROSEMARY_MIN_VECTOR_SIMILARITY": "0.53",
        }
    )
    assert cfg_exp.min_vector_similarity_is_explicit is True
    res_exp = cfg_exp.resolve_vector_similarity_floor()
    assert res_exp.calibrated is True
    assert res_exp.source == "explicit"
    assert res_exp.threshold == pytest.approx(0.53)

    # 3. Neither explicit nor in calibration table -> calibrated=False (degrade guard)
    cfg_uncal = RosemaryConfig.from_env({"ROSEMARY_EMBED_MODEL": "my-unknown-embed"})
    res_uncal = cfg_uncal.resolve_vector_similarity_floor()
    assert res_uncal.calibrated is False
    assert res_uncal.source == "uncalibrated"
    assert res_uncal.threshold is None

    # 4. Per-call explicit_override takes highest precedence
    res_override = cfg_uncal.resolve_vector_similarity_floor(explicit_override=0.42)
    assert res_override.calibrated is True
    assert res_override.source == "explicit"
    assert res_override.threshold == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# 4. Providers Extensions: Cues Split, Gate Filter, Short Query Rewrite
# ---------------------------------------------------------------------------


def test_openai_provider_cues_gate_and_rewrite_with_think_stripping() -> None:
    seen_bodies: list[dict[str, Any]] = []
    reject_enable_thinking_once = {"triggered": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        sys_msg = body["messages"][0]["content"]

        if "跨话题联想线索" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<think>先分析场景与线索</think>"
                                    '{"parts":[{"content":"下午在京都喝了抹茶拿铁","cues":["日本旅行","去京都玩","日本旅行","第四条会被截断"]}]}'
                                )
                            }
                        }
                    ]
                },
            )
        if "伴侣相关性小闸" in sys_msg:
            # Simulate a strict endpoint rejecting enable_thinking on first attempt -> graceful retry
            if body.get("enable_thinking") is False and not reject_enable_thinking_once["triggered"]:
                reject_enable_thinking_once["triggered"] = True
                return httpx.Response(400, json={"error": "unknown parameter enable_thinking"})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<think>只选真正相关的</think>"
                                    '{"selected_part_ids":["prt_2","prt_hallucinated","prt_1","prt_2"]}'
                                )
                            }
                        }
                    ]
                },
            )
        if "检索查询补全器" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '<think>补全指代</think>{"rewritten_query":"上次去京都喝的那家抹茶拿铁"}'
                            }
                        }
                    ]
                },
            )
        return httpx.Response(404)

    clear_thinking_param_cache()
    transport = httpx.MockTransport(handler)
    try:
        with httpx.Client(transport=transport) as client:
            llm = OpenAICompatibleLLMProvider(
                base_url="https://api.example.com/v1",
                api_key="test-key",
                model_name="qwen-test",
                client=client,
            )

            # A. split_segment_with_cues strips <think>, deduplicates, and caps at 3 cues
            structured = llm.split_segment_with_cues("下午在京都喝了抹茶拿铁")
            assert len(structured) == 1
            assert structured[0]["content"] == "下午在京都喝了抹茶拿铁"
            assert structured[0]["cues"] == ["日本旅行", "去京都玩", "第四条会被截断"]

            # Legacy split_segment still returns list[str]
            assert llm.split_segment("下午在京都喝了抹茶拿铁") == ["下午在京都喝了抹茶拿铁"]

            # B. gate_recall_candidates uses temperature=0, enable_thinking=False, retries 400, validates IDs
            selected = llm.gate_recall_candidates(
                query="好想去关西旅游",
                candidates=[
                    {"part_id": "prt_1", "content": "候选1"},
                    {"part_id": "prt_2", "content": "候选2"},
                ],
                limit=2,
                recent_turns=["最近想请年假"],
            )
            assert selected == ["prt_2", "prt_1"]  # hallucinated ID stripped, deduped, order preserved
            gate_first_req = seen_bodies[2]
            assert gate_first_req["temperature"] == 0.0
            assert gate_first_req["enable_thinking"] is False
            assert "enable_thinking" not in seen_bodies[3]  # fallback retry succeeded

            # C. rewrite_short_query skips enable_thinking via cached (base_url, model) endpoint
            rewritten = llm.rewrite_short_query("那家店叫啥来着？", ["刚才提到京都抹茶"])
            assert rewritten == "上次去京都喝的那家抹茶拿铁"
            assert seen_bodies[-1]["temperature"] == 0.0
            assert "enable_thinking" not in seen_bodies[-1]
    finally:
        clear_thinking_param_cache()

    # Direct normalize_cues edge cases
    assert normalize_cues(["  foo  ", "FOO", "", "bar\nbaz", "c3", "c4"]) == ["foo", "bar baz", "c3"]


# ---------------------------------------------------------------------------
# 5. Cues Derivation, FTS, part_cue_embeddings, Reindex & Lifecycle Cleanup
# ---------------------------------------------------------------------------


def test_cues_derivation_dark_boundary_reindex_restore_edit_and_purge(tmp_path: Path) -> None:
    cue_llm = _CueLLMProvider(
        cues_map={
            "京都抹茶": ["关西旅游攻略", "日本行程规划", "关西旅游攻略", "第四条线索截断"],
            "暗区私密": ["暗区绝密线索不可外发"],
        }
    )
    embed_a = _DeterministicEmbedder("bge-m3")
    svc = _make_service(
        tmp_path,
        allow_external_dark_derivation=False,
        llm_provider=cue_llm,
        embed_provider=embed_a,
    )

    ink_res = svc.ink(
        "diary",
        [
            {"content": "下午和朋友聊了京都抹茶甜品", "sensitivity": "light"},
            {"content": "暗区私密回忆不许外发任何线索", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-10T15:00:00+08:00",
        server_received_at="2026-12-10T15:05:00+08:00",
        enqueue_summary=False,
    )
    eid = ink_res["entry_id"]

    worker = DerivationWorker(svc)
    worker.drain(now="2026-12-10T15:10:00+08:00")

    # Verify DB: light part has cleaned cues_json (capped at 3, deduped), FTS matches cue-only word, cue embeddings stored
    with svc.db.read_conn() as conn:
        parts = conn.execute(
            "SELECT id, sensitivity, cues_json FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (eid,),
        ).fetchall()
        assert len(parts) == 2
        light_p = next(p for p in parts if p["sensitivity"] == "light")
        dark_p = next(p for p in parts if p["sensitivity"] == "dark")

        light_cues = json.loads(light_p["cues_json"])
        assert light_cues == ["关西旅游攻略", "日本行程规划", "第四条线索截断"]
        assert dark_p["cues_json"] is None

        cue_embs_light = conn.execute(
            "SELECT cue_index, model_name, dim FROM part_cue_embeddings WHERE part_id = ? ORDER BY cue_index ASC",
            (light_p["id"],),
        ).fetchall()
        assert len(cue_embs_light) == 3
        assert [r["cue_index"] for r in cue_embs_light] == [0, 1, 2]
        assert all(r["model_name"] == "bge-m3" and r["dim"] == 4 for r in cue_embs_light)

        # Dark boundary strictly enforced: 0 cue/part embeddings for dark part & embedder never saw dark text
        assert conn.execute("SELECT COUNT(*) FROM part_cue_embeddings WHERE part_id = ?", (dark_p["id"],)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM part_embeddings WHERE part_id = ?", (dark_p["id"],)).fetchone()[0] == 0
        assert all("暗区私密" not in t and "暗区绝密线索" not in t for t in embed_a.seen_texts)

    # Cue term not present in part.content is immediately searchable via parts_fts!
    cue_hit = svc.recall("关西旅游攻略", mode="hybrid", limit=5)
    assert any(h["entry_id"] == eid for h in cue_hit["results"])

    # Reindex to a new model rebuilds BOTH part_embeddings and part_cue_embeddings, and clears old model when asked
    embed_b = _DeterministicEmbedder("text-embedding-3-small", dim=6)
    re_res = reindex_embeddings(svc, embed_b, batch_size=2, clear_old_models=True)
    assert re_res["indexed_parts"] == 1
    assert re_res["indexed_cues"] == 3
    assert re_res["cleared_old_models"] == 1
    assert re_res["cleared_old_cue_models"] == 3
    with svc.db.read_conn() as conn:
        models_cue = {
            r["model_name"]
            for r in conn.execute("SELECT DISTINCT model_name FROM part_cue_embeddings").fetchall()
        }
        assert models_cue == {"text-embedding-3-small"}

    # Soft delete -> parts_fts cleared, part_cue_embeddings preserved; Restore -> FTS with cues restored!
    svc.mend("soft_delete", entry_id=eid, reason="temp hide", include_dark=True, now="2026-12-10T16:00:00+08:00")
    assert svc.recall("关西旅游攻略", mode="exact")["total"] == 0
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM part_cue_embeddings WHERE part_id = ?", (light_p["id"],)).fetchone()[0] == 3

    svc.mend("restore", entry_id=eid, include_dark=True, now="2026-12-10T16:05:00+08:00")
    assert svc.recall("关西旅游攻略", mode="exact")["total"] == 1
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM part_cue_embeddings WHERE part_id = ?", (light_p["id"],)).fetchone()[0] == 3

    # Edit entry cleans old part_cue_embeddings without FK error & re-derives cleanly
    svc.mend(
        "patch_entry",
        entry_id=eid,
        expected_version=1,
        patches=[{"old_text": "京都抹茶甜品", "new_text": "京都抹茶冰淇淋"}],
        now="2026-12-10T16:10:00+08:00",
    )
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM part_cue_embeddings WHERE part_id = ?", (light_p["id"],)).fetchone()[0] == 0

    worker.drain(now="2026-12-10T16:15:00+08:00")
    with svc.db.read_conn() as conn:
        new_cue_cnt = conn.execute("SELECT COUNT(*) FROM part_cue_embeddings").fetchone()[0]
        assert new_cue_cnt == 3

    # Purge physically removes part_cue_embeddings, part_embeddings, and parts
    svc.purge_entry(eid, now="2026-12-10T16:20:00+08:00")
    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM part_cue_embeddings").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM part_embeddings").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM parts WHERE entry_id = ?", (eid,)).fetchone()[0] == 0


# ---------------------------------------------------------------------------
# 6. allow_resurface & mend(action="set_resurface") Across Service / MCP / REST
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_allow_resurface_ink_derivation_and_mend_across_service_mcp_http(tmp_path: Path) -> None:
    auth_token = "v11-test-token-123456"
    svc = _make_service(tmp_path, auth_tokens=[auth_token], llm_provider=_CueLLMProvider())

    # 1. ink with allow_resurface=False persists to entries & parts and survives derivation
    muted = svc.ink(
        "diary",
        [{"content": "一件沉重旧事，平时不要主动弹窗但允许主动查证", "sensitivity": "light", "allow_resurface": False}],
        occurred_start="2026-12-05T20:00:00+08:00",
        server_received_at="2026-12-05T20:05:00+08:00",
        enqueue_summary=False,
    )
    assert muted["allow_resurface"] is False

    normal = svc.ink(
        "diary",
        [
            {"content": "普通开心记忆A", "sensitivity": "light"},
            {"content": "普通开心记忆B", "sensitivity": "light"},
        ],
        occurred_start="2026-12-06T12:00:00+08:00",
        server_received_at="2026-12-06T12:05:00+08:00",
        enqueue_summary=False,
    )
    assert normal["allow_resurface"] is True

    worker = DerivationWorker(svc)
    worker.drain(now="2026-12-06T12:10:00+08:00")

    with svc.db.read_conn() as conn:
        assert conn.execute("SELECT allow_resurface FROM entries WHERE id = ?", (muted["entry_id"],)).fetchone()[0] == 0
        muted_parts = conn.execute("SELECT id, allow_resurface FROM parts WHERE entry_id = ?", (muted["entry_id"],)).fetchall()
        assert len(muted_parts) == 1 and int(muted_parts[0]["allow_resurface"]) == 0

        normal_parts = conn.execute(
            "SELECT id, allow_resurface FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (normal["entry_id"],),
        ).fetchall()
        assert len(normal_parts) == 2 and all(int(p["allow_resurface"]) == 1 for p in normal_parts)

    # 2. mend(set_resurface) on single part_id -> updates only that part; parent entry stays 1 while sibling is 1
    p0_id, p1_id = normal_parts[0]["id"], normal_parts[1]["id"]
    res_part = svc.mend("set_resurface", part_id=p0_id, allow_resurface=False)
    assert res_part["allow_resurface"] is False
    assert res_part["entry_allow_resurface"] is True
    assert res_part["updated_part_ids"] == [p0_id]

    # Toggling the second part off too updates parent entry allow_resurface -> 0
    res_part2 = svc.mend("set_resurface", part_id=p1_id, allow_resurface=False)
    assert res_part2["entry_allow_resurface"] is False

    # 3. MCP tool count remains strictly 8 with original names; MCP mend(set_resurface) works
    mcp = create_mcp_server(svc)
    tools = await mcp.list_tools()
    assert len(tools) == 8
    assert {t.name for t in tools} == set(MCP_TOOL_NAMES)

    mcp_res = await mcp.call_tool(
        "mend",
        {"action": "set_resurface", "entry_id": muted["entry_id"], "allow_resurface": True},
    )
    payload_text = mcp_res[0].text if isinstance(mcp_res, list) else mcp_res.content[0].text
    mcp_data = json.loads(payload_text)
    assert mcp_data["action"] == "set_resurface"
    assert mcp_data["allow_resurface"] is True
    assert mcp_data["entry_allow_resurface"] is True

    # 4. REST /api/v1/mend(set_resurface) works
    app = create_app(svc)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mend",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"action": "set_resurface", "entry_id": muted["entry_id"], "allow_resurface": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["allow_resurface"] is False
        assert body["entry_allow_resurface"] is False

    # 5. Validation & permission boundaries
    with pytest.raises(ValidationError):
        svc.mend("set_resurface", entry_id=muted["entry_id"], allow_resurface="no")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        svc.mend("set_resurface", allow_resurface=False)
    with pytest.raises(ValidationError):
        svc.mend("set_resurface", entry_id=muted["entry_id"], part_id=p0_id, allow_resurface=False)
    with pytest.raises(NotFoundError):
        svc.mend("set_resurface", entry_id="ent_nonexistent", allow_resurface=False)
    with pytest.raises(NotFoundError):
        svc.mend("set_resurface", part_id="prt_nonexistent", allow_resurface=False)

    # Boot document forbidden
    boot_ink = svc.ink("boot", [{"content": "名字：婷", "sensitivity": "light"}], target_id="boot:profile")
    with pytest.raises(PermissionDeniedError) as boot_exc:
        svc.mend("set_resurface", entry_id=boot_ink["entry_id"], allow_resurface=False)
    assert boot_exc.value.code == "boot_resurface_not_allowed"

    # Soft-deleted entry returns NotFoundError
    svc.mend("soft_delete", entry_id=muted["entry_id"], reason="hide")
    with pytest.raises(NotFoundError):
        svc.mend("set_resurface", entry_id=muted["entry_id"], allow_resurface=True)


# ---------------------------------------------------------------------------
# 7. Zero-Vector Deterministic Preference / Taboo Notes & Dark Isolation
# ---------------------------------------------------------------------------


def test_preference_notes_parsing_matching_caching_and_dark_isolation(tmp_path: Path) -> None:
    clear_preference_notes_cache()
    svc = _make_service(tmp_path)

    # Parser unit checks: ignores plain prose without `触发词:`
    parsed = parse_preference_lines(
        "普通说明行不应该被匹配\n"
        "- [忌口] 不吃香菜和折耳根 | 触发词: 香菜, Coriander, 折耳根\n"
        "- [喜好] 爱喝乌龙拿铁 | 触发词：乌龙、Oolong\n",
        sensitivity="light",
        source_type="boot",
        source_id="boot:preferences",
    )
    assert len(parsed) == 2
    assert parsed[0].category == "忌口"
    assert parsed[0].triggers == ("香菜", "Coriander", "折耳根")
    assert parsed[1].category == "喜好"

    # Seed light boot:preferences
    pref_entry = svc.ink(
        "boot",
        [
            {
                "content": (
                    "- [忌口] 不吃香菜和折耳根 | 触发词: 香菜, Coriander\n"
                    "- [喜好] 喜欢喝桂花乌龙 | 触发词: 桂花乌龙, Osmanthus\n"
                ),
                "sensitivity": "light",
            }
        ],
        target_id="boot:preferences",
        server_received_at="2026-12-20T10:00:00+08:00",
    )

    # Seed dark boot:intimate (mix of plain prose + trigger-annotated taboo line)
    svc.ink(
        "boot",
        [
            {
                "content": (
                    "这是一句普通暗区偏好说明，没有触发词标记\n"
                    "- [雷区] 暗区私密忌讳提醒 | 触发词: 暗区暗号, SecretCue\n"
                ),
                "sensitivity": "dark",
            }
        ],
        target_id="boot:intimate",
        server_received_at="2026-12-20T10:01:00+08:00",
    )

    # Seed active light bookmark with trigger + active dark bookmark with trigger + normal bookmark without trigger
    bm_light = svc.bookmark(
        "upsert",
        title="[忌口] 海鲜过敏提醒 | 触发词: 螃蟹, 虾仁",
        kind="ongoing",
        scope="global",
        sensitivity="light",
        now="2026-12-20T10:02:00+08:00",
    )["bookmark"]["id"]
    svc.bookmark(
        "upsert",
        title="[暗区雷区] 暗区书签秘密 | 触发词: 暗区书签词",
        kind="ongoing",
        scope="talk",
        sensitivity="dark",
        now="2026-12-20T10:03:00+08:00",
    )
    svc.bookmark(
        "upsert",
        title="普通感冒记录第3天",
        kind="since",
        scope="talk",
        anchor_date="2026-12-18",
        sensitivity="light",
        now="2026-12-20T10:04:00+08:00",
    )

    # Case-insensitive literal match on light preference & light bookmark
    hits_light = svc.match_preference_notes("今晚点个 CORIANDER 拌螃蟹怎么样？", include_dark=False)
    assert len(hits_light) == 2
    assert {h["source_type"] for h in hits_light} == {"boot", "bookmark"}
    assert all(h["sensitivity"] == "light" for h in hits_light)
    coriander_hit = next(h for h in hits_light if h["source_id"] == "boot:preferences")
    assert coriander_hit["matched_triggers"] == ["Coriander"]

    # STRICT DARK ISOLATION: include_dark=False NEVER returns dark boot:intimate or dark bookmark notes!
    no_dark_leak = svc.match_preference_notes("提到 暗区暗号 secretcue 和 暗区书签词", include_dark=False)
    assert no_dark_leak == []

    # include_dark=True returns dark hits cleanly (case-insensitive)
    dark_hits = svc.match_preference_notes("提到 secretcue 和 暗区书签词", include_dark=True)
    assert len(dark_hits) == 2
    assert {h["source_id"] for h in dark_hits} == {"boot:intimate", dark_hits[1]["source_id"]}
    assert all(h["sensitivity"] == "dark" for h in dark_hits)

    # Cache invalidation on mend(patch_entry) & bookmark close
    svc.mend(
        "patch_entry",
        entry_id=pref_entry["entry_id"],
        expected_version=1,
        patches=[{"old_text": "香菜, Coriander", "new_text": "香菜, Coriander, 芹菜"}],
        now="2026-12-20T10:10:00+08:00",
    )
    after_patch = svc.match_preference_notes("来盘芹菜炒肉", include_dark=False)
    assert len(after_patch) == 1
    assert after_patch[0]["matched_triggers"] == ["芹菜"]

    svc.bookmark("close", bookmark_id=bm_light, now="2026-12-20T10:11:00+08:00")
    after_close = svc.match_preference_notes("今晚吃螃蟹", include_dark=False)
    assert after_close == []
