"""Comprehensive regression suite for the 2026-12-26 Rosemary polish round.

Covers:
1. P0-1 (`migrate_ob`): merging into populated `boot:intimate` (`include_dark=True`) and
   post-ink archiving of multi-bucket light & dark topics without reactivation leaks.
2. P0-4 (`migrate_ob` `.obplain.tar` & `suspected_sensitive_review`): unsealed ordinary -> light,
   `sealed: true` -> dark, privacy-keyword titles/tags stay light + surface in review reports.
3. P0-2 (No public `now` & real UTC confirm token clock): MCP 8-tool schema & OpenAPI schema
   audit + `_real_now_utc()` token TTL immune to spoofed caller `now`.
4. P0-3 (Dark external derivation boundary): `allow_external_dark_derivation=False` checks BOTH
   `part.sensitivity` and `doc.fixed_sensitivity` across Worker, `reindex_embeddings`, and `migrate_ob`.
5. P1-1 + P2-3 (`/recall-hook` client/server linkage & `_chat_json` thinking cache): CC/TG hook
   8.0s timeout, raw trimmed `query` + `recent_turns`, `exclude_recent_days` defaults, 40-char cap
   on `_needs_short_query_completion`, 400 retry + cache on `enable_thinking`, and no-gate limit cap
   with `date_supplement`.
6. P1-2 + `boot:people` & `PROMPT.md`: lazy `boot:people` creation, dark rejection, empty
   `boot_profiles`, zero-vector matching, ASCII word-boundary triggers, and `PROMPT.md` docs.
7. P1-3 / P1-4 / P2-2 / P2-3: LLM sub-slot `api_key` non-leakage on different `base_url`,
   `set_resurface` `content_sha256` sync + mute preservation across `_rebuild_entry_parts` and
   worker re-derivation, `generate_week_summary` `day_cutoff` respect, and `scripts/backup.sh` hygiene.
8. Lightweight companion enhancements: `remind` `lead_days` (Schema v4->v5, wake preview/due,
   MCP + REST), `providers.py` daily summary prompts, `wake_include_conflicts` default off,
   and narrowed `quote_reminder`.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.db import CURRENT_SCHEMA_VERSION, Database
from rosemary.errors import PermissionDeniedError, ValidationError
from rosemary.http_app import _needs_short_query_completion, create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.migrate_ob import (
    _batch_embed_parts,
    _fetch_missing_ob_migration_parts_for_embedding,
    dry_run_ob_migration,
    run_ob_migration,
)
from rosemary.preferences import clear_preference_notes_cache
from rosemary.providers import (
    OpenAICompatibleLLMProvider,
    RuleBasedLLMProvider,
    clear_thinking_param_cache,
)
from rosemary.reindex import reindex_embeddings
from rosemary.service import RosemaryService
from rosemary.summaries import generate_day_summary, generate_week_summary
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
CC_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "claude_code_recall_hook.py"
TG_HOOK_PATH = REPO_ROOT / "examples" / "hooks" / "telegram_bridge_recall_hook.py"
BACKUP_SH_PATH = REPO_ROOT / "scripts" / "backup.sh"
PROMPT_MD_PATH = REPO_ROOT / "PROMPT.md"


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "polish_20261226.db",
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
        "embedded_worker_enabled": False,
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


def _load_script_module(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _extract_mcp_json(mcp_result: Any) -> dict[str, Any]:
    if isinstance(mcp_result, list):
        raw_text = mcp_result[0].text
    else:
        assert not getattr(mcp_result, "is_error", False), f"Unexpected MCP ToolError: {mcp_result}"
        raw_text = mcp_result.content[0].text
    return json.loads(raw_text)


def _collect_schema_property_names(schema: Any, *, root_defs: dict[str, Any] | None = None) -> set[str]:
    names: set[str] = set()
    if not isinstance(schema, dict):
        return names
    defs = root_defs if root_defs is not None else schema.get("$defs", {})
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        target = defs.get(ref.removeprefix("#/$defs/"))
        names.update(_collect_schema_property_names(target, root_defs=defs))
    props = schema.get("properties")
    if isinstance(props, dict):
        for prop_name, prop_schema in props.items():
            names.add(prop_name)
            names.update(_collect_schema_property_names(prop_schema, root_defs=defs))
    for key in ("anyOf", "oneOf", "allOf"):
        variants = schema.get(key)
        if isinstance(variants, list):
            for variant in variants:
                names.update(_collect_schema_property_names(variant, root_defs=defs))
    if isinstance(schema.get("items"), dict):
        names.update(_collect_schema_property_names(schema["items"], root_defs=defs))
    return names


class _SpySplitLLM(RuleBasedLLMProvider):
    """Spy LLM recording every split call and optionally splitting on double newlines."""

    def __init__(self, *, split_paragraphs: bool = False) -> None:
        super().__init__()
        self.split_paragraphs = split_paragraphs
        self.seen_texts: list[str] = []

    def split_segment_with_cues(self, content: str, *, context_hint: str = "") -> list[dict[str, Any]]:
        self.seen_texts.append(content)
        if self.split_paragraphs:
            pieces = [p.strip() for p in content.split("\n\n") if p.strip()]
            return [{"content": p, "cues": []} for p in pieces]
        return [{"content": content.strip(), "cues": []}]


class _SpyEmbedder:
    """Deterministic spy embedding provider tracking every text submitted to `embed_texts`."""

    def __init__(self, model_name: str = "bge-m3", *, dim: int = 4) -> None:
        self.model_name = model_name
        self.dim = dim
        self.seen_texts: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.seen_texts.extend(texts)
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]


def _write_obplain_tar(tar_path: Path, files: dict[str, str]) -> Path:
    """Create a synthetic `.obplain.tar` archive containing markdown files under `data/`."""
    with tarfile.open(tar_path, "w") as tf:
        for rel_path, content in files.items():
            encoded = content.encode("utf-8")
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(encoded)
            tf.addfile(info, io.BytesIO(encoded))
    return tar_path


# ---------------------------------------------------------------------------
# 1. P0-1 (migrate_ob): populated boot:intimate merge & multi-bucket topic archive
# ---------------------------------------------------------------------------


def test_p0_1_migrate_ob_merges_into_populated_boot_intimate(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    t0 = "2026-12-20T10:00:00+08:00"
    svc.ink(
        "boot",
        target_id="boot:intimate",
        segments=[{"content": "已有私密底色：保留原有内容。", "sensitivity": "dark"}],
        occurred_start=t0,
        server_received_at=t0,
    )

    ob_src = tmp_path / "ob_boot_intimate.json"
    ob_src.write_text(
        json.dumps(
            [
                {
                    "id": "ob_int_1",
                    "kind": "pinned",
                    "pinned": True,
                    "sealed": True,
                    "title": "私密约定A",
                    "content": "暗区合并项一：轻声沟通。",
                    "occurred_start": "2026-12-21T22:00:00+08:00",
                },
                {
                    "id": "ob_int_2",
                    "kind": "pinned",
                    "pinned": True,
                    "sensitivity": "dark",
                    "title": "私密约定B",
                    "content": "暗区合并项二：安全词优先。",
                    "occurred_start": "2026-12-22T22:00:00+08:00",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = run_ob_migration(svc, ob_src, now="2026-12-26T10:00:00+08:00")
    assert res["imported"] == 2
    assert res["deduplicated"] == 0

    doc_view = svc.leaf("get_doc", doc_id="boot:intimate", include_dark=True)
    assert len(doc_view["entries"]) == 1
    merged_content = doc_view["entries"][0]["segments"][0]["content"]
    assert "已有私密底色：保留原有内容。" in merged_content
    assert "暗区合并项一：轻声沟通。" in merged_content
    assert "暗区合并项二：安全词优先。" in merged_content

    # Re-running is strictly idempotent
    res_again = run_ob_migration(svc, ob_src, now="2026-12-26T10:05:00+08:00")
    assert res_again["imported"] == 0
    assert res_again["deduplicated"] == 2


def test_p0_1_migrate_ob_multi_bucket_topics_stay_archived_light_and_dark(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    ob_src = tmp_path / "ob_multi_topics.json"
    ob_src.write_text(
        json.dumps(
            [
                {
                    "id": "lt_1",
                    "kind": "topic",
                    "slug": "alpha-project",
                    "title": "Alpha 项目",
                    "sensitivity": "light",
                    "content": "明区专题第一桶：初始化架构。",
                    "occurred_start": "2026-10-01T10:00:00+08:00",
                },
                {
                    "id": "lt_2",
                    "kind": "topic",
                    "slug": "alpha-project",
                    "title": "Alpha 项目",
                    "sensitivity": "light",
                    "content": "明区专题第二桶：补充部署文档。",
                    "occurred_start": "2026-10-05T10:00:00+08:00",
                },
                {
                    "id": "dk_1",
                    "kind": "topic",
                    "slug": "secret-vault",
                    "title": "暗区专题",
                    "sealed": True,
                    "content": "暗区专题第一桶：私密笔记甲。",
                    "occurred_start": "2026-10-02T23:00:00+08:00",
                },
                {
                    "id": "dk_2",
                    "kind": "topic",
                    "slug": "secret-vault",
                    "title": "暗区专题",
                    "sealed": True,
                    "content": "暗区专题第二桶：私密笔记乙。",
                    "occurred_start": "2026-10-06T23:00:00+08:00",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = run_ob_migration(svc, ob_src, archive_topics=True, now="2026-12-26T10:00:00+08:00")
    assert res["imported"] == 4
    assert res["archive_topics"] is True
    assert res["archived_topics"] == 2

    with svc.db.read_conn() as conn:
        light_doc = conn.execute(
            "SELECT status, fixed_sensitivity FROM documents WHERE slug = 'topic:alpha-project'"
        ).fetchone()
        dark_doc = conn.execute(
            "SELECT status, fixed_sensitivity FROM documents WHERE slug = 'topic:secret-vault'"
        ).fetchone()
        light_cnt = conn.execute(
            "SELECT COUNT(*) FROM entries e JOIN documents d ON d.id = e.doc_id WHERE d.slug = 'topic:alpha-project'"
        ).fetchone()[0]
        dark_cnt = conn.execute(
            "SELECT COUNT(*) FROM entries e JOIN documents d ON d.id = e.doc_id WHERE d.slug = 'topic:secret-vault'"
        ).fetchone()[0]

    assert light_doc is not None and light_doc["status"] == "archived"
    assert light_doc["fixed_sensitivity"] == "light"
    assert light_cnt == 2

    assert dark_doc is not None and dark_doc["status"] == "archived"
    assert dark_doc["fixed_sensitivity"] == "dark"
    assert dark_cnt == 2


# ---------------------------------------------------------------------------
# 2. P0-4 (migrate_ob .obplain.tar & suspected_sensitive_review)
# ---------------------------------------------------------------------------


def test_p0_4_obplain_tar_routing_and_suspected_sensitive_review(tmp_path: Path) -> None:
    tar_path = _write_obplain_tar(
        tmp_path / "sample.obplain.tar",
        {
            "data/archive/ordinary_b1.md": (
                "---\n"
                "id: b1\n"
                "name: 周末散步记录\n"
                "created: 2026-11-01T15:00:00+08:00\n"
                "tags:\n"
                "  - 日常\n"
                "---\n"
                "下午去公园走了两圈，天气很舒服。\n"
            ),
            "data/archive/sealed_b2.md": (
                "---\n"
                "id: b2\n"
                "name: 已封存深夜日记\n"
                "sealed: true\n"
                "created: 2026-11-02T23:30:00+08:00\n"
                "tags:\n"
                "  - 深夜\n"
                "---\n"
                "这段内容已封存，应该自动进入暗区。\n"
            ),
            "data/permanent/title_hit_b3.md": (
                "---\n"
                "id: b3\n"
                "name: 私密想法整理\n"
                "created: 2026-11-03T20:00:00+08:00\n"
                "tags:\n"
                "  - 随笔\n"
                "---\n"
                "关于未来生活节奏的一些零散念头。\n"
            ),
            "data/archive/tag_hit_b4.md": (
                "---\n"
                "id: b4\n"
                "name: 杂记条目\n"
                "created: 2026-11-04T19:00:00+08:00\n"
                "tags:\n"
                "  - 隐私\n"
                "---\n"
                "普通文字但打了隐私标签，应该保留明区并进人工复核清单。\n"
            ),
        },
    )

    cfg = RosemaryConfig(db_path=tmp_path / "unused.db", user_tz="Asia/Shanghai", day_cutoff="00:00")
    report = dry_run_ob_migration(tar_path, cfg, now="2026-12-26T10:00:00+08:00")

    assert report["total_buckets"] == 4
    assert report["sensitivity_counts"]["light"] == 3
    assert report["sensitivity_counts"]["dark"] == 1
    assert report["archive_topics"] is True

    top_review = report["suspected_sensitive_review"]
    top_by_id = {item["ob_id"]: item for item in top_review}
    assert set(top_by_id.keys()) == {"b3", "b4"}
    assert top_by_id["b3"]["sensitivity"] == "light"
    assert "私密" in top_by_id["b3"]["matched_keywords"]
    assert top_by_id["b4"]["sensitivity"] == "light"
    assert "隐私" in top_by_id["b4"]["matched_keywords"]

    hl = report["manual_review_highlights"]
    assert hl["requires_review"] is True
    hl_suspected = hl["suspected_sensitive_review"]
    assert hl_suspected["count"] == 2
    assert set(hl_suspected["ob_ids"]) == {"b3", "b4"}
    assert len(hl_suspected["items"]) == 2
    assert hl_suspected["warning"] is not None
    assert hl_suspected["warning"] in hl["warnings"]


# ---------------------------------------------------------------------------
# 3. P0-2 (No public `now` & confirm token real UTC clock)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_mcp_schemas_exact_8_tools_no_now_and_mend_hardening(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    mcp = create_mcp_server(svc)
    tools = await mcp.list_tools()

    tool_names = [t.name for t in tools]
    assert len(tool_names) == 8
    assert set(tool_names) == set(MCP_TOOL_NAMES)

    for tool in tools:
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
        assert isinstance(schema, dict)
        prop_names = _collect_schema_property_names(schema)
        assert "now" not in prop_names, f"MCP tool {tool.name!r} unexpectedly exposed 'now' in schema"

    mend_tool = next(t for t in tools if t.name == "mend")
    mend_schema = getattr(mend_tool, "input_schema", None) or getattr(mend_tool, "inputSchema", None)
    assert isinstance(mend_schema, dict)
    mend_props = mend_schema.get("properties", {})
    assert "confirm_declassify" not in mend_props
    assert "confirm_remove_dark" not in mend_props
    assert "confirm_token" in mend_props

    action_schema = mend_props["action"]
    action_enum = action_schema.get("enum")
    assert isinstance(action_enum, list) and len(action_enum) == 11
    assert "purge" not in action_enum


def test_p0_2_openapi_schema_has_no_now_on_v1_or_recall_hook(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, auth_tokens=["tok-openapi"])
    app = create_app(svc)
    openapi = app.openapi()
    components_schemas = openapi.get("components", {}).get("schemas", {})

    def _resolve_openapi_props(schema_obj: Any) -> set[str]:
        found: set[str] = set()
        if not isinstance(schema_obj, dict):
            return found
        ref = schema_obj.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
            target_name = ref.removeprefix("#/components/schemas/")
            found.update(_resolve_openapi_props(components_schemas.get(target_name, {})))
        props = schema_obj.get("properties")
        if isinstance(props, dict):
            for k, v in props.items():
                found.add(k)
                found.update(_resolve_openapi_props(v))
        for comb in ("anyOf", "oneOf", "allOf"):
            if isinstance(schema_obj.get(comb), list):
                for item in schema_obj[comb]:
                    found.update(_resolve_openapi_props(item))
        if isinstance(schema_obj.get("items"), dict):
            found.update(_resolve_openapi_props(schema_obj["items"]))
        return found

    checked_paths = 0
    for path, methods in openapi.get("paths", {}).items():
        if not (path.startswith("/api/v1/") or path == "/recall-hook"):
            continue
        checked_paths += 1
        for method_name, op in methods.items():
            if not isinstance(op, dict):
                continue
            for param in op.get("parameters", []):
                assert param.get("name") != "now", f"{method_name.upper()} {path} query/header exposes 'now'"
            req_body = op.get("requestBody", {})
            json_schema = req_body.get("content", {}).get("application/json", {}).get("schema")
            if json_schema is not None:
                prop_names = _resolve_openapi_props(json_schema)
                assert "now" not in prop_names, f"{method_name.upper()} {path} requestBody exposes 'now'"

    assert checked_paths >= 9  # /recall-hook + 8 tool routes (+ list_conflicts / recall-logs)


def test_p0_2_confirm_token_ttl_bound_to_real_utc_clock_not_caller_now(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _make_service(tmp_path)
    fake_utc = [datetime(2026, 12, 26, 2, 0, 0, tzinfo=timezone.utc)]
    monkeypatch.setattr(svc, "_real_now_utc", lambda: fake_utc[0])

    e_dark = svc.ink(
        "diary",
        [{"seg_id": "s1", "content": "深夜暗区内容待复核", "sensitivity": "dark"}],
        occurred_start="2026-12-26T09:00:00+08:00",
        server_received_at="2026-12-26T09:00:00+08:00",
    )

    # Issue Stage 1 token at real UTC 02:00:00
    stage1 = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        reason="人工复核降密",
        include_dark=True,
        now="2026-12-26T10:00:00+08:00",
    )
    assert stage1["requires_confirmation"] is True
    tok1 = stage1["confirm_token"]

    # Spoofing a far-future `now` on another mend call MUST NOT prune tok1
    _ = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        reason="另一个预览请求",
        include_dark=True,
        now="2099-01-01T00:00:00+08:00",
    )
    assert tok1 in svc._confirm_tokens

    # Direct prune with far-future now_dt also MUST NOT prune tok1
    with svc._confirm_tokens_lock:
        svc._prune_confirm_tokens_locked(datetime(2099, 1, 1, 0, 0, 0, tzinfo=timezone.utc))
    assert tok1 in svc._confirm_tokens

    # Completing Stage 2 with far-future caller `now` STILL succeeds because real UTC has not elapsed
    done = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        reason="人工复核降密",
        confirm_token=tok1,
        include_dark=True,
        now="2099-01-01T00:00:00+08:00",
    )
    assert done["has_dark"] is False

    # Re-darken, issue tok2, then advance real UTC past 300s -> MUST expire even if caller `now` is 1s later
    svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="dark",
        include_dark=True,
        now="2026-12-26T10:01:00+08:00",
    )
    stage2_prev = svc.mend(
        "set_sensitivity",
        entry_id=e_dark["entry_id"],
        sensitivity="light",
        reason="真实时钟过期验证",
        include_dark=True,
        now="2026-12-26T10:02:00+08:00",
    )
    tok2 = stage2_prev["confirm_token"]

    fake_utc[0] = fake_utc[0] + timedelta(seconds=301)
    with pytest.raises(PermissionDeniedError) as exc_exp:
        svc.mend(
            "set_sensitivity",
            entry_id=e_dark["entry_id"],
            sensitivity="light",
            reason="真实时钟过期验证",
            confirm_token=tok2,
            include_dark=True,
            now="2026-12-26T10:02:01+08:00",
        )
    assert exc_exp.value.code == "confirm_token_expired"
    assert tok2 not in svc._confirm_tokens


# ---------------------------------------------------------------------------
# 4. P0-3 (Dark external derivation boundary checking BOTH part & doc sensitivity)
# ---------------------------------------------------------------------------


def test_p0_3_dark_topic_light_segment_never_sent_to_external_llm_or_embedder(tmp_path: Path) -> None:
    spy_llm = _SpySplitLLM()
    spy_embed = _SpyEmbedder("bge-m3")
    svc = _make_service(
        tmp_path,
        allow_external_dark_derivation=False,
        llm_provider=spy_llm,
        embed_provider=spy_embed,
    )

    dark_topic_secret_text = "暗区主题本里的明区子段绝不可外发给外部模型"
    light_control_text = "明区日记对照条目可以正常外发切片和向量化"

    # Create a fixed_sensitivity='dark' topic containing a light-sensitivity segment
    e_dark_topic = svc.ink(
        "topic",
        target_id="topic:dark-capsule",
        fixed_sensitivity="dark",
        segments=[{"content": dark_topic_secret_text, "sensitivity": "light"}],
        occurred_start="2026-12-20T22:00:00+08:00",
        server_received_at="2026-12-20T22:00:00+08:00",
        enqueue_summary=False,
    )
    # Control light diary entry
    e_light = svc.ink(
        "diary",
        segments=[{"content": light_control_text, "sensitivity": "light"}],
        occurred_start="2026-12-20T10:00:00+08:00",
        server_received_at="2026-12-20T10:00:00+08:00",
        enqueue_summary=False,
    )

    # 1) DerivationWorker MUST use rule_split and NEVER call spy_llm or spy_embed for the dark topic part
    worker = DerivationWorker(svc, llm_provider=spy_llm, embed_provider=spy_embed)
    worker.drain(now="2026-12-20T22:05:00+08:00")

    assert all(dark_topic_secret_text not in t for t in spy_llm.seen_texts)
    assert all(dark_topic_secret_text not in t for t in spy_embed.seen_texts)
    assert any(light_control_text in t for t in spy_llm.seen_texts)
    assert any(light_control_text in t for t in spy_embed.seen_texts)

    with svc.db.read_conn() as conn:
        dark_part = conn.execute(
            "SELECT id, source, sensitivity FROM parts WHERE entry_id = ?",
            (e_dark_topic["entry_id"],),
        ).fetchone()
        dark_emb_cnt = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings WHERE part_id = ?",
            (dark_part["id"],),
        ).fetchone()[0]
        light_emb_cnt = conn.execute(
            "SELECT COUNT(*) FROM part_embeddings pe JOIN parts p ON p.id = pe.part_id WHERE p.entry_id = ?",
            (e_light["entry_id"],),
        ).fetchone()[0]
    assert dark_part["sensitivity"] == "light"
    assert dark_part["source"] == "rule_split"
    assert dark_emb_cnt == 0
    assert light_emb_cnt == 1

    # 2) reindex_embeddings MUST NEVER send that part to embed_provider
    reindex_spy = _SpyEmbedder("bge-m3")
    reindex_res = reindex_embeddings(svc, reindex_spy)
    assert reindex_res["indexed_parts"] == 1
    assert all(dark_topic_secret_text not in t for t in reindex_spy.seen_texts)
    assert any(light_control_text in t for t in reindex_spy.seen_texts)

    # 3) migrate_ob helpers MUST NEVER fetch or batch-embed a light part inside a dark topic
    ob_dark_topic_text = "迁移进暗区主题本的明区子段同样不可外发向量"
    e_ob_dark = svc.ink(
        "topic",
        target_id="topic:dark-capsule",
        segments=[{"content": ob_dark_topic_text, "sensitivity": "light"}],
        idempotency_key="ob_migrate:dark_cap_light_seg",
        meta={"source": "ob_migrate", "ob_id": "dark_cap_light_seg"},
        occurred_start="2026-12-21T22:00:00+08:00",
        server_received_at="2026-12-21T22:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE parts SET source = 'rule_split' WHERE entry_id = ?",
            (e_ob_dark["entry_id"],),
        )
        ob_part_id = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ?",
            (e_ob_dark["entry_id"],),
        ).fetchone()["id"]

    missing = _fetch_missing_ob_migration_parts_for_embedding(svc, model_name="bge-m3")
    assert all(pid != ob_part_id for pid, _ in missing)

    ob_embed_spy = _SpyEmbedder("bge-m3")
    embedded_cnt, batch_cnt = _batch_embed_parts(
        svc,
        ob_embed_spy,
        [(ob_part_id, ob_dark_topic_text)],
        batch_size=32,
    )
    assert embedded_cnt == 0
    assert batch_cnt == 0
    assert ob_embed_spy.seen_texts == []


# ---------------------------------------------------------------------------
# 5. P1-1 + P2-3 (/recall-hook client/server linkage & _chat_json cache)
# ---------------------------------------------------------------------------


def test_p1_1_hooks_defaults_raw_query_and_recent_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cc_hook = _load_script_module("rosemary_cc_hook_polish", CC_HOOK_PATH)
    tg_hook = _load_script_module("rosemary_tg_hook_polish", TG_HOOK_PATH)

    assert cc_hook.DEFAULT_TIMEOUT_SECONDS == 8.0
    assert tg_hook.DEFAULT_TIMEOUT_SECONDS == 8.0

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"results": [], "context_text": ""}).encode("utf-8")

    cc_calls: list[dict[str, Any]] = []

    def _cc_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        cc_calls.append({"body": json.loads(req.data.decode("utf-8")), "timeout": timeout})
        return _FakeResp()

    monkeypatch.setattr(cc_hook.urllib.request, "urlopen", _cc_urlopen)
    cc_seen = tmp_path / "cc_seen.json"
    cc_recent = tmp_path / "cc_recent.json"
    cc_hook.handle_hook_payload(
        {"prompt": "昨天讨论了京都的手冲咖啡馆", "session_id": "s_cc"},
        base_url="http://127.0.0.1:8000",
        token="tok-cc",
        seen_path=cc_seen,
        recent_path=cc_recent,
    )
    cc_hook.handle_hook_payload(
        {"prompt": "  后来呢  ", "session_id": "s_cc"},
        base_url="http://127.0.0.1:8000",
        token="tok-cc",
        seen_path=cc_seen,
        recent_path=cc_recent,
    )
    assert len(cc_calls) == 2
    assert cc_calls[0]["timeout"] == 8.0
    assert cc_calls[0]["body"]["exclude_recent_days"] == 0
    assert cc_calls[1]["timeout"] == 8.0
    assert cc_calls[1]["body"]["exclude_recent_days"] == 0
    assert cc_calls[1]["body"]["query"] == "后来呢"
    assert cc_calls[1]["body"]["recent_turns"] == ["昨天讨论了京都的手冲咖啡馆"]

    tg_calls: list[dict[str, Any]] = []

    def _tg_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        tg_calls.append({"body": json.loads(req.data.decode("utf-8")), "timeout": timeout})
        return _FakeResp()

    monkeypatch.setattr(tg_hook.urllib.request, "urlopen", _tg_urlopen)
    tg_seen = tmp_path / "tg_seen.json"
    tg_recent = tmp_path / "tg_recent.json"
    tg_hook.recall_for_telegram_message(
        "上个月去海边吃过那家生蚝店",
        chat_id="chat_tg",
        base_url="http://127.0.0.1:8000",
        token="tok-tg",
        seen_path=tg_seen,
        recent_path=tg_recent,
    )
    tg_hook.recall_for_telegram_message(
        "  叫啥来着  ",
        chat_id="chat_tg",
        base_url="http://127.0.0.1:8000",
        token="tok-tg",
        seen_path=tg_seen,
        recent_path=tg_recent,
    )
    assert len(tg_calls) == 2
    assert tg_calls[0]["timeout"] == 8.0
    assert tg_calls[0]["body"]["exclude_recent_days"] == 3
    assert tg_calls[1]["timeout"] == 8.0
    assert tg_calls[1]["body"]["exclude_recent_days"] == 3
    assert tg_calls[1]["body"]["query"] == "叫啥来着"
    assert tg_calls[1]["body"]["recent_turns"] == ["上个月去海边吃过那家生蚝店"]


def test_p1_1_needs_short_query_completion_boundary() -> None:
    # >= 40 chars with pronouns ("他", "她", "那个") -> False
    long_with_pronouns = "今天在咖啡馆又碰到他和她一起聊起那个去年冬天在北海道看雪的旅行计划，大家都很开心"
    assert len(long_with_pronouns) >= 40
    assert _needs_short_query_completion(long_with_pronouns) is False

    exact_40 = "他和她一起提起那个计划" + "很" * 29
    assert len(exact_40) == 40
    assert _needs_short_query_completion(exact_40) is False

    # < 40 chars short query (<= 25 chars) -> True
    assert _needs_short_query_completion("后来呢") is True
    assert _needs_short_query_completion("京都咖啡馆怎么样") is True

    # 26..39 chars with coref pronoun -> True
    mid_coref = "我想顺便问一下上次她提到的那个新开的咖啡馆现在还在营业吗"
    assert 25 < len(mid_coref) < 40
    assert _needs_short_query_completion(mid_coref) is True

    # 26..39 chars WITHOUT coref pronoun -> False
    mid_plain = "明天下午准备整理书架并把几本旧技术书放进储物箱里认真收好"
    assert 25 < len(mid_plain) < 40
    assert _needs_short_query_completion(mid_plain) is False


def test_p2_3_chat_json_strips_enable_thinking_on_400_and_caches_globally() -> None:
    clear_thinking_param_cache()
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "enable_thinking" in body:
            return httpx.Response(400, json={"error": {"message": "unknown field enable_thinking"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"selected_part_ids": ["prt_1"]}'}}]},
        )

    transport = httpx.MockTransport(_handler)
    try:
        with httpx.Client(transport=transport) as http_client:
            p1 = OpenAICompatibleLLMProvider(
                base_url="https://api.polish-test.example/v1",
                api_key="test-key",
                model_name="qwen-no-thinking-flag",
                client=http_client,
            )
            res1 = p1._chat_json("sys", "usr", disable_thinking=True)
            assert res1 == {"selected_part_ids": ["prt_1"]}
            assert len(seen_payloads) == 2
            assert seen_payloads[0].get("enable_thinking") is False
            assert "enable_thinking" not in seen_payloads[1]

            # Fresh provider instance with same (base_url, model_name) MUST skip enable_thinking directly
            p2 = OpenAICompatibleLLMProvider(
                base_url="https://api.polish-test.example/v1/",
                api_key="test-key",
                model_name="qwen-no-thinking-flag",
                client=http_client,
            )
            res2 = p2._chat_json("sys", "usr2", disable_thinking=True)
            assert res2 == {"selected_part_ids": ["prt_1"]}
            assert len(seen_payloads) == 3
            assert "enable_thinking" not in seen_payloads[2]
    finally:
        clear_thinking_param_cache()


def test_p1_1_no_gate_recall_hook_caps_hits_with_date_supplement(tmp_path: Path) -> None:
    token = "hook-cap-tok"
    svc = _make_service(tmp_path, auth_tokens=[token], recall_hook_gate_enabled=False)

    # 3 distinct older entries matching "青瓷茶盏" + 1 date-only entry on 2026-09-15
    for idx, day in enumerate(("2026-10-01", "2026-10-02", "2026-10-03"), start=1):
        svc.ink(
            "diary",
            [{"content": f"第{idx}次去景德镇挑选青瓷茶盏，釉色很温润。", "sensitivity": "light"}],
            occurred_start=f"{day}T14:00:00+08:00",
            server_received_at=f"{day}T14:05:00+08:00",
            enqueue_summary=False,
        )
    date_entry = svc.ink(
        "diary",
        [{"content": "九月十五号去植物园看睡莲，拍了很多胶片照片。", "sensitivity": "light"}],
        occurred_start="2026-09-15T15:00:00+08:00",
        server_received_at="2026-09-15T15:05:00+08:00",
        enqueue_summary=False,
    )

    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        for req_limit, expected_eff_limit in ((2, 2), (3, 3), (5, 3)):
            resp = client.post(
                "/recall-hook",
                headers=headers,
                json={
                    "query": "2026-09-15 那天之外我们还聊过青瓷茶盏",
                    "limit": req_limit,
                    "exclude_recent_days": 0,
                    "use_gate": False,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["gate_used"] is False
            assert data["effective_limit"] == expected_eff_limit
            assert len(data["results"]) <= expected_eff_limit
            assert len(data["results"]) <= 3
            assert data["total"] == len(data["results"])
            assert data["date_hint"] == "2026-09-15"
            assert any(h["entry_id"] == date_entry["entry_id"] for h in data["results"])
            assert any("date_hint" in h["matched_via"] for h in data["results"])


# ---------------------------------------------------------------------------
# 6. P1-2 + boot:people & PROMPT.md
# ---------------------------------------------------------------------------


def test_p1_2_boot_people_lazy_creation_isolation_and_zero_vector_hook(tmp_path: Path) -> None:
    clear_preference_notes_cache()
    token = "people-tok"
    svc = _make_service(tmp_path, auth_tokens=[token], recall_hook_gate_enabled=False)

    try:
        # Rejects dark fixed_sensitivity and dark segment
        with pytest.raises(ValidationError) as exc_fix:
            svc.ink(
                "boot",
                target_id="boot:people",
                fixed_sensitivity="dark",
                segments=[{"content": "- [朋友] 阿明 | 触发词: 阿明", "sensitivity": "dark"}],
            )
        assert exc_fix.value.code == "boot_sensitivity_mismatch"

        with pytest.raises(ValidationError) as exc_seg:
            svc.ink(
                "boot",
                target_id="boot:people",
                segments=[{"content": "- [朋友] 阿明 | 触发词: 阿明", "sensitivity": "dark"}],
            )
        assert exc_seg.value.code == "boot_sensitivity_mismatch"

        # Lazy creation via light ink succeeds with boot_profiles == []
        created = svc.ink(
            "boot",
            target_id="boot:people",
            segments=[
                {
                    "content": "- [家人] 妹妹小雨在杭州做建筑设计，养了一只橘猫 | 触发词: 小雨, 妹妹",
                    "sensitivity": "light",
                }
            ],
            occurred_start="2026-12-26T10:00:00+08:00",
            server_received_at="2026-12-26T10:00:00+08:00",
        )
        assert created["doc_id"] == "boot:people"

        with svc.db.read_conn() as conn:
            doc_row = conn.execute(
                "SELECT fixed_sensitivity, boot_profiles_json FROM documents WHERE slug = 'boot:people'"
            ).fetchone()
        assert doc_row["fixed_sensitivity"] == "light"
        assert json.loads(doc_row["boot_profiles_json"]) == []

        # Excluded from wake(day/night/code) static prefix
        for wake_mode in ("day", "night", "code"):
            w = svc.wake(mode=wake_mode, now="2026-12-26T12:00:00+08:00")
            assert "妹妹小雨在杭州做建筑设计" not in w["static_text"]

        # Deterministic zero-vector matching via service & /recall-hook
        direct_hits = svc.match_preference_notes("周末准备给小雨寄点特产", include_dark=False)
        assert len(direct_hits) == 1
        assert direct_hits[0]["source_id"] == "boot:people"
        assert direct_hits[0]["category"] == "家人"
        assert direct_hits[0]["matched_triggers"] == ["小雨"]

        app = create_app(svc)
        with TestClient(app) as client:
            resp = client.post(
                "/recall-hook",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": "周末准备给小雨寄点特产", "mode": "light", "use_gate": False},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert any(h["source_id"] == "boot:people" for h in data["preference_hits"])
            assert "妹妹小雨在杭州做建筑设计" in data["context_text"]
    finally:
        clear_preference_notes_cache()


def test_p1_2_ascii_short_trigger_word_boundary_matching(tmp_path: Path) -> None:
    clear_preference_notes_cache()
    svc = _make_service(tmp_path)
    try:
        svc.ink(
            "boot",
            target_id="boot:preferences",
            segments=[
                {
                    "content": (
                        "- [技术] 偏好轻量本地工具 | 触发词: ai, go\n"
                        "- [人物] 同事 Tom 负责后端接口 | 触发词: Tom\n"
                    ),
                    "sensitivity": "light",
                }
            ],
        )

        # Must NOT false-match substrings inside English words
        for non_match in ("said", "email", "good", "tomorrow", "I said email is good tomorrow"):
            assert svc.match_preference_notes(non_match, include_dark=False) == [], (
                f"Unexpected ASCII substring false match for query={non_match!r}"
            )

        # Must match seamlessly next to CJK characters
        hit_ai = svc.match_preference_notes("聊聊ai", include_dark=False)
        assert len(hit_ai) == 1 and "ai" in hit_ai[0]["matched_triggers"]

        hit_go = svc.match_preference_notes("用go写脚本", include_dark=False)
        assert len(hit_go) == 1 and "go" in hit_go[0]["matched_triggers"]

        hit_tom = svc.match_preference_notes("找Tom吃饭", include_dark=False)
        assert len(hit_tom) == 1 and "Tom" in hit_tom[0]["matched_triggers"]
    finally:
        clear_preference_notes_cache()


def test_p1_2_prompt_md_documents_preferences_people_format_and_allow_resurface() -> None:
    text = PROMPT_MD_PATH.read_text(encoding="utf-8")
    assert "boot:preferences" in text
    assert "boot:people" in text
    assert "- [类别] 说明 | 触发词: 词1, 词2" in text
    assert "allow_resurface?" in text


# ---------------------------------------------------------------------------
# 7. P1-3 / P1-4 / P2-2 / P2-3
# ---------------------------------------------------------------------------


def test_p1_3_config_llm_slot_api_key_isolation_across_base_urls() -> None:
    # Different sub-slot base_url MUST NOT leak main llm_api_key
    cfg_diff = RosemaryConfig(
        llm_base_url="https://main.example/v1",
        llm_api_key="main-secret-key",
        llm_model="main-model",
        gate_llm_base_url="https://gate.other.example/v1",
        gate_llm_model="gate-model",
        summary_llm_base_url="https://summary.other.example/v1",
        summary_llm_model="summary-model",
    )
    gate_slot = cfg_diff.resolve_gate_llm_config()
    summary_slot = cfg_diff.resolve_summary_llm_config()
    assert gate_slot.base_url == "https://gate.other.example/v1"
    assert gate_slot.api_key == ""
    assert summary_slot.base_url == "https://summary.other.example/v1"
    assert summary_slot.api_key == ""

    # Unset sub-slot base_url inherits main llm_api_key
    cfg_unset = RosemaryConfig(
        llm_base_url="https://main.example/v1",
        llm_api_key="main-secret-key",
        llm_model="main-model",
        gate_llm_model="gate-fast-model",
        summary_llm_model="summary-rich-model",
    )
    assert cfg_unset.resolve_gate_llm_config().api_key == "main-secret-key"
    assert cfg_unset.resolve_summary_llm_config().api_key == "main-secret-key"

    # Identical sub-slot base_url (even with trailing slash difference) inherits main llm_api_key
    cfg_same = RosemaryConfig(
        llm_base_url="https://main.example/v1",
        llm_api_key="main-secret-key",
        llm_model="main-model",
        gate_llm_base_url="https://main.example/v1/",
        summary_llm_base_url="https://main.example/v1",
    )
    assert cfg_same.resolve_gate_llm_config().api_key == "main-secret-key"
    assert cfg_same.resolve_summary_llm_config().api_key == "main-secret-key"


def test_p1_4_set_resurface_updates_sha256_and_preserves_mute_across_rebuild_and_worker(tmp_path: Path) -> None:
    splitter = _SpySplitLLM(split_paragraphs=True)
    svc = _make_service(tmp_path, llm_provider=splitter)

    # Part A: Multi-part segment mute -> verify content_sha256 sync + worker retry_derivation preservation
    e_multi = svc.ink(
        "diary",
        segments=[
            {
                "seg_id": "seg_1",
                "content": "多段拆分的上半段轻松日常\n\n多段拆分的下半段不想再主动浮现",
                "sensitivity": "light",
            },
            {
                "seg_id": "seg_2",
                "content": "第二段独立记录原文",
                "sensitivity": "light",
            },
        ],
        occurred_start="2026-12-20T18:00:00+08:00",
        server_received_at="2026-12-20T18:00:00+08:00",
        enqueue_summary=False,
    )
    worker = DerivationWorker(svc, llm_provider=splitter)
    worker.drain(now="2026-12-20T18:05:00+08:00")

    with svc.db.read_conn() as conn:
        seg1_parts = conn.execute(
            "SELECT id, content, allow_resurface FROM parts WHERE entry_id = ? AND seg_id = 'seg_1' ORDER BY part_index ASC",
            (e_multi["entry_id"],),
        ).fetchall()
    assert len(seg1_parts) == 2
    muted_part_id = seg1_parts[1]["id"]
    kept_part_id = seg1_parts[0]["id"]

    svc.mend(
        "set_resurface",
        part_id=muted_part_id,
        allow_resurface=False,
        now="2026-12-20T18:10:00+08:00",
    )

    with svc.db.read_conn() as conn:
        ent_row = conn.execute(
            """
            SELECT e.raw_segments_json, e.content_sha256, e.author, d.doc_type, d.slug
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.id = ?
            """,
            (e_multi["entry_id"],),
        ).fetchone()
    expected_sha = svc._compute_content_sha256(
        target_type=ent_row["doc_type"],
        slug=ent_row["slug"],
        author=ent_row["author"],
        segments=json.loads(ent_row["raw_segments_json"]),
    )
    assert ent_row["content_sha256"] == expected_sha

    # Worker re-derivation via retry_derivation MUST preserve muted part's allow_resurface == 0
    svc.mend("retry_derivation", entry_id=e_multi["entry_id"], now="2026-12-20T18:12:00+08:00")
    worker.drain(now="2026-12-20T18:15:00+08:00")

    with svc.db.read_conn() as conn:
        after_retry = conn.execute(
            "SELECT content, allow_resurface FROM parts WHERE entry_id = ? AND seg_id = 'seg_1' ORDER BY part_index ASC",
            (e_multi["entry_id"],),
        ).fetchall()
    assert len(after_retry) == 2
    by_text = {r["content"]: int(r["allow_resurface"]) for r in after_retry}
    assert by_text["多段拆分的上半段轻松日常"] == 1
    assert by_text["多段拆分的下半段不想再主动浮现"] == 0
    assert kept_part_id != muted_part_id

    # Part B: Muting a single-part segment via part_id updates sha256 & survives _rebuild_entry_parts
    # (via patch_entry on another segment) AND subsequent worker re-derivation
    e_two_seg = svc.ink(
        "diary",
        segments=[
            {"seg_id": "seg_a", "content": "不想再浮现的独立段落", "sensitivity": "light"},
            {"seg_id": "seg_b", "content": "待修补的另一段落原文", "sensitivity": "light"},
        ],
        occurred_start="2026-12-21T18:00:00+08:00",
        server_received_at="2026-12-21T18:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-21T18:05:00+08:00")

    with svc.db.read_conn() as conn:
        p_seg_a = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ? AND seg_id = 'seg_a'",
            (e_two_seg["entry_id"],),
        ).fetchone()["id"]

    svc.mend("set_resurface", part_id=p_seg_a, allow_resurface=False, now="2026-12-21T18:10:00+08:00")

    with svc.db.read_conn() as conn:
        ent_b = conn.execute(
            """
            SELECT e.raw_segments_json, e.content_sha256, e.author, d.doc_type, d.slug
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.id = ?
            """,
            (e_two_seg["entry_id"],),
        ).fetchone()
    parsed_segs_b = json.loads(ent_b["raw_segments_json"])
    assert parsed_segs_b[0]["allow_resurface"] is False
    assert ent_b["content_sha256"] == svc._compute_content_sha256(
        target_type=ent_b["doc_type"],
        slug=ent_b["slug"],
        author=ent_b["author"],
        segments=parsed_segs_b,
    )

    # Trigger _rebuild_entry_parts via patch_entry on seg_b
    svc.mend(
        "patch_entry",
        entry_id=e_two_seg["entry_id"],
        expected_version=2,
        patches=[{"old_text": "待修补的另一段落原文", "new_text": "已修补的另一段落新文"}],
        now="2026-12-21T18:15:00+08:00",
    )
    with svc.db.read_conn() as conn:
        rebuilt_a = conn.execute(
            "SELECT allow_resurface FROM parts WHERE entry_id = ? AND seg_id = 'seg_a'",
            (e_two_seg["entry_id"],),
        ).fetchone()
        rebuilt_b = conn.execute(
            "SELECT allow_resurface FROM parts WHERE entry_id = ? AND seg_id = 'seg_b'",
            (e_two_seg["entry_id"],),
        ).fetchone()
    assert int(rebuilt_a["allow_resurface"]) == 0
    assert int(rebuilt_b["allow_resurface"]) == 1

    # Worker re-derivation after patch_entry also preserves allow_resurface == 0
    worker.drain(now="2026-12-21T18:20:00+08:00")
    with svc.db.read_conn() as conn:
        derived_a = conn.execute(
            "SELECT allow_resurface FROM parts WHERE entry_id = ? AND seg_id = 'seg_a'",
            (e_two_seg["entry_id"],),
        ).fetchone()
    assert int(derived_a["allow_resurface"]) == 0


def test_p2_2_generate_week_summary_respects_day_cutoff(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, day_cutoff="04:00")
    # 2026-W50 spans Monday 2026-12-07 .. Sunday 2026-12-13.
    svc.ink(
        "diary",
        segments=[{"content": "第50周周日的日记记录", "sensitivity": "light"}],
        occurred_start="2026-12-13T15:00:00+08:00",
        server_received_at="2026-12-13T15:05:00+08:00",
        enqueue_summary=False,
    )
    generate_day_summary(
        svc.db,
        diary_date="2026-12-13",
        track="light",
        now_str="2026-12-14T01:00:00+08:00",
        status="sealed",
        user_tz="Asia/Shanghai",
    )

    # Monday 01:30 with day_cutoff="04:00" -> business date is still Sunday 2026-12-13 -> MUST skip!
    skipped_res = generate_week_summary(
        svc.db,
        week_key="2026-W50",
        track="light",
        now_str="2026-12-14T01:30:00+08:00",
        user_tz="Asia/Shanghai",
        day_cutoff="04:00",
    )
    assert skipped_res["skipped"] is True
    assert skipped_res["reason"] == "week_not_finished"
    assert skipped_res["current_business_date"] == "2026-12-13"

    # Same timestamp with day_cutoff="00:00" -> business date is Monday 2026-12-14 -> allowed to seal!
    sealed_res = generate_week_summary(
        svc.db,
        week_key="2026-W50",
        track="light",
        now_str="2026-12-14T01:30:00+08:00",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
    )
    assert sealed_res.get("skipped") is not True
    assert sealed_res["status"] == "sealed"
    assert sealed_res["period_key"] == "2026-W50"


def test_p2_3_backup_sh_portable_lf_and_wal_shm_restore_warning() -> None:
    raw = BACKUP_SH_PATH.read_bytes()
    assert b"\r\n" not in raw, "scripts/backup.sh must use LF line endings only"
    text = raw.decode("utf-8")
    assert "mapfile" not in text, "scripts/backup.sh must not rely on bash 4+ mapfile"
    assert ".db-wal" in text
    assert ".db-shm" in text
    assert "停止" in text or "Stop" in text


# ---------------------------------------------------------------------------
# 8. Lightweight companion enhancements
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_companion_remind_lead_days_migration_wake_mcp_and_rest(tmp_path: Path) -> None:
    assert CURRENT_SCHEMA_VERSION == 6

    # 1) Schema v4 -> v5 migration adds `lead_days` with default 0 and zero data loss
    v4_path = tmp_path / "legacy_v4.db"
    db_seed = Database(v4_path, user_tz="Asia/Shanghai")
    db_seed.init_db()
    # Downgrade `reminders` to v4 shape (without lead_days) and set user_version = 4
    raw = sqlite3.connect(str(v4_path))
    raw.executescript(
        """
        PRAGMA foreign_keys = OFF;
        CREATE TABLE reminders_v4 (
            id                        TEXT PRIMARY KEY,
            idempotency_key           TEXT UNIQUE,
            title                     TEXT NOT NULL,
            notes                     TEXT,
            due_at                    TEXT,
            anchor_due_at             TEXT,
            recurrence                TEXT,
            recurrence_interval       INTEGER,
            sensitivity               TEXT NOT NULL DEFAULT 'light',
            source_entry_id           TEXT,
            completed_at              TEXT,
            snoozed_until             TEXT,
            last_complete_key         TEXT,
            last_complete_result_json TEXT,
            deleted_at                TEXT,
            updated_at                TEXT NOT NULL
        );
        INSERT INTO reminders_v4 (id, title, due_at, sensitivity, updated_at)
        VALUES ('rem_legacy_1', '旧版提醒', '2026-12-30', 'light', '2026-12-20T10:00:00+08:00');
        DROP TABLE reminders;
        ALTER TABLE reminders_v4 RENAME TO reminders;
        PRAGMA user_version = 4;
        """
    )
    raw.commit()
    raw.close()

    migrated_db = Database(v4_path, user_tz="Asia/Shanghai")
    migrated_db.init_db()
    with migrated_db.read_conn() as conn:
        uv = int(conn.execute("PRAGMA user_version").fetchone()[0])
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(reminders)").fetchall()}
        legacy_row = conn.execute(
            "SELECT title, lead_days FROM reminders WHERE id = 'rem_legacy_1'"
        ).fetchone()
    assert uv == 6
    assert "lead_days" in cols
    assert legacy_row["title"] == "旧版提醒"
    assert int(legacy_row["lead_days"]) == 0

    # 2) Wake preview vs hidden vs due lifecycle
    token = "lead-days-tok"
    svc = _make_service(tmp_path, db_name="lead_days.db", auth_tokens=[token])
    rem = svc.remind(
        "upsert",
        title="筹备元旦聚餐",
        notes="提前订包间",
        due_at="2026-12-28",
        lead_days=3,
        now="2026-12-20T10:00:00+08:00",
    )["reminder"]
    assert rem["lead_days"] == 3

    # 5 days away (2026-12-23) -> hidden from wake(day)
    w_5d = svc.wake(mode="day", now="2026-12-23T10:00:00+08:00")
    assert "筹备元旦聚餐" not in w_5d["dynamic_text"]

    # 2 days away (2026-12-26) -> appears in wake(day) dynamic section as preview (预告)
    w_2d = svc.wake(mode="day", now="2026-12-26T10:00:00+08:00")
    assert "筹备元旦聚餐" in w_2d["dynamic_text"]
    assert "预告" in w_2d["dynamic_text"]
    assert "- [提醒] 筹备元旦聚餐" not in w_2d["dynamic_text"]

    # On due_at (2026-12-28) -> becomes normal due reminder (NOT 预告)
    w_due = svc.wake(mode="day", now="2026-12-28T10:00:00+08:00")
    assert "- [提醒] 筹备元旦聚餐" in w_due["dynamic_text"]
    assert "[预告" not in w_due["dynamic_text"]

    # 3) Supported via MCP `remind`
    mcp = create_mcp_server(svc)
    mcp_res = _extract_mcp_json(
        await mcp.call_tool(
            "remind",
            {
                "action": "upsert",
                "title": "MCP 提前预告提醒",
                "due_at": "2026-12-31",
                "lead_days": 4,
            },
        )
    )
    assert mcp_res["reminder"]["lead_days"] == 4

    # 4) Supported via REST `/api/v1/remind`
    app = create_app(svc)
    with TestClient(app) as client:
        rest_res = client.post(
            "/api/v1/remind",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "action": "upsert",
                "title": "REST 提前预告提醒",
                "due_at": "2027-01-05",
                "lead_days": 5,
            },
        )
        assert rest_res.status_code == 200
        assert rest_res.json()["reminder"]["lead_days"] == 5


def test_companion_providers_day_summary_prompts_include_closing_mood_cue() -> None:
    captured_systems: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_systems.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "fine_text": "今天过得很充实，睡前约定明天继续聊京都行程。",
                                    "coarse_text": "充实的一天。",
                                    "key_points": [],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as http_client:
        provider = OpenAICompatibleLLMProvider(
            base_url="https://api.summary-prompt.example/v1",
            api_key="k",
            model_name="summary-test",
            client=http_client,
        )
        provider.summarize_day(
            "(2026-12-26T22:00:00+08:00) 聊了京都行程",
            keep_longer_items=[],
            track="light",
            diary_date="2026-12-26",
        )
        provider.reduce_day_summaries(
            [{"fine_text": "分段一", "coarse_text": "分段一", "key_points": []}],
            keep_longer_items=[],
            track="light",
            diary_date="2026-12-26",
        )

    assert len(captured_systems) == 2
    assert "收尾心境/未完话头" in captured_systems[0]
    assert "收尾心境/未完话头" in captured_systems[1]


def test_companion_wake_conflicts_hidden_by_default_and_shown_when_enabled(tmp_path: Path) -> None:
    db_file = tmp_path / "wake_conflicts.db"
    svc_default = _make_service(tmp_path, db_name=db_file.name)
    assert svc_default.config.wake_include_conflicts is False

    e1 = svc_default.ink(
        "diary",
        [{"content": "我现在住在杭州西湖边", "sensitivity": "light"}],
        occurred_start="2026-12-01T10:00:00+08:00",
        server_received_at="2026-12-01T10:00:00+08:00",
        enqueue_summary=False,
    )
    e2 = svc_default.ink(
        "diary",
        [{"content": "我已经搬到上海静安区住了", "sensitivity": "light"}],
        occurred_start="2026-12-20T10:00:00+08:00",
        server_received_at="2026-12-20T10:00:00+08:00",
        enqueue_summary=False,
    )

    with svc_default.db.write_tx() as conn:
        p1 = conn.execute("SELECT id FROM parts WHERE entry_id = ?", (e1["entry_id"],)).fetchone()["id"]
        p2 = conn.execute("SELECT id FROM parts WHERE entry_id = ?", (e2["entry_id"],)).fetchone()["id"]
        conn.execute(
            """
            INSERT INTO conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at)
            VALUES ('cfl_test_1', ?, ?, '居住地从杭州变更为上海', 'light', 'pending', '2026-12-20T10:05:00+08:00')
            """,
            (p2, p1),
        )

    # Stored in DB and visible via leaf(action="list_conflicts")
    listed = svc_default.leaf("list_conflicts")
    assert listed["total"] == 1
    assert listed["conflicts"][0]["id"] == "cfl_test_1"

    # Hidden from wake(day) when wake_include_conflicts=False (default)
    w_off = svc_default.wake(mode="day", now="2026-12-26T10:00:00+08:00")
    assert "cfl_test_1" not in w_off["dynamic_text"]
    assert "待处理冲突" not in w_off["dynamic_text"]

    # Rendered in wake(day) when wake_include_conflicts=True
    svc_on = _make_service(tmp_path, db_name=db_file.name, wake_include_conflicts=True)
    w_on = svc_on.wake(mode="day", now="2026-12-26T10:00:00+08:00")
    assert "cfl_test_1" in w_on["dynamic_text"]
    assert "待处理冲突 1 条" in w_on["dynamic_text"]


def test_companion_quote_reminder_narrowed_to_non_verbatim_user_quote_only(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Fires ONLY when author="user_quote" and verbatim=False with paired quotes
    r_fire = svc.ink(
        "diary",
        [{"content": "她说「今晚月色真美」然后笑了", "sensitivity": "light", "verbatim": False}],
        author="user_quote",
        allow_duplicate=True,
        occurred_start="2026-12-26T10:00:00+08:00",
        server_received_at="2026-12-26T10:00:00+08:00",
    )
    assert "quote_reminder" in r_fire
    assert "1 处引号" in r_fire["quote_reminder"]

    # Absent when verbatim=True
    r_verbatim = svc.ink(
        "diary",
        [{"content": "她说「今晚月色真美」然后笑了", "sensitivity": "light", "verbatim": True}],
        author="user_quote",
        allow_duplicate=True,
        occurred_start="2026-12-26T10:01:00+08:00",
        server_received_at="2026-12-26T10:01:00+08:00",
    )
    assert "quote_reminder" not in r_verbatim

    # Absent when author="assistant"
    r_assistant = svc.ink(
        "diary",
        [{"content": "我回了一句「确实很美」", "sensitivity": "light", "verbatim": False}],
        author="assistant",
        allow_duplicate=True,
        occurred_start="2026-12-26T10:02:00+08:00",
        server_received_at="2026-12-26T10:02:00+08:00",
    )
    assert "quote_reminder" not in r_assistant

    # Absent when author="mixed"
    r_mixed = svc.ink(
        "diary",
        [{"content": "聊天里提到“下周去吃火锅”", "sensitivity": "light", "verbatim": False}],
        author="mixed",
        allow_duplicate=True,
        occurred_start="2026-12-26T10:03:00+08:00",
        server_received_at="2026-12-26T10:03:00+08:00",
    )
    assert "quote_reminder" not in r_mixed

    # Absent on postcard(write) even with paired quotes
    r_pc = svc.postcard(
        "write",
        channel="talk",
        content="留一张明信片：「明天记得带伞」",
        now="2026-12-26T10:04:00+08:00",
    )
    assert "quote_reminder" not in r_pc
