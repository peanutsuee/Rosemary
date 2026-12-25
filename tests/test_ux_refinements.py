"""Dedicated tests for Rosemary UX refinements:
1. wake modes: day (default) / night / code, rejecting legacy talk_light / talk_dark.
2. code mode boot profiles: boot:profile + boot:rules + boot:code_rules (never boot:intimate)
   + active light category='code' topics only.
3. topic lightweight category + fixed_sensitivity (light | dark) one-way ratchet & zero leakage
   across leaf, recall, /recall-hook, wake(day/code/night), trash, derivation_status, export.
4. Day/week summaries strictly scan diary only (never mix topic content).
5. Idempotent DB migration for existing DBs missing documents.category & OB migration topic categories.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from rosemary.config import RosemaryConfig
from rosemary.db import Database
from rosemary.errors import NotFoundError, ValidationError
from rosemary.exporter import export_markdown
from rosemary.http_app import create_app
from rosemary.mcp_server import create_mcp_server
from rosemary.migrate_ob import run_ob_migration
from rosemary.providers import RuleBasedLLMProvider
from rosemary.service import RosemaryService
from rosemary.summaries import seal_overdue_summaries


def _make_service(tmp_path: Path, *, auth_tokens: list[str] | None = None) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=tuple(auth_tokens or ["test-token-ux"]),
    )
    return RosemaryService(cfg, llm_provider=RuleBasedLLMProvider())


# ---------------------------------------------------------------------------
# 1. Three wake modes (day default / night / code) & legacy mode rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wake_three_modes_default_day_and_reject_legacy_names(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    mcp = create_mcp_server(svc)
    app = create_app(svc)
    headers = {"Authorization": "Bearer test-token-ux"}

    # Default wake() uses mode="day"
    w_default = svc.wake(now="2026-12-16T10:00:00+08:00")
    assert w_default["mode"] == "day"
    assert w_default["profile"] == "day"
    assert w_default["channel"] == "talk"

    # Legacy mode names are rejected across Service, HTTP REST, and MCP
    for legacy_mode in ("talk_light", "talk_dark"):
        with pytest.raises(ValidationError) as exc:
            svc.wake(mode=legacy_mode, now="2026-12-16T10:00:00+08:00")
        assert exc.value.code == "invalid_wake_mode"

        with pytest.raises(ToolError):
            await mcp.call_tool("wake", {"mode": legacy_mode})

    with TestClient(app) as client:
        r_default = client.post("/api/v1/wake", headers=headers, json={"now": "2026-12-16T10:00:00+08:00"})
        assert r_default.status_code == 200
        assert r_default.json()["mode"] == "day"

        for legacy_mode in ("talk_light", "talk_dark"):
            r_bad = client.post("/api/v1/wake", headers=headers, json={"mode": legacy_mode})
            assert r_bad.status_code == 422

    # Custom boot doc default profiles use ["day", "night"] for light and ["night"] for dark
    svc.ink(
        "boot",
        [{"content": "自定义明区底色", "sensitivity": "light"}],
        target_id="custom_light",
        fixed_sensitivity="light",
    )
    svc.ink(
        "boot",
        [{"content": "自定义暗区底色", "sensitivity": "dark"}],
        target_id="custom_dark",
        fixed_sensitivity="dark",
    )
    light_doc = svc.leaf("get_doc", doc_id="boot:custom_light")["document"]
    dark_doc = svc.leaf("get_doc", doc_id="boot:custom_dark", include_dark=True)["document"]
    assert light_doc["boot_profiles"] == ["day", "night"]
    assert dark_doc["boot_profiles"] == ["night"]


# ---------------------------------------------------------------------------
# 2. code mode boot profiles + category='code' active light topic filtering
# ---------------------------------------------------------------------------


def test_wake_code_mode_loads_profile_rules_code_rules_and_only_light_code_topics(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Populate all 4 default boot docs
    svc.ink("boot", [{"content": "称呼：婷，所在城市：上海", "sensitivity": "light"}], target_id="boot:profile")
    svc.ink("boot", [{"content": "相处底线：说人话不打官腔", "sensitivity": "light"}], target_id="boot:rules")
    svc.ink("boot", [{"content": "写代码规矩：必须跑完 pytest", "sensitivity": "light"}], target_id="boot:code_rules")
    svc.ink("boot", [{"content": "INTIMATE_BOOT_SECRET_ONLY_NIGHT", "sensitivity": "dark"}], target_id="boot:intimate")

    # Create topics across categories, statuses, and sensitivities
    t_code_default = svc.ink(
        "topic",
        [{"content": "Rosemary 核心代码架构", "sensitivity": "light"}],
        target_id="rosemary",
        title="Rosemary",
        summary_hint="本地 SQLite MCP 记忆库",
    )
    assert t_code_default["category"] == "code"
    assert t_code_default["fixed_sensitivity"] == "light"

    t_code_explicit = svc.ink(
        "topic",
        [{"content": "前端组件库重构", "sensitivity": "light"}],
        target_id="ui-kit",
        title="UI Kit",
        category="CODE",  # normalized to lowercase 'code'
        summary_hint="轻量组件库",
    )
    assert t_code_explicit["category"] == "code"

    t_idea = svc.ink(
        "topic",
        [{"content": "灵感仓库：以后做个播客剪辑工具", "sensitivity": "light"}],
        target_id="podcast-idea",
        title="Podcast Idea",
        category="idea",
        summary_hint="播客点子",
    )
    assert t_idea["category"] == "idea"

    t_personal = svc.ink(
        "topic",
        [{"content": "私人专题：今年体检与运动计划", "sensitivity": "light"}],
        target_id="health-plan",
        title="Health Plan",
        category="personal",
        summary_hint="体检与运动",
    )
    assert t_personal["category"] == "personal"

    svc.ink(
        "topic",
        [{"content": "已结项代码项目", "sensitivity": "light"}],
        target_id="old-code",
        title="Old Code",
        category="code",
        summary_hint="已结项",
    )
    svc.mend("set_doc_status", doc_id="topic:old-code", status="archived")

    svc.ink(
        "topic",
        [{"content": "DARK_CODE_TOPIC_SECRET", "sensitivity": "dark"}],
        target_id="secret-code",
        title="Secret Code",
        category="code",
        summary_hint="暗区代码本",
    )

    now_str = "2026-12-16T10:00:00+08:00"
    w_code = svc.wake(mode="code", now=now_str)

    # Boot docs: profile + rules + code_rules loaded; intimate NEVER loaded
    code_boot_slugs = [b["slug"] for b in w_code["boot_docs"]]
    assert code_boot_slugs == ["boot:code_rules", "boot:profile", "boot:rules"]
    assert "称呼：婷" in w_code["static_text"]
    assert "说人话不打官腔" in w_code["static_text"]
    assert "必须跑完 pytest" in w_code["static_text"]
    assert "INTIMATE_BOOT_SECRET_ONLY_NIGHT" not in w_code["rendered_text"]

    # Topics: ONLY active light category='code' topics!
    code_topic_slugs = {t["slug"] for t in w_code["topics"]}
    assert code_topic_slugs == {"topic:rosemary", "topic:ui-kit"}
    assert w_code["dark_topics"] == []
    for excluded in ("topic:podcast-idea", "topic:health-plan", "topic:old-code", "topic:secret-code", "暗区代码本"):
        assert excluded not in w_code["rendered_text"]

    # leaf(list_docs) category filtering & serialized metadata
    idea_docs = svc.leaf("list_docs", doc_type="topic", category="idea")
    assert [d["slug"] for d in idea_docs["documents"]] == ["topic:podcast-idea"]
    assert idea_docs["documents"][0]["category"] == "idea"
    assert idea_docs["documents"][0]["fixed_sensitivity"] == "light"

    personal_docs = svc.leaf("list_docs", doc_type="topic", category="personal")
    assert [d["slug"] for d in personal_docs["documents"]] == ["topic:health-plan"]

    code_docs_light = svc.leaf("list_docs", doc_type="topic", category="code", include_dark=False)
    assert {d["slug"] for d in code_docs_light["documents"]} == {"topic:rosemary", "topic:ui-kit"}

    code_docs_dark = svc.leaf("list_docs", doc_type="topic", category="code", include_dark=True)
    assert {d["slug"] for d in code_docs_dark["documents"]} == {"topic:rosemary", "topic:ui-kit", "topic:secret-code"}

    # Updating category on existing topic via ink
    svc.ink(
        "topic",
        [{"content": "点子正式立项，转成代码项目", "sensitivity": "light"}],
        target_id="podcast-idea",
        category="code",
    )
    updated_doc = svc.leaf("get_doc", doc_id="topic:podcast-idea")["document"]
    assert updated_doc["category"] == "code"


# ---------------------------------------------------------------------------
# 3. Dark topic creation/upgrade ratchet + 100% zero leakage + wake(night) listing
# ---------------------------------------------------------------------------


def test_dark_topic_ratchet_zero_leakage_and_night_listing(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    app = create_app(svc)
    headers = {"Authorization": "Bearer test-token-ux"}

    # A. Created with fixed_sensitivity='dark' even when initial segment is light (draft notes!)
    dt_explicit = svc.ink(
        "topic",
        [{"content": "DRAFT_LIGHT_SEG_IN_DARK_TOPIC_A 规划大纲与节奏设计", "sensitivity": "light"}],
        target_id="nsfw-draft",
        title="NSFW 更新草稿",
        category="personal",
        summary_hint="新场景设定与草稿",
        fixed_sensitivity="dark",
        occurred_start="2026-12-05T20:00:00+08:00",
    )
    assert dt_explicit["fixed_sensitivity"] == "dark"

    # B. Created as light topic, then upgraded via dark segment ink (mixed light + dark segments)
    dt_mixed_1 = svc.ink(
        "topic",
        [{"content": "MIXED_LIGHT_SEG_TOPIC_B 前期普通构思", "sensitivity": "light"}],
        target_id="mixed-secret",
        title="混合升暗本",
        category="code",
        summary_hint="后加了暗段",
        occurred_start="2026-12-05T21:00:00+08:00",
    )
    assert dt_mixed_1["fixed_sensitivity"] == "light"
    dt_mixed_2 = svc.ink(
        "topic",
        [{"content": "MIXED_DARK_SEG_TOPIC_B 正式暗区正文", "sensitivity": "dark"}],
        target_id="mixed-secret",
        occurred_start="2026-12-05T21:30:00+08:00",
    )
    assert dt_mixed_2["fixed_sensitivity"] == "dark"

    # C. Created as light topic, then upgraded by explicit wordlist auto-upgrade on ink
    dt_wordlist = svc.ink(
        "topic",
        [{"content": "WORDLIST_UPGRADE_TOPIC_C 昨晚聊到做爱的偏好", "sensitivity": "light"}],
        target_id="wordlist-secret",
        title="词表升暗本",
        category="personal",
        summary_hint="自动触发硬底线",
        occurred_start="2026-12-05T22:00:00+08:00",
    )
    assert dt_wordlist["auto_upgraded_segments"]
    assert dt_wordlist["fixed_sensitivity"] == "dark"

    # D. Created as light topic, then upgraded via mend(set_sensitivity light->dark) + ONE-WAY RATCHET
    dt_mend = svc.ink(
        "topic",
        [{"content": "MEND_UPGRADE_TOPIC_D 原本标明区后来改暗", "sensitivity": "light"}],
        target_id="mend-secret",
        title="手动升暗本",
        category="idea",
        summary_hint="通过 mend 升暗",
        occurred_start="2026-12-05T22:30:00+08:00",
    )
    assert dt_mend["fixed_sensitivity"] == "light"
    svc.mend("set_sensitivity", entry_id=dt_mend["entry_id"], sensitivity="dark")
    doc_d = svc.leaf("get_doc", doc_id="topic:mend-secret", include_dark=True)["document"]
    assert doc_d["fixed_sensitivity"] == "dark"

    # Attempt declassifying the entry dark->light: entry segment declassifies, but topic stays fixed_sensitivity='dark'!
    d_s1 = svc.mend(
        "set_sensitivity",
        entry_id=dt_mend["entry_id"],
        sensitivity="light",
        confirm_declassify=True,
        reason="false positive check",
        include_dark=True,
    )
    assert d_s1["requires_confirmation"] is True
    svc.mend(
        "set_sensitivity",
        entry_id=dt_mend["entry_id"],
        sensitivity="light",
        reason="false positive check",
        confirm_token=d_s1["confirm_token"],
        include_dark=True,
    )
    doc_d_after = svc.leaf("get_doc", doc_id="topic:mend-secret", include_dark=True)["document"]
    assert doc_d_after["fixed_sensitivity"] == "dark"

    # E. Light topic upgraded via mend(patch_entry) introducing an explicit wordlist term
    dt_patch = svc.ink(
        "topic",
        [{"content": "PATCH_UPGRADE_TOPIC_E 普通待替换草稿", "sensitivity": "light"}],
        target_id="patch-secret",
        title="补丁升暗本",
        category="code",
        summary_hint="patch 触发升暗",
        occurred_start="2026-12-05T23:00:00+08:00",
    )
    patch_res = svc.mend(
        "patch_entry",
        entry_id=dt_patch["entry_id"],
        expected_version=1,
        patches=[{"old_text": "普通待替换草稿", "new_text": "包含BDSM安全词设置"}],
    )
    assert patch_res["auto_upgraded_segments"]
    doc_e = svc.leaf("get_doc", doc_id="topic:patch-secret", include_dark=True)["document"]
    assert doc_e["fixed_sensitivity"] == "dark"

    # F. Archived dark topic must NOT appear in wake(night) active dark topics list
    svc.ink(
        "topic",
        [{"content": "ARCHIVED_DARK_TOPIC_CONTENT", "sensitivity": "dark"}],
        target_id="archived-secret",
        title="已结项暗区本",
        category="personal",
        summary_hint="已结项不占夜色目录",
        occurred_start="2026-12-05T23:30:00+08:00",
    )
    svc.mend("set_doc_status", doc_id="topic:archived-secret", status="archived", include_dark=True)

    # Mark light-only entry inside dark topic A as derivation_status='failed', and add another soft-deleted light entry
    dt_trash_in_dark = svc.ink(
        "topic",
        [{"content": "TRASHED_LIGHT_IN_DARK_TOPIC", "sensitivity": "light"}],
        target_id="nsfw-draft",
        occurred_start="2026-12-06T09:00:00+08:00",
    )
    svc.mend(
        "soft_delete",
        entry_id=dt_trash_in_dark["entry_id"],
        reason="cleanup",
        include_dark=True,
        now="2026-12-16T09:00:00+08:00",
    )
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entries SET derivation_status = 'failed', derivation_error = 'secret fail' WHERE id = ?",
            (dt_explicit["entry_id"],),
        )

    now_str = "2026-12-16T10:00:00+08:00"
    dark_slugs = [
        "topic:nsfw-draft",
        "topic:mixed-secret",
        "topic:wordlist-secret",
        "topic:mend-secret",
        "topic:patch-secret",
    ]
    dark_markers = [
        "NSFW 更新草稿",
        "新场景设定与草稿",
        "DRAFT_LIGHT_SEG_IN_DARK_TOPIC_A",
        "MIXED_LIGHT_SEG_TOPIC_B",
        "MIXED_DARK_SEG_TOPIC_B",
        "WORDLIST_UPGRADE_TOPIC_C",
        "MEND_UPGRADE_TOPIC_D",
        "PATCH_UPGRADE_TOPIC_E",
        "混合升暗本",
        "词表升暗本",
        "手动升暗本",
        "补丁升暗本",
        "已结项暗区本",
    ]

    # 1) wake(day) & wake(code): ZERO dark topic names, hints, counts, trash counts, or derivation failures
    for mode_name in ("day", "code"):
        w = svc.wake(mode=mode_name, now=now_str)
        assert w["dark_topics"] == []
        assert w["topics"] == []
        assert w["alerts"]["derivation_failed_count"] == 0
        assert w["alerts"]["trash"]["count"] == 0
        for slug in dark_slugs:
            assert slug not in w["rendered_text"]
        for marker in dark_markers:
            assert marker not in w["rendered_text"]

    # 2) wake(night): lists ALL 5 active dark topics with slug, title, category, summary_hint (excludes archived!)
    w_night = svc.wake(mode="night", now=now_str)
    night_dark_slugs = {t["slug"] for t in w_night["dark_topics"]}
    assert night_dark_slugs == set(dark_slugs)
    assert {t["slug"] for t in w_night["topics"]} == set(dark_slugs)
    assert "topic:archived-secret" not in night_dark_slugs
    assert "## 活跃暗区主题本" in w_night["static_text"]
    assert "NSFW 更新草稿" in w_night["static_text"]
    assert "新场景设定与草稿" in w_night["static_text"]
    assert "已结项暗区本" not in w_night["static_text"]
    assert w_night["alerts"]["derivation_failed_count"] == 1
    assert w_night["alerts"]["trash"]["count"] == 1

    # 3) leaf(include_dark=False): 404 on get_doc & get_entry (even light-only entry in dark topic!), omitted from list_docs & derivation_status
    for slug in dark_slugs:
        with pytest.raises(NotFoundError) as exc_doc:
            svc.leaf("get_doc", doc_id=slug, include_dark=False)
        assert exc_doc.value.code == "doc_not_found"

    for eid in (dt_explicit["entry_id"], dt_mixed_1["entry_id"], dt_mend["entry_id"]):
        with pytest.raises(NotFoundError) as exc_ent:
            svc.leaf("get_entry", entry_id=eid, include_dark=False)
        assert exc_ent.value.code == "entry_not_found"

    light_list = svc.leaf("list_docs", doc_type="topic", include_dark=False, include_archived=True)
    assert light_list["total"] == 0
    assert light_list["documents"] == []

    ds_light = svc.leaf("derivation_status", include_dark=False)
    assert ds_light["counts"]["failed"] == 0
    assert ds_light["total"] == 0

    # 4) recall(include_dark=False) & POST /recall-hook(mode='light'): 0 hits even on light draft text inside dark topic!
    for query in ("DRAFT_LIGHT_SEG_IN_DARK_TOPIC_A", "MIXED_LIGHT_SEG_TOPIC_B", "MEND_UPGRADE_TOPIC_D"):
        assert svc.recall(query, include_dark=False)["total"] == 0
        assert svc.recall(query, include_dark=True)["total"] >= 1

    with TestClient(app) as client:
        for query in ("DRAFT_LIGHT_SEG_IN_DARK_TOPIC_A", "MIXED_LIGHT_SEG_TOPIC_B", "MEND_UPGRADE_TOPIC_D"):
            r_hook_light = client.post(
                "/recall-hook",
                headers=headers,
                json={"query": query, "mode": "light", "now": now_str},
            )
            assert r_hook_light.status_code == 200
            assert r_hook_light.json()["total"] == 0

            r_hook_dark = client.post(
                "/recall-hook",
                headers=headers,
                json={"query": query, "mode": "dark", "now": now_str},
            )
            assert r_hook_dark.status_code == 200
            assert r_hook_dark.json()["total"] >= 1

    # 5) export_markdown: light/ strictly skips ALL dark topics (including light draft segments!); dark/ includes them
    exp_dir = tmp_path / "export_dark_topics"
    exp = export_markdown(svc, exp_dir, include_dark=True, include_archived=True)
    assert exp["light"]["topic_files"] == []
    assert exp["dark"] is not None
    dark_topic_names = {Path(p).name for p in exp["dark"]["topic_files"]}
    assert "nsfw-draft.md" in dark_topic_names
    assert "mixed-secret.md" in dark_topic_names
    assert "mend-secret.md" in dark_topic_names

    light_blob = "\n".join(p.read_text(encoding="utf-8") for p in (exp_dir / "light").rglob("*.md"))
    dark_blob = "\n".join(p.read_text(encoding="utf-8") for p in (exp_dir / "dark").rglob("*.md"))
    assert "DRAFT_LIGHT_SEG_IN_DARK_TOPIC_A" not in light_blob
    assert "MIXED_LIGHT_SEG_TOPIC_B" not in light_blob
    assert "DRAFT_LIGHT_SEG_IN_DARK_TOPIC_A" in dark_blob
    assert "MIXED_LIGHT_SEG_TOPIC_B" in dark_blob


# ---------------------------------------------------------------------------
# 4. Day & week summaries strictly scan diary ONLY (never mix any topic)
# ---------------------------------------------------------------------------


def test_day_and_week_summaries_strictly_exclude_all_topics(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Same dates across fine day (Dec 14), coarse day (Dec 08), and past week (Dec 02)
    # Write diary entries
    svc.ink(
        "diary",
        [{"content": "DIARY_WEEK_CONTENT 十二月二日去美术馆看展", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-02T15:00:00+08:00",
    )
    svc.ink(
        "diary",
        [{"content": "DIARY_COARSE_CONTENT 十二月八日买了一束洋桔梗", "sensitivity": "light"}],
        occurred_start="2026-12-08T15:00:00+08:00",
    )
    svc.ink(
        "diary",
        [{"content": "DIARY_FINE_CONTENT 十二月十四日一起煮了寿喜烧", "sensitivity": "light"}],
        occurred_start="2026-12-14T19:00:00+08:00",
    )
    svc.ink(
        "diary",
        [{"content": "DIARY_TODAY_CONTENT 十二月十六日上午晒太阳", "sensitivity": "light"}],
        occurred_start="2026-12-16T09:00:00+08:00",
    )

    # Write topic entries (code, idea, personal, dark) on those EXACT SAME dates with keep_longer=True!
    topic_leaks = [
        ("code-proj", "code", "light", "TOPIC_CODE_NEVER_IN_SUMMARY", "2026-12-02T16:00:00+08:00"),
        ("idea-vault", "idea", "light", "TOPIC_IDEA_NEVER_IN_SUMMARY", "2026-12-08T16:00:00+08:00"),
        ("personal-note", "personal", "light", "TOPIC_PERSONAL_NEVER_IN_SUMMARY", "2026-12-14T20:00:00+08:00"),
        ("dark-draft", "personal", "dark", "TOPIC_DARK_NEVER_IN_SUMMARY", "2026-12-14T21:00:00+08:00"),
        ("today-topic", "code", "light", "TOPIC_TODAY_NEVER_IN_SUMMARY", "2026-12-16T09:30:00+08:00"),
    ]
    for slug, cat, sens, marker, ts in topic_leaks:
        svc.ink(
            "topic",
            [{"content": f"{marker} 主题本专属内容", "sensitivity": sens, "keep_longer": True}],
            target_id=slug,
            category=cat,
            occurred_start=ts,
        )

    now_str = "2026-12-16T10:00:00+08:00"
    seal_overdue_summaries(
        svc.db,
        config=svc.config,
        llm_provider=svc.llm_provider,
        now=now_str,
        tracks=("light", "full"),
        include_dirty=True,
    )

    # Inspect raw summaries table directly
    with svc.db.read_conn() as conn:
        summary_rows = conn.execute(
            "SELECT fine_text, coarse_text, key_points_json FROM summaries"
        ).fetchall()
    summary_blob = "\n".join(
        f"{r['fine_text'] or ''} {r['coarse_text'] or ''} {r['key_points_json'] or ''}"
        for r in summary_rows
    )
    assert "DIARY_WEEK_CONTENT" in summary_blob
    assert "DIARY_COARSE_CONTENT" in summary_blob
    assert "DIARY_FINE_CONTENT" in summary_blob
    for _, _, _, marker, _ in topic_leaks:
        assert marker not in summary_blob

    # Also verify wake(day) and wake(night) summaries/today never mix topic content
    for mode_name in ("day", "night"):
        w = svc.wake(mode=mode_name, now=now_str, lazy_seal=False)
        for _, _, _, marker, _ in topic_leaks:
            assert marker not in w["rendered_text"]


# ---------------------------------------------------------------------------
# 5. Idempotent legacy DB migration (adding category) & OB migration categories
# ---------------------------------------------------------------------------


def test_init_db_migrates_legacy_documents_missing_category_column(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE documents (
                id                 TEXT PRIMARY KEY,
                doc_type           TEXT NOT NULL CHECK (doc_type IN ('diary', 'topic', 'boot')),
                slug               TEXT UNIQUE,
                title              TEXT NOT NULL,
                summary_hint       TEXT,
                boot_profiles_json TEXT,
                fixed_sensitivity  TEXT CHECK (fixed_sensitivity IN ('light', 'dark')),
                diary_date         TEXT,
                status             TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
                deleted_at         TEXT,
                purge_after        TEXT,
                created_at         TEXT NOT NULL,
                updated_at         TEXT NOT NULL,
                CHECK (doc_type != 'boot' OR fixed_sensitivity IS NOT NULL)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO documents (
                id, doc_type, slug, title, summary_hint, boot_profiles_json,
                fixed_sensitivity, diary_date, status, created_at, updated_at
            )
            VALUES
                ('topic:old-proj', 'topic', 'topic:old-proj', 'Old Proj', 'legacy topic', NULL, NULL, NULL, 'active', '2026-12-01T10:00:00+08:00', '2026-12-01T10:00:00+08:00'),
                ('diary:2026-12-01', 'diary', 'diary:2026-12-01', '2026-12-01', NULL, NULL, NULL, '2026-12-01', 'active', '2026-12-01T10:00:00+08:00', '2026-12-01T10:00:00+08:00')
            """
        )
        conn.commit()
    finally:
        conn.close()

    db = Database(db_path)
    db.init_db()
    # Calling init_db a second time is completely idempotent
    db.init_db()

    with db.read_conn() as rconn:
        cols = {row["name"] for row in rconn.execute("PRAGMA table_info(documents)").fetchall()}
        assert "category" in cols
        topic_row = rconn.execute("SELECT category FROM documents WHERE id = 'topic:old-proj'").fetchone()
        diary_row = rconn.execute("SELECT category FROM documents WHERE id = 'diary:2026-12-01'").fetchone()
        boot_row = rconn.execute("SELECT category FROM documents WHERE id = 'boot:profile'").fetchone()
        assert topic_row["category"] == "code"
        assert diary_row["category"] is None
        assert boot_row["category"] is None


def test_ob_migration_extracts_topic_category_and_fixed_sensitivity(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    ob_path = tmp_path / "ob_topics.json"
    ob_payload = [
        {
            "id": "ob_t_code",
            "kind": "topic",
            "slug": "alpha-engine",
            "title": "Alpha Engine",
            "content": "核心渲染引擎重构计划。",
            "sensitivity": "light",
            "created_at": "2026-12-01T10:00:00+08:00",
        },
        {
            "id": "ob_t_idea",
            "kind": "topic",
            "category": "idea",
            "slug": "novel-ideas",
            "title": "Novel Ideas",
            "content": "短篇科幻小说灵感集。",
            "sensitivity": "light",
            "created_at": "2026-12-02T10:00:00+08:00",
        },
        {
            "id": "ob_t_personal",
            "kind": "project",
            "slug": "life-journal-topic",
            "title": "Life Topic",
            "tags": ["personal"],
            "content": "私人旅行与生活清单。",
            "sensitivity": "light",
            "created_at": "2026-12-03T10:00:00+08:00",
        },
        {
            "id": "ob_t_dark",
            "kind": "topic",
            "slug": "sealed-notes",
            "title": "Sealed Notes",
            "tags": ["personal"],
            "status": "sealed",
            "content": "OB_MIGRATED_DARK_TOPIC_SECRET 封存私密专题。",
            "created_at": "2026-12-04T10:00:00+08:00",
        },
    ]
    ob_path.write_text(json.dumps(ob_payload, ensure_ascii=False), encoding="utf-8")

    res = run_ob_migration(svc, ob_path, split_mode="rule", now="2026-12-16T10:00:00+08:00")
    assert res["imported"] == 4

    d_code = svc.leaf("get_doc", doc_id="topic:alpha-engine")["document"]
    d_idea = svc.leaf("get_doc", doc_id="topic:novel-ideas")["document"]
    d_personal = svc.leaf("get_doc", doc_id="topic:life-journal-topic")["document"]
    assert (d_code["category"], d_code["fixed_sensitivity"]) == ("code", "light")
    assert (d_idea["category"], d_idea["fixed_sensitivity"]) == ("idea", "light")
    assert (d_personal["category"], d_personal["fixed_sensitivity"]) == ("personal", "light")

    # Dark migrated topic is invisible in light mode & code mode, listed in night mode!
    with pytest.raises(NotFoundError):
        svc.leaf("get_doc", doc_id="topic:sealed-notes", include_dark=False)
    d_dark = svc.leaf("get_doc", doc_id="topic:sealed-notes", include_dark=True)["document"]
    assert (d_dark["category"], d_dark["fixed_sensitivity"]) == ("personal", "dark")

    w_code = svc.wake(mode="code", now="2026-12-16T10:00:00+08:00")
    assert [t["slug"] for t in w_code["topics"]] == ["topic:alpha-engine"]
    w_night = svc.wake(mode="night", now="2026-12-16T10:00:00+08:00")
    assert [t["slug"] for t in w_night["dark_topics"]] == ["topic:sealed-notes"]
