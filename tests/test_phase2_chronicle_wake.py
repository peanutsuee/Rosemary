"""Phase 2 Item 1 unit tests: recent 180-day keep_longer thin chronicle in wake()."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from rosemary.config import RosemaryConfig
from rosemary.providers import RuleBasedLLMProvider
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer


def _make_service(
    tmp_path: Path,
    *,
    llm_provider: RuleBasedLLMProvider | None = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
    )
    return RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm_provider,
    )


def _extract_chronicle_section_lines(static_text: str) -> list[str]:
    marker = "## 近半年重点年表\n"
    assert marker in static_text
    after = static_text.split(marker, 1)[1]
    block = after.split("\n\n", 1)[0]
    return block.splitlines()


def test_wake_chronicle_day_night_code_isolation_and_topic_exclusion(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, llm_provider=RuleBasedLLMProvider())
    now_str = "2026-12-27T10:30:00+08:00"

    svc.ink("boot", [{"content": "普通底色设定", "sensitivity": "light"}], target_id="boot:profile")
    svc.ink("boot", [{"content": "暗区底色设定", "sensitivity": "dark"}], target_id="boot:intimate")

    # Diary keep_longer entries (light + dark in mixed entry, plus second light diary & dark diary)
    e_mixed_diary = svc.ink(
        "diary",
        [
            {"content": "决定明年春季搬去海边城市住一阵", "sensitivity": "light", "keep_longer": True},
            {"content": "同条里的暗区重点绝不能漏给明区", "sensitivity": "dark", "keep_longer": True},
        ],
        occurred_start="2026-11-10T14:00:00+08:00",
    )
    e_light_diary_2 = svc.ink(
        "diary",
        [{"content": "终于把年度体检所有复查指标都拿齐了", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-11-25T16:00:00+08:00",
    )
    e_dark_diary = svc.ink(
        "diary",
        [{"content": "深夜日记里的暗区专属重点约定", "sensitivity": "dark", "keep_longer": True}],
        occurred_start="2026-12-01T22:00:00+08:00",
    )

    # Topic keep_longer entries across ALL categories (code / idea / personal) + dark topic:
    # MUST be strictly excluded from wake(day) & wake(night) chronicle!
    svc.ink(
        "topic",
        [{"content": "代码主题重点绝不混进日记年表", "sensitivity": "light", "keep_longer": True}],
        target_id="topic:rosemary_code",
        category="code",
        occurred_start="2026-11-12T10:00:00+08:00",
    )
    svc.ink(
        "topic",
        [{"content": "灵感主题重点绝不混进日记年表", "sensitivity": "light", "keep_longer": True}],
        target_id="topic:film_idea",
        category="idea",
        occurred_start="2026-11-15T10:00:00+08:00",
    )
    svc.ink(
        "topic",
        [{"content": "私人主题重点绝不混进日记年表", "sensitivity": "light", "keep_longer": True}],
        target_id="topic:life_plan",
        category="personal",
        occurred_start="2026-11-18T10:00:00+08:00",
    )
    svc.ink(
        "topic",
        [{"content": "暗区主题本重点绝不混进日记年表", "sensitivity": "dark", "keep_longer": True}],
        target_id="topic:secret_vault",
        category="personal",
        occurred_start="2026-12-02T22:00:00+08:00",
    )

    # Seed a past week diary entry so sealed week summary exists for section ordering check
    svc.ink(
        "diary",
        [{"content": "十二月第一周的普通日常流水", "sensitivity": "light"}],
        occurred_start="2026-12-03T10:00:00+08:00",
    )

    # 1. day mode: light diary only; zero dark leakage AND zero topic leakage
    w_day = svc.wake(mode="day", now=now_str, lazy_seal=True)
    assert w_day["chronicle_total"] == 2
    assert len(w_day["chronicle"]) == 2
    assert all(c["doc_type"] == "diary" for c in w_day["chronicle"])
    assert [c["date_display"] for c in w_day["chronicle"]] == ["2026-11-10", "2026-11-25"]
    assert [c["entry_id"] for c in w_day["chronicle"]] == [
        e_mixed_diary["entry_id"],
        e_light_diary_2["entry_id"],
    ]
    assert "决定明年春季搬去海边城市住一阵" in w_day["static_text"]
    assert "终于把年度体检所有复查指标都拿齐了" in w_day["static_text"]
    for forbidden_day in (
        "同条里的暗区重点",
        "深夜日记里的暗区专属重点约定",
        "代码主题重点绝不混进日记年表",
        "灵感主题重点绝不混进日记年表",
        "私人主题重点绝不混进日记年表",
        "暗区主题本重点绝不混进日记年表",
        "topic:rosemary_code",
        "topic:film_idea",
        "topic:life_plan",
        "topic:secret_vault",
    ):
        assert forbidden_day not in w_day["rendered_text"]
    assert "近半年另有" not in w_day["static_text"]

    # Section placement: after ## 开机底色 and before ## 封账周摘要
    idx_boot = w_day["static_text"].index("## 开机底色")
    idx_chronicle = w_day["static_text"].index("## 近半年重点年表")
    idx_week = w_day["static_text"].index("## 封账周摘要")
    assert idx_boot < idx_chronicle < idx_week

    # Prompt-Cache dict key order preserved
    keys = list(w_day.keys())
    assert keys.index("static_text") < keys.index("current_time")
    assert keys.index("rendered_text") < keys.index("current_time")
    assert keys.index("dynamic_text") < keys.index("chronicle")
    assert keys.index("dynamic_text") < keys.index("chronicle_total")

    # 2. night mode: includes light + dark diary keep_longer items ONLY; strictly excludes ALL topics!
    w_night = svc.wake(mode="night", now=now_str, lazy_seal=True)
    assert w_night["chronicle_total"] == 4
    assert len(w_night["chronicle"]) == 4
    assert all(c["doc_type"] == "diary" for c in w_night["chronicle"])
    assert [c["date_display"] for c in w_night["chronicle"]] == [
        "2026-11-10",
        "2026-11-10",
        "2026-11-25",
        "2026-12-01",
    ]
    assert "同条里的暗区重点绝不能漏给明区" in w_night["static_text"]
    assert "深夜日记里的暗区专属重点约定" in w_night["static_text"]
    assert e_dark_diary["entry_id"] in w_night["static_text"]
    for forbidden_topic_content in (
        "代码主题重点绝不混进日记年表",
        "灵感主题重点绝不混进日记年表",
        "私人主题重点绝不混进日记年表",
        "暗区主题本重点绝不混进日记年表",
    ):
        assert forbidden_topic_content not in w_night["rendered_text"]
    # Night chronicle still placed after ## 活跃暗区主题本 (directory listing) and before ## 封账周摘要
    idx_dark_topics = w_night["static_text"].index("## 活跃暗区主题本")
    idx_night_chronicle = w_night["static_text"].index("## 近半年重点年表")
    idx_night_week = w_night["static_text"].index("## 封账周摘要")
    assert idx_dark_topics < idx_night_chronicle < idx_night_week

    # 3. code mode: NEVER loads or renders chronicle
    w_code = svc.wake(mode="code", now=now_str, lazy_seal=False)
    assert w_code["chronicle"] == []
    assert w_code["chronicle_total"] == 0
    assert "## 近半年重点年表" not in w_code["rendered_text"]
    assert "决定明年春季搬去海边城市住一阵" not in w_code["rendered_text"]


def test_wake_chronicle_hard_cap_20_and_omitted_count_isolation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    today = date(2026, 12, 27)
    now_str = "2026-12-27T11:00:00+08:00"

    # Seed 25 light diary keep_longer entries across 25 distinct past days (oldest = day-30 .. newest = day-6)
    for idx in range(1, 26):
        d = today - timedelta(days=31 - idx)
        svc.ink(
            "diary",
            [{"content": f"明区重点事件编号_{idx:02d}", "sensitivity": "light", "keep_longer": True}],
            occurred_start=f"{d.isoformat()}T12:00:00+08:00",
        )

    # Also seed 4 dark diary keep_longer entries on recent days; day mode must NEVER count them!
    for idx in range(1, 5):
        d = today - timedelta(days=idx)
        svc.ink(
            "diary",
            [{"content": f"暗区重点事件编号_{idx:02d}", "sensitivity": "dark", "keep_longer": True}],
            occurred_start=f"{d.isoformat()}T22:00:00+08:00",
        )

    # Also seed light & dark topic keep_longer entries; neither day nor night may count them!
    svc.ink(
        "topic",
        [{"content": "主题本重点不应计入年表总数", "sensitivity": "light", "keep_longer": True}],
        target_id="topic:not_chronicle_light",
        occurred_start="2026-12-20T10:00:00+08:00",
    )
    svc.ink(
        "topic",
        [{"content": "暗区主题本重点不应计入年表总数", "sensitivity": "dark", "keep_longer": True}],
        target_id="topic:not_chronicle_dark",
        occurred_start="2026-12-21T10:00:00+08:00",
    )

    w_day = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert w_day["chronicle_total"] == 25
    assert len(w_day["chronicle"]) == 20
    # Most recent 20 light entries (06..25), strictly ascending
    assert w_day["chronicle"][0]["text"] == "明区重点事件编号_06"
    assert w_day["chronicle"][-1]["text"] == "明区重点事件编号_25"
    assert "明区重点事件编号_05" not in w_day["static_text"]
    assert "暗区重点事件" not in w_day["rendered_text"]
    assert "主题本重点不应计入年表总数" not in w_day["rendered_text"]

    section_lines = _extract_chronicle_section_lines(w_day["static_text"])
    bullet_lines = [ln for ln in section_lines if ln.startswith("- ")]
    note_lines = [ln for ln in section_lines if ln.startswith("> ")]
    assert len(bullet_lines) == 20
    assert len(note_lines) == 1
    assert "近半年另有 5 条重点记录未展开" in note_lines[0]

    # Night mode sees total = 25 + 4 = 29 (excluding topics), caps at 20, omitted = 9
    w_night = svc.wake(mode="night", now=now_str, lazy_seal=False)
    assert w_night["chronicle_total"] == 29
    assert len(w_night["chronicle"]) == 20
    night_lines = _extract_chronicle_section_lines(w_night["static_text"])
    assert len([ln for ln in night_lines if ln.startswith("- ")]) == 20
    assert any("近半年另有 9 条重点记录未展开" in ln for ln in night_lines)


def test_wake_chronicle_single_line_normalization_and_60_char_cap(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    now_str = "2026-12-27T12:00:00+08:00"

    multiline_long = (
        "第一行核心决定：\n"
        "第二行补充细节\r\n"
        "\t第三行带有多余   空白   并且整段文字非常非常非常非常非常长远远超过六十个字符限制的尾巴内容XYZ"
    )
    created = svc.ink(
        "diary",
        [{"content": multiline_long, "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-20T15:00:00+08:00",
    )

    w = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert len(w["chronicle"]) == 1
    item = w["chronicle"][0]
    assert "\n" not in item["text"]
    assert "\r" not in item["text"]
    assert "\t" not in item["text"]
    assert "  " not in item["text"]
    assert len(item["text"]) <= 60
    assert item["text"].endswith("…")

    section_lines = _extract_chronicle_section_lines(w["static_text"])
    assert len(section_lines) == 1
    expected_prefix = f"- 2026-12-20 (diary:2026-12-20 / {created['entry_id']}): "
    assert section_lines[0].startswith(expected_prefix)
    assert "\n" not in section_lines[0]
    assert "\r" not in section_lines[0]


def test_wake_chronicle_prompt_cache_static_stability_excludes_today(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    now_str = "2026-12-27T14:00:00+08:00"

    # Existing yesterday keep_longer milestone
    svc.ink(
        "diary",
        [{"content": "昨天的重点里程碑", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-26T18:00:00+08:00",
    )

    w_before = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert w_before["chronicle_total"] == 1

    # Write today's keep_longer diary entry
    svc.ink(
        "diary",
        [{"content": "今天新写下的重点日记里程碑", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-27T13:30:00+08:00",
    )

    w_after = svc.wake(mode="day", now="2026-12-27T14:05:00+08:00", lazy_seal=False)
    # Prompt-Cache static_text MUST remain byte-for-byte identical!
    assert w_after["static_text"] == w_before["static_text"]
    assert w_after["chronicle_total"] == 1
    assert "今天新写下的重点日记里程碑" not in w_after["static_text"]
    # Today's diary entry still surfaces in dynamic fallback
    assert "今天新写下的重点日记里程碑" in w_after["dynamic_text"]


def test_wake_chronicle_boundary_exclusions(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    today = date(2026, 12, 27)
    now_str = "2026-12-27T10:00:00+08:00"

    exact_180d = today - timedelta(days=180)
    older_181d = today - timedelta(days=181)

    # 1. Exact 180-day boundary -> INCLUDED
    e_boundary = svc.ink(
        "diary",
        [{"content": "刚好一百八十天边界的重点记忆", "sensitivity": "light", "keep_longer": True}],
        occurred_start=f"{exact_180d.isoformat()}T10:00:00+08:00",
    )
    # 2. 181 days ago -> EXCLUDED
    svc.ink(
        "diary",
        [{"content": "超过一百八十天的陈旧重点", "sensitivity": "light", "keep_longer": True}],
        occurred_start=f"{older_181d.isoformat()}T10:00:00+08:00",
    )
    # 3. keep_longer=False -> EXCLUDED
    svc.ink(
        "diary",
        [{"content": "普通非重点日记", "sensitivity": "light", "keep_longer": False}],
        occurred_start="2026-12-10T10:00:00+08:00",
    )
    # 4. boot:* with keep_longer=True -> EXCLUDED
    svc.ink(
        "boot",
        [{"content": "开机底色里的keep_longer绝不进年表", "sensitivity": "light", "keep_longer": True}],
        target_id="boot:profile",
        occurred_start="2026-12-10T10:00:00+08:00",
    )
    # 5. Soft-deleted entry -> EXCLUDED
    e_del_entry = svc.ink(
        "diary",
        [{"content": "被软删除的重点条目", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-11T10:00:00+08:00",
    )
    svc.mend("soft_delete", entry_id=e_del_entry["entry_id"], reason="cleanup", now=now_str)
    # 6. Soft-deleted diary doc -> EXCLUDED
    svc.ink(
        "diary",
        [{"content": "整天被软删的日记重点", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-12T10:00:00+08:00",
    )
    del_doc_preview = svc.mend("soft_delete", doc_id="diary:2026-12-12", reason="cleanup", now=now_str)
    svc.mend(
        "soft_delete",
        doc_id="diary:2026-12-12",
        confirm_token=del_doc_preview["confirm_token"],
        reason="cleanup",
        now=now_str,
    )
    # 7. Superseded part -> EXCLUDED
    e_sup = svc.ink(
        "diary",
        [{"content": "已被新事实替代的旧重点", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-13T10:00:00+08:00",
    )
    e_new = svc.ink(
        "diary",
        [{"content": "替代后的最新有效重点", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-12-14T10:00:00+08:00",
    )
    svc.mend(
        "supersede_part",
        part_id=e_sup["part_ids"][0],
        superseded_by_part_id=e_new["part_ids"][0],
        reason="updated decision",
        now=now_str,
    )

    w = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert w["chronicle_total"] == 2
    assert [c["entry_id"] for c in w["chronicle"]] == [e_boundary["entry_id"], e_new["entry_id"]]
    assert "刚好一百八十天边界的重点记忆" in w["static_text"]
    assert "替代后的最新有效重点" in w["static_text"]
    for forbidden in (
        "超过一百八十天的陈旧重点",
        "普通非重点日记",
        "被软删除的重点条目",
        "整天被软删的日记重点",
        "已被新事实替代的旧重点",
    ):
        assert forbidden not in w["static_text"]
    # Boot text appears in boot block, NOT inside chronicle section
    chronicle_lines = _extract_chronicle_section_lines(w["static_text"])
    assert not any("开机底色里的keep_longer绝不进年表" in ln for ln in chronicle_lines)


def test_wake_chronicle_empty_renders_no_section(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    svc.ink("diary", [{"content": "普通日常", "sensitivity": "light"}], occurred_start="2026-12-20T10:00:00+08:00")
    svc.ink(
        "topic",
        [{"content": "仅主题本有重点时年表区块仍为空", "sensitivity": "light", "keep_longer": True}],
        target_id="topic:only_topic_key",
        occurred_start="2026-12-20T10:00:00+08:00",
    )
    w = svc.wake(mode="day", now="2026-12-27T10:00:00+08:00", lazy_seal=False)
    assert w["chronicle"] == []
    assert w["chronicle_total"] == 0
    assert "## 近半年重点年表" not in w["static_text"]


def test_wake_chronicle_token_budget_pruning_order(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, llm_provider=RuleBasedLLMProvider())
    now_str = "2026-12-16T10:00:00+08:00"

    # Relative to 2026-12-16 (Wed):
    # W49 (Nov 30..Dec 6) is a sealed week; Dec 08 is coarse day; Dec 14 is fine day.
    # Older diary dates (Oct 10, Nov 10) sit outside the 3-week summary window but inside the 180-day chronicle.
    svc.ink(
        "diary",
        [{"content": "W49 周摘要普通日常记录" + "内容" * 30, "sensitivity": "light"}],
        occurred_start="2026-12-02T10:00:00+08:00",
    )
    ch_old = svc.ink(
        "diary",
        [{"content": "较早的重点年表条目一号" + "详情" * 20, "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-10-10T10:00:00+08:00",
    )
    ch_new = svc.ink(
        "diary",
        [{"content": "较新的重点年表条目二号" + "详情" * 20, "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-11-10T10:00:00+08:00",
    )
    svc.ink(
        "diary",
        [{"content": "粗日十二月八日普通记录" + "细节" * 30, "sensitivity": "light"}],
        occurred_start="2026-12-08T10:00:00+08:00",
    )
    svc.ink(
        "diary",
        [{"content": "细日十二月十四日核心记录", "sensitivity": "light"}],
        occurred_start="2026-12-14T10:00:00+08:00",
    )
    svc.postcard("write", channel="talk", content="一张频道明信片", now="2026-12-16T08:00:00+08:00")

    # Seal summaries first
    w_full = svc.wake(mode="day", now=now_str, lazy_seal=True)
    assert len(w_full["week_summaries"]) == 1
    assert len(w_full["chronicle"]) == 2
    assert len(w_full["coarse_day_summaries"]) == 1
    assert len(w_full["postcards"]) == 1

    old_pid = f"chronicle:{ch_old['part_ids'][0]}"
    new_pid = f"chronicle:{ch_new['part_ids'][0]}"
    pc_pid = w_full["postcards"][0]["prune_id"]

    # Tight budget prunes strictly: week -> oldest chronicle -> newer chronicle -> coarse -> postcard
    w_tight = svc.wake(mode="day", now=now_str, lazy_seal=False, token_budget=10)
    assert w_tight["truncated"] == [
        "summary:week:2026-W49",
        old_pid,
        new_pid,
        "summary:day_coarse:2026-12-08",
        pc_pid,
    ]
    assert w_tight["chronicle"] == []
    assert "## 近半年重点年表" not in w_tight["static_text"]

    # Partial budget: choose a budget that prunes week + oldest chronicle while keeping newer chronicle & coarse
    est_full = w_full["estimated_tokens"]
    assert est_full > 30
    partial_hit = False
    for budget in range(est_full - 1, 10, -5):
        w_mid = svc.wake(mode="day", now=now_str, lazy_seal=False, token_budget=budget)
        if w_mid["truncated"] == ["summary:week:2026-W49", old_pid]:
            assert [c["prune_id"] for c in w_mid["chronicle"]] == [new_pid]
            assert "较早的重点年表条目一号" not in w_mid["static_text"]
            assert "较新的重点年表条目二号" in w_mid["static_text"]
            assert "近半年另有" not in w_mid["static_text"]
            partial_hit = True
            break
    assert partial_hit, "Expected an intermediate token_budget to prune only week + oldest chronicle item"
