"""Tests for summary prompt polish, sentence-boundary truncation, key_points caps, and recent-N-days rebuild."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rosemary import cli
from rosemary.config import RosemaryConfig
from rosemary.dashboard_service import _extract_closing_mood
from rosemary.errors import ValidationError
from rosemary.providers import OpenAICompatibleLLMProvider, RuleBasedLLMProvider
from rosemary.service import RosemaryService
from rosemary.summaries import (
    COARSE_DAY_MAX_CHARS,
    COARSE_WEEK_MAX_CHARS,
    FINE_TEXT_MAX_CHARS,
    MAX_SUMMARY_KEY_POINTS,
    SUMMARY_KEY_POINT_MAX_CHARS,
    _cap_text,
    _preserve_keep_longer_points,
    generate_day_summary,
    generate_week_summary,
    mark_recent_summaries_for_rebuild,
    seal_overdue_summaries,
)
from rosemary.time_utils import iso_week_key
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "summary_polish.db",
    llm_provider: Any = None,
    summary_llm_provider: Any = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
    )
    return RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm_provider,
        summary_llm_provider=summary_llm_provider,
    )


class _TaggedLLMProvider(RuleBasedLLMProvider):
    """Deterministic LLM stub tagging generated summaries and optionally returning verbose output."""

    def __init__(
        self,
        tag: str,
        *,
        extra_key_points: list[str] | None = None,
        custom_fine_text: str | None = None,
        custom_coarse_text: str | None = None,
    ) -> None:
        super().__init__()
        self.tag = tag
        self.extra_key_points = list(extra_key_points or [])
        self.custom_fine_text = custom_fine_text
        self.custom_coarse_text = custom_coarse_text
        self.call_order: list[tuple[str, str, str]] = []

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        self.call_order.append(("day", diary_date, track))
        base = super().summarize_day(
            entries_text,
            keep_longer_items=keep_longer_items,
            track=track,
            diary_date=diary_date,
        )
        return {
            "fine_text": self.custom_fine_text or f"[{self.tag}] {base['fine_text']}",
            "coarse_text": self.custom_coarse_text or f"[{self.tag}] {base['coarse_text']}",
            "key_points": [*base["key_points"], *self.extra_key_points],
        }

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        self.call_order.append(("week", week_key, track))
        base = super().summarize_week(
            daily_coarses,
            keep_longer_items=keep_longer_items,
            week_key=week_key,
            track=track,
        )
        return {
            "coarse_text": f"[{self.tag}] {base['coarse_text']}",
            "key_points": [*base["key_points"], *self.extra_key_points],
        }


# ---------------------------------------------------------------------------
# 1. Prompts: pronoun/perspective rule + tighter length & 3-5 key_points guidance
# ---------------------------------------------------------------------------


def test_summary_prompts_enforce_perspective_concise_limits_and_key_points() -> None:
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
                                    "fine_text": "婷和澄下午一起整理了记忆库。收尾心境：晚间很踏实。",
                                    "coarse_text": "婷和澄整理了记忆库。",
                                    "key_points": ["整理记忆库"],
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
            base_url="https://api.polish-summary.example/v1",
            api_key="k",
            model_name="summary-polish-model",
            client=http_client,
        )
        provider.summarize_day(
            "婷说今天想早点休息。",
            keep_longer_items=[],
            track="light",
            diary_date="2026-12-26",
        )
        provider.summarize_chunk(
            "婷和澄讨论了摘要格式。",
            keep_longer_items=[],
            diary_date="2026-12-26",
        )
        provider.reduce_day_summaries(
            [{"fine_text": "分段一。", "coarse_text": "分段一。", "key_points": []}],
            keep_longer_items=[],
            track="light",
            diary_date="2026-12-26",
        )
        provider.summarize_week(
            [{"date": "2026-12-20", "coarse_text": "周日整理了文档。", "key_points": []}],
            keep_longer_items=[],
            week_key="2026-W51",
            track="light",
        )

    assert len(captured_systems) == 4
    day_prompt, chunk_prompt, reduce_prompt, week_prompt = captured_systems

    for prompt in captured_systems:
        assert "直接沿用原文里的人名或称呼" in prompt
        assert "不要改写成“用户/AI/助手”" in prompt
        assert "不要擅自切换人称" in prompt
        assert "3–5" in prompt
        assert "30字" in prompt
        assert "keep_longer_items" in prompt

    for dp in (day_prompt, reduce_prompt):
        assert "320" in dp
        assert "140" in dp
        assert "收尾心境/未完话头" in dp
        assert "收尾心境：" in dp

    assert "350" in week_prompt
    assert "流水账" in week_prompt


# ---------------------------------------------------------------------------
# 2. Constants & natural sentence-boundary truncation (_cap_text & RuleBasedLLMProvider)
# ---------------------------------------------------------------------------


def test_cap_text_constants_sentence_boundaries_and_closing_mood() -> None:
    assert FINE_TEXT_MAX_CHARS == 320
    assert COARSE_DAY_MAX_CHARS == 140
    assert COARSE_WEEK_MAX_CHARS == 350
    assert MAX_SUMMARY_KEY_POINTS == 5
    assert SUMMARY_KEY_POINT_MAX_CHARS == 40

    # 1) Sentence-ending punctuation in [55%..100%] -> trims cleanly with NO trailing ellipsis
    s1 = "今天上午婷和澄把检索流程重新梳理了一遍，顺手把慢查询的缓存也一起整理好了。"
    s2 = "午后去院子里晒太阳，顺便定下了下周去买新咖啡豆和调整作息的小计划！"
    s3 = "傍晚又回看了一遍摘要模板，觉得句子自然收尾比生硬截断舒服很多？"
    s4 = "晚上还继续补充了一大段非常详细的随笔记录和明天的安排清单，专门用来超出字数限制以触发自然断句截断测试。"
    combined = s1 + s2 + s3 + s4
    assert len(combined) > COARSE_DAY_MAX_CHARS

    capped_day = _cap_text(combined, COARSE_DAY_MAX_CHARS)
    assert capped_day is not None
    assert len(capped_day) <= COARSE_DAY_MAX_CHARS
    assert capped_day == s1 + s2 + s3
    assert capped_day.endswith(("。", "！", "？"))
    assert not capped_day.endswith("…")

    # Also verify sentence-boundary truncation at 320 and 350 caps
    long_prose = (s1 + s2 + s3) * 5
    capped_320 = _cap_text(long_prose, FINE_TEXT_MAX_CHARS)
    capped_350 = _cap_text(long_prose, COARSE_WEEK_MAX_CHARS)
    assert capped_320 is not None and len(capped_320) <= FINE_TEXT_MAX_CHARS and capped_320.endswith(("。", "！", "？"))
    assert capped_350 is not None and len(capped_350) <= COARSE_WEEK_MAX_CHARS and capped_350.endswith(("。", "！", "？"))

    # 2) No sentence-ending punctuation in back half, but clause delimiter at >= 65% -> ends with '。'
    clause_text = "甲" * 100 + "，接下来继续补充了很长一段没有句号但有逗号分隔的扩展说明文字" * 2
    capped_clause = _cap_text(clause_text, COARSE_DAY_MAX_CHARS)
    assert capped_clause is not None
    assert len(capped_clause) <= COARSE_DAY_MAX_CHARS
    assert capped_clause.endswith("。")
    assert not capped_clause.endswith("…")

    # 3) Zero punctuation anywhere -> last resort ellipsis
    no_punct = "无标点连续字符" * 60
    capped_fallback = _cap_text(no_punct, COARSE_DAY_MAX_CHARS)
    assert capped_fallback is not None
    assert len(capped_fallback) == COARSE_DAY_MAX_CHARS
    assert capped_fallback.endswith("…")

    # 4) Closing mood tail preserved intact when body slightly overflows FINE_TEXT_MAX_CHARS
    long_body = ("今天发生了很多值得记住的小事，每件都认真聊完了。" * 14).strip()
    with_mood = f"{long_body}\n\n收尾心境：睡前聊得很安心，约定明天继续看书。"
    assert len(with_mood) > FINE_TEXT_MAX_CHARS

    capped_fine = _cap_text(with_mood, FINE_TEXT_MAX_CHARS)
    assert capped_fine is not None
    assert len(capped_fine) <= FINE_TEXT_MAX_CHARS
    assert _extract_closing_mood(capped_fine) == "睡前聊得很安心，约定明天继续看书。"

    # 5) RuleBasedLLMProvider aligns with 320 / 140 / 350 and sentence-boundary truncation
    rb = RuleBasedLLMProvider()
    long_diary = "\n".join(
        f"第{i}段：今天婷和澄一起散步、泡茶并整理了项目笔记，整个节奏很从容。"
        for i in range(1, 20)
    )
    rb_day = rb.summarize_day(long_diary, keep_longer_items=[], track="light", diary_date="2026-12-20")
    assert len(rb_day["fine_text"]) <= FINE_TEXT_MAX_CHARS
    assert len(rb_day["coarse_text"]) <= COARSE_DAY_MAX_CHARS
    assert not rb_day["fine_text"].endswith("…")

    rb_week = rb.summarize_week(
        [
            {"date": f"2026-12-1{i}", "coarse_text": f"周第{i}天完成了一段完整进展，并记录了关键结论。" * 3, "key_points": []}
            for i in range(1, 8)
        ],
        keep_longer_items=[],
        week_key="2026-W51",
        track="light",
    )
    assert len(rb_week["coarse_text"]) <= COARSE_WEEK_MAX_CHARS
    assert not rb_week["coarse_text"].endswith("…")


# ---------------------------------------------------------------------------
# 3. _preserve_keep_longer_points & end-to-end key_points capping
# ---------------------------------------------------------------------------


def test_preserve_keep_longer_points_caps_ordinary_and_preserves_all_anchors(tmp_path: Path) -> None:
    # A. 14 verbose ordinary AI points, 0 keep_longer -> capped to 5, each <= 40 chars
    fourteen_ordinary = [
        f"普通要点{i:02d}：这是一段故意写得很长很长超过四十个字的 AI 自动提炼要点说明用来验证长度裁切效果"
        for i in range(1, 15)
    ]
    capped_only_ordinary = _preserve_keep_longer_points(fourteen_ordinary, [])
    assert len(capped_only_ordinary) == MAX_SUMMARY_KEY_POINTS == 5
    assert all(len(p) <= SUMMARY_KEY_POINT_MAX_CHARS for p in capped_only_ordinary)

    # B. 2 keep_longer anchors + 14 ordinary (including 1 duplicate of an anchor) -> 2 anchors + 3 ordinary = 5
    anchors_2 = [
        "关键约定一：明年春天一起去京都鸭川边散步看樱花，顺便去那家老字号咖啡馆坐一下午",
        "关键约定二：每次发版前必须先做本地快照备份再推进",
    ]
    generated_with_dup = [
        anchors_2[1],
        *fourteen_ordinary,
    ]
    mixed = _preserve_keep_longer_points(generated_with_dup, anchors_2)
    assert len(mixed) == MAX_SUMMARY_KEY_POINTS == 5
    assert any("京都鸭川边散步看樱花" in kp for kp in mixed)
    assert any("每次发版前必须先做本地快照备份再推进" in kp for kp in mixed)
    # Ordinary items appended after anchors are strictly <= 40 chars
    assert all(len(kp) <= SUMMARY_KEY_POINT_MAX_CHARS for kp in mixed[2:])

    # C. 7 keep_longer anchors (> 5) + 10 ordinary -> ALL 7 anchors preserved, 0 ordinary added
    seven_anchors = [f"重要长期锚点第{i}条：请务必长期记住这件事的核心细节" for i in range(1, 8)]
    many_anchors_res = _preserve_keep_longer_points(fourteen_ordinary[:10], seven_anchors)
    assert len(many_anchors_res) == 7
    for i in range(1, 8):
        assert any(f"重要长期锚点第{i}条" in kp for kp in many_anchors_res)
    assert not any(kp.startswith("普通要点") for kp in many_anchors_res)

    # D. End-to-end generate_day_summary enforces cap even when LLM returns 14 points
    svc = _make_service(tmp_path, db_name="kp_cap.db")
    svc.ink(
        "diary",
        [
            {"content": "平时普通记录：今天天气不错。", "sensitivity": "light"},
            {"content": "长期纪念：买到了梦寐以求的蓝釉茶杯。", "sensitivity": "light", "keep_longer": True},
        ],
        occurred_start="2026-12-20T14:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    verbose_llm = _TaggedLLMProvider("v2", extra_key_points=fourteen_ordinary)
    res = generate_day_summary(
        svc.db,
        diary_date="2026-12-20",
        track="light",
        llm_provider=verbose_llm,
        now_str="2026-12-27T10:00:00+08:00",
        status="sealed",
    )
    assert len(res["key_points"]) == 5
    assert any("蓝釉茶杯" in kp for kp in res["key_points"])


# ---------------------------------------------------------------------------
# 4. mark_recent_summaries_for_rebuild + DerivationWorker.drain() + track isolation
# ---------------------------------------------------------------------------


def test_mark_recent_summaries_for_rebuild_worker_drain_isolation_and_dedup(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="rebuild_queue.db")
    now_str = "2026-12-27T10:00:00+08:00"  # Sunday of 2026-W52; cutoff(35) = 2026-11-22

    # 1) Old diary day outside 35-day window (2026-10-15, week 2026-W42)
    svc.ink(
        "diary",
        [{"content": "十月中旬的旧明区记录", "sensitivity": "light"}],
        occurred_start="2026-10-15T10:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    # 2) Recent completed week day (2026-12-10, week 2026-W50 ends 2026-12-13 < 2026-12-27)
    svc.ink(
        "diary",
        [
            {"content": "十二月十日明区散步记录", "sensitivity": "light"},
            {"content": "十二月十日暗区心事记录", "sensitivity": "dark"},
        ],
        occurred_start="2026-12-10T20:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    # 3) Current unfinished week past day (2026-12-25, week 2026-W52 ends 2026-12-27 == today)
    svc.ink(
        "diary",
        [{"content": "十二月二十五日圣诞节记录", "sensitivity": "light"}],
        occurred_start="2026-12-25T18:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    # 4) Today's diary entry (2026-12-27 -> must NOT be marked for past-day rebuild)
    svc.ink(
        "diary",
        [{"content": "今天刚写的日记", "sensitivity": "light"}],
        occurred_start="2026-12-27T09:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )

    old_llm = _TaggedLLMProvider("OLD_V1")
    for d in ("2026-10-15", "2026-12-10", "2026-12-25"):
        for tr in ("light", "full"):
            generate_day_summary(
                svc.db,
                diary_date=d,
                track=tr,
                llm_provider=old_llm,
                now_str="2026-12-26T23:00:00+08:00",
                status="sealed",
            )
    for wk in (iso_week_key("2026-10-15"), iso_week_key("2026-12-10")):
        for tr in ("light", "full"):
            generate_week_summary(
                svc.db,
                week_key=wk,
                track=tr,
                llm_provider=old_llm,
                now_str="2026-12-26T23:05:00+08:00",
                current_business_date="2026-12-27",
                auto_seal_days=False,
            )

    # Validation checks
    with pytest.raises(ValidationError):
        mark_recent_summaries_for_rebuild(svc.db, config=svc.config, days=0, now=now_str)
    with pytest.raises(ValidationError):
        mark_recent_summaries_for_rebuild(svc.db, config=svc.config, days=-3, now=now_str)
    with pytest.raises(ValidationError):
        mark_recent_summaries_for_rebuild(svc.db, config=svc.config, days=7, tracks=("invalid",), now=now_str)

    # Mark ONLY light track for past 35 days
    report = mark_recent_summaries_for_rebuild(
        svc.db,
        config=svc.config,
        days=35,
        tracks=("light",),
        now=now_str,
    )
    assert report == {
        "days": 35,
        "tracks": ["light"],
        "cutoff_date": "2026-11-22",
        "marked_days": 2,   # 2026-12-10, 2026-12-25
        "marked_weeks": 1,  # 2026-W50 (2026-W52 is unfinished; 2026-W42 is outside 35 days)
        "enqueued_jobs": 3,
    }

    # Verify DB statuses and track isolation
    with svc.db.read_conn() as conn:
        rows = {
            (r["granularity"], r["period_key"], r["track"]): r["status"]
            for r in conn.execute("SELECT granularity, period_key, track, status FROM summaries").fetchall()
        }
        jobs = conn.execute(
            "SELECT job_type, dedup_key, priority, status FROM jobs ORDER BY priority ASC, dedup_key ASC"
        ).fetchall()

    # Light track recent summaries marked dirty; older & full track untouched!
    assert rows[("day", "2026-12-10", "light")] == "dirty"
    assert rows[("day", "2026-12-25", "light")] == "dirty"
    assert rows[("week", "2026-W50", "light")] == "dirty"
    assert ("week", "2026-W52", "light") not in rows
    assert rows[("day", "2026-10-15", "light")] == "sealed"
    assert rows[("week", "2026-W42", "light")] == "sealed"

    # Full track completely untouched!
    assert rows[("day", "2026-12-10", "full")] == "sealed"
    assert rows[("day", "2026-12-25", "full")] == "sealed"
    assert rows[("week", "2026-W50", "full")] == "sealed"

    # Jobs use native DerivationWorker contract (refresh_summary, priority 5 day < priority 6 week)
    assert [(j["job_type"], j["dedup_key"], j["priority"], j["status"]) for j in jobs] == [
        ("refresh_summary", "refresh_summary:day:2026-12-10:light", 5, "pending"),
        ("refresh_summary", "refresh_summary:day:2026-12-25:light", 5, "pending"),
        ("refresh_summary", "refresh_summary:week:2026-W50:light", 6, "pending"),
    ]

    # Calling again while jobs are pending MUST NOT enqueue duplicate jobs
    report_dup = mark_recent_summaries_for_rebuild(
        svc.db,
        config=svc.config,
        days=35,
        tracks=("light",),
        now=now_str,
    )
    assert report_dup["enqueued_jobs"] == 0

    # Drain via DerivationWorker with NEW_V2 LLM -> day jobs run before week job and seal cleanly
    new_llm = _TaggedLLMProvider("NEW_V2")
    worker = DerivationWorker(svc, llm_provider=new_llm)
    results = worker.drain(now="2026-12-27T10:05:00+08:00")
    assert len(results) == 3
    assert all(r["status"] == "done" for r in results)
    # Priority ordering: both day jobs ran BEFORE the week job
    assert [c[0] for c in new_llm.call_order] == ["day", "day", "week"]

    with svc.db.read_conn() as conn:
        d10_light = conn.execute(
            "SELECT fine_text, status FROM summaries WHERE granularity='day' AND period_key='2026-12-10' AND track='light'"
        ).fetchone()
        w50_light = conn.execute(
            "SELECT coarse_text, status FROM summaries WHERE granularity='week' AND period_key='2026-W50' AND track='light'"
        ).fetchone()
        d10_full = conn.execute(
            "SELECT fine_text, status FROM summaries WHERE granularity='day' AND period_key='2026-12-10' AND track='full'"
        ).fetchone()
        old_d_light = conn.execute(
            "SELECT fine_text, status FROM summaries WHERE granularity='day' AND period_key='2026-10-15' AND track='light'"
        ).fetchone()

    assert d10_light["status"] == "sealed" and "[NEW_V2]" in d10_light["fine_text"]
    assert w50_light["status"] == "sealed" and "[NEW_V2]" in w50_light["coarse_text"]
    # Full track & older light day still carry OLD_V1 untouched!
    assert d10_full["status"] == "sealed" and "[OLD_V1]" in d10_full["fine_text"]
    assert old_d_light["status"] == "sealed" and "[OLD_V1]" in old_d_light["fine_text"]


# ---------------------------------------------------------------------------
# 5. seal_overdue_summaries(..., force_days=35) & CLI --force-days
# ---------------------------------------------------------------------------


def test_seal_overdue_summaries_force_days_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    svc = _make_service(tmp_path, db_name="force_seal.db")
    now_str = "2026-12-27T10:00:00+08:00"

    # Old day outside 35 days (2026-10-15) & recent day inside 35 days (2026-12-10)
    svc.ink(
        "diary",
        [{"content": "十月十五日旧日记内容", "sensitivity": "light"}],
        occurred_start="2026-10-15T12:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    svc.ink(
        "diary",
        [{"content": "十二月十日近期日记内容", "sensitivity": "light"}],
        occurred_start="2026-12-10T12:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )

    old_llm = _TaggedLLMProvider("V1_SEALED")
    for d in ("2026-10-15", "2026-12-10"):
        for tr in ("light", "full"):
            generate_day_summary(
                svc.db,
                diary_date=d,
                track=tr,
                llm_provider=old_llm,
                now_str="2026-12-26T22:00:00+08:00",
                status="sealed",
            )
    for wk in (iso_week_key("2026-10-15"), iso_week_key("2026-12-10")):
        for tr in ("light", "full"):
            generate_week_summary(
                svc.db,
                week_key=wk,
                track=tr,
                llm_provider=old_llm,
                now_str="2026-12-26T22:05:00+08:00",
                current_business_date="2026-12-27",
                auto_seal_days=False,
            )

    with pytest.raises(ValidationError):
        seal_overdue_summaries(svc.db, config=svc.config, force_days=0, now=now_str)

    # Without force_days: already-sealed 2026-12-10 and 2026-W50 are NOT regenerated
    v2_llm = _TaggedLLMProvider("V2_FORCED")
    noop_res = seal_overdue_summaries(svc.db, config=svc.config, llm_provider=v2_llm, now=now_str)
    assert ("2026-12-10", "light") not in noop_res["sealed_days"]
    assert ("2026-W50", "light") not in noop_res["sealed_weeks"]

    # With force_days=35: 2026-12-10 and 2026-W50 ARE regenerated; 2026-10-15 and 2026-W42 stay V1_SEALED
    forced_res = seal_overdue_summaries(
        svc.db,
        config=svc.config,
        llm_provider=v2_llm,
        now=now_str,
        force_days=35,
    )
    assert ("2026-12-10", "light") in forced_res["sealed_days"]
    assert ("2026-12-10", "full") in forced_res["sealed_days"]
    assert ("2026-W50", "light") in forced_res["sealed_weeks"]
    assert ("2026-W50", "full") in forced_res["sealed_weeks"]
    assert ("2026-10-15", "light") not in forced_res["sealed_days"]
    assert ("2026-W42", "light") not in forced_res["sealed_weeks"]

    with svc.db.read_conn() as conn:
        recent_d = conn.execute(
            "SELECT fine_text FROM summaries WHERE granularity='day' AND period_key='2026-12-10' AND track='light'"
        ).fetchone()
        recent_w = conn.execute(
            "SELECT coarse_text FROM summaries WHERE granularity='week' AND period_key='2026-W50' AND track='light'"
        ).fetchone()
        older_d = conn.execute(
            "SELECT fine_text FROM summaries WHERE granularity='day' AND period_key='2026-10-15' AND track='light'"
        ).fetchone()
        older_w = conn.execute(
            "SELECT coarse_text FROM summaries WHERE granularity='week' AND period_key='2026-W42' AND track='light'"
        ).fetchone()

    assert "[V2_FORCED]" in recent_d["fine_text"]
    assert "[V2_FORCED]" in recent_w["coarse_text"]
    assert "[V1_SEALED]" in older_d["fine_text"]
    assert "[V1_SEALED]" in older_w["coarse_text"]

    # CLI `rosemary seal-summaries --force-days 35` works end-to-end
    rc = cli.main(
        [
            "--db",
            str(svc.config.db_path),
            "seal-summaries",
            "--now",
            now_str,
            "--force-days",
            "35",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["current_business_date"] == "2026-12-27"
    assert ["2026-12-10", "light"] in cli_out["sealed_days"]
    assert ["2026-W50", "light"] in cli_out["sealed_weeks"]
    assert ["2026-10-15", "light"] not in cli_out["sealed_days"]


def test_week_summary_caps_key_points_and_requeues_bloated_recent_weeks(tmp_path: Path) -> None:
    """Weekly summaries must NOT dump all 7 days' ordinary key_points (>5); bloated recent weeks self-heal on startup."""
    svc = _make_service(tmp_path, db_name="week_kp_cap.db")
    # Seed 6 days in 2026-W50 (2026-12-07..12-12), each with 5 ordinary daily key_points (30 total)
    llm_verbose = _TaggedLLMProvider(
        "WK",
        extra_key_points=[f"每日要点_{i}" for i in range(1, 6)],
    )
    for day_offset in range(6):
        day_str = f"2026-12-{7 + day_offset:02d}"
        svc.ink(
            "diary",
            [{"content": f"{day_str} 普通日记内容记录。", "sensitivity": "light"}],
            occurred_start=f"{day_str}T14:00:00+08:00",
            enqueue_summary=False,
            enqueue_derive=False,
        )
        day_res = generate_day_summary(
            svc.db,
            diary_date=day_str,
            track="light",
            llm_provider=llm_verbose,
            now_str="2026-12-20T10:00:00+08:00",
            status="sealed",
        )
        assert len(day_res["key_points"]) == MAX_SUMMARY_KEY_POINTS

    wk_res = generate_week_summary(
        svc.db,
        week_key="2026-W50",
        track="light",
        llm_provider=llm_verbose,
        now_str="2026-12-20T10:00:00+08:00",
        current_business_date="2026-12-29",
        auto_seal_days=False,
    )
    assert wk_res["status"] == "sealed"
    assert len(wk_res["key_points"]) <= MAX_SUMMARY_KEY_POINTS

    # Simulate legacy bloated week summary (25 key_points) and verify startup self-healing requeues ONLY it
    bloated_kps = [f"旧版膨胀要点_{i}" for i in range(1, 26)]
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE summaries SET key_points_json = ? WHERE granularity='week' AND period_key='2026-W50' AND track='light'",
            (json.dumps(bloated_kps, ensure_ascii=False),),
        )

    worker = DerivationWorker(svc, llm_provider=llm_verbose)
    rq = worker.requeue_bloated_recent_week_summaries(older_than_days=35, now="2026-12-29T02:00:00+08:00")
    assert rq["requeued_weeks"] == 1

    worker.drain(now="2026-12-29T02:01:00+08:00")
    with svc.db.read_conn() as conn:
        fixed = conn.execute(
            "SELECT status, key_points_json FROM summaries WHERE granularity='week' AND period_key='2026-W50' AND track='light'"
        ).fetchone()
    assert fixed is not None
    assert fixed["status"] == "sealed"
    assert len(json.loads(fixed["key_points_json"])) <= MAX_SUMMARY_KEY_POINTS

    # Subsequent startup run is a no-op
    rq2 = worker.requeue_bloated_recent_week_summaries(older_than_days=35, now="2026-12-29T02:02:00+08:00")
    assert rq2["requeued_weeks"] == 0

