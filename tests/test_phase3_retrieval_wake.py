"""Phase 3 unit tests: Chinese hybrid recall, DerivationWorker, natural-week summaries, wake & backup monitor."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from rosemary.config import RosemaryConfig
from rosemary.db import Database
from rosemary.providers import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMProvider,
    RuleBasedLLMProvider,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from rosemary.service import RosemaryService
from rosemary.summaries import (
    COARSE_DAY_MAX_CHARS,
    COARSE_WEEK_MAX_CHARS,
    FINE_TEXT_MAX_CHARS,
    compute_wake_windows,
    generate_day_summary,
    generate_week_summary,
    iso_week_dates,
)
from rosemary.time_utils import format_absolute_date, iso_week_key, monday_of
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker


# ---------------------------------------------------------------------------
# Test doubles (providers)
# ---------------------------------------------------------------------------


class FakeEmbedProvider:
    """Deterministic fake embedding provider mapping keywords to orthogonal basis axes."""

    def __init__(self, model_name: str = "embed-v1", *, fail: bool = False) -> None:
        self.model_name = model_name
        self.fail = fail
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("Embedding endpoint offline")
        vectors: list[list[float]] = []
        for text in texts:
            v = [
                1.0 if any(k in text for k in ("咖啡", "拿铁", "拉花", "coffee")) else 0.0,
                1.0 if any(k in text for k in ("海边", "夕阳", "海浪", "beach")) else 0.0,
                1.0 if any(k in text for k in ("代码", "架构", "SQLite", "python")) else 0.0,
                0.1,  # tiny non-zero baseline
            ]
            vectors.append(v)
        return vectors


class SpyLLMProvider(RuleBasedLLMProvider):
    """Spy LLM provider recording every method invocation for strict behavior assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.split_calls: list[tuple[str, str]] = []
        self.day_calls: list[dict[str, Any]] = []
        self.chunk_calls: list[dict[str, Any]] = []
        self.reduce_calls: list[dict[str, Any]] = []
        self.week_calls: list[dict[str, Any]] = []
        self.drop_key_points: bool = False
        self.overlong_output: bool = False

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        self.split_calls.append((content, context_hint))
        if "||" in content:
            return [p.strip() for p in content.split("||") if p.strip()]
        return [f"[derived] {content}"]

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        self.day_calls.append(
            {
                "entries_text": entries_text,
                "keep_longer_items": list(keep_longer_items),
                "track": track,
                "diary_date": diary_date,
            }
        )
        res = super().summarize_day(
            entries_text,
            keep_longer_items=keep_longer_items,
            track=track,
            diary_date=diary_date,
        )
        if self.drop_key_points:
            res["key_points"] = []
        if self.overlong_output:
            res["fine_text"] = "细" * 700
            res["coarse_text"] = "粗" * 300
        return res

    def summarize_chunk(
        self,
        chunk_text: str,
        *,
        keep_longer_items: list[str],
        diary_date: str,
    ) -> dict[str, Any]:
        self.chunk_calls.append(
            {
                "len": len(chunk_text),
                "keep_longer_items": list(keep_longer_items),
                "diary_date": diary_date,
            }
        )
        return super().summarize_chunk(
            chunk_text,
            keep_longer_items=keep_longer_items,
            diary_date=diary_date,
        )

    def reduce_day_summaries(
        self,
        chunk_summaries: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        self.reduce_calls.append(
            {
                "num_chunks": len(chunk_summaries),
                "keep_longer_items": list(keep_longer_items),
                "track": track,
                "diary_date": diary_date,
            }
        )
        return super().reduce_day_summaries(
            chunk_summaries,
            keep_longer_items=keep_longer_items,
            track=track,
            diary_date=diary_date,
        )

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        self.week_calls.append(
            {
                "daily_coarses": list(daily_coarses),
                "keep_longer_items": list(keep_longer_items),
                "week_key": week_key,
                "track": track,
            }
        )
        res = super().summarize_week(
            daily_coarses,
            keep_longer_items=keep_longer_items,
            week_key=week_key,
            track=track,
        )
        if self.drop_key_points:
            res["key_points"] = []
        if self.overlong_output:
            res["coarse_text"] = "周" * 700
        return res


def _make_service(
    tmp_path: Path,
    *,
    llm_provider: Any = None,
    embed_provider: Any = None,
    backup_monitor_enabled: bool = False,
    backup_alert_hours: int = 48,
    wake_include_conflicts: bool = False,
    isolated_tokenizer: bool = False,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        backup_monitor_enabled=backup_monitor_enabled,
        backup_alert_hours=backup_alert_hours,
        wake_include_conflicts=wake_include_conflicts,
    )
    return RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=isolated_tokenizer),
        llm_provider=llm_provider,
        embed_provider=embed_provider,
    )


# ---------------------------------------------------------------------------
# 1. Config backup fields, singular AUTH_TOKEN fallback & system_meta backup status
# ---------------------------------------------------------------------------


def test_config_backup_fields_and_singular_auth_token_fallback() -> None:
    cfg = RosemaryConfig.from_env(
        environ={
            "AUTH_TOKEN": "single-token-xyz",
            "ROSEMARY_BACKUP_MONITOR_ENABLED": "true",
            "BACKUP_ALERT_HOURS": "72",
            "BACKUP_ENDPOINT_ENABLED": "1",
            "ROSEMARY_BACKUP_TOKEN": "bkp-secret-token-0123456789abcdef",
        }
    )
    assert cfg.auth_tokens == ["single-token-xyz"]
    assert cfg.backup_monitor_enabled is True
    assert cfg.backup_alert_hours == 72
    assert cfg.backup_endpoint_enabled is True
    assert cfg.backup_token == "bkp-secret-token-0123456789abcdef"

    # Plural AUTH_TOKENS takes priority over singular AUTH_TOKEN
    cfg2 = RosemaryConfig.from_env(
        environ={
            "ROSEMARY_AUTH_TOKENS": "tok1, tok2",
            "ROSEMARY_AUTH_TOKEN": "tok-fallback",
        }
    )
    assert cfg2.auth_tokens == ["tok1", "tok2"]


def test_backup_monitor_metadata_and_48h_alert(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, backup_monitor_enabled=True, backup_alert_hours=48)

    # Never backed up -> overdue warning
    st0 = svc.get_backup_status(now="2026-12-09T10:00:00+08:00")
    assert st0["overdue"] is True
    assert st0["last_backup_at"] is None
    assert st0["warning"] == "⚠ 已连续 2 天未成功备份，请检查"

    # Record backup -> healthy within 48h
    rec = svc.record_backup_success(now="2026-12-09T10:00:00+08:00")
    assert rec["last_backup_at"] == "2026-12-09T10:00:00+08:00"

    st_ok = svc.get_backup_status(now="2026-12-11T09:59:00+08:00")
    assert st_ok["overdue"] is False
    assert st_ok["warning"] is None

    # > 48h (75 hours = 3 days) -> overdue warning with exact day count
    st_overdue = svc.get_backup_status(now="2026-12-12T13:00:00+08:00")
    assert st_overdue["overdue"] is True
    assert st_overdue["warning"] == "⚠ 已连续 3 天未成功备份，请检查"

    # Disabled monitor -> never warns
    svc_off = _make_service(tmp_path / "off", backup_monitor_enabled=False)
    st_off = svc_off.get_backup_status(now="2026-12-12T13:00:00+08:00")
    assert st_off["overdue"] is False
    assert st_off["warning"] is None


# ---------------------------------------------------------------------------
# 2. Vector helpers & OpenAI-compatible HTTP providers (provider-agnostic)
# ---------------------------------------------------------------------------


def test_vector_pack_unpack_cosine_and_openai_http_providers() -> None:
    vec = [1.0, 2.5, -0.75, 0.0]
    packed = pack_vector(vec)
    assert len(packed) == 16
    unpacked = unpack_vector(packed, expected_dim=4)
    assert pytest.approx(unpacked, rel=1e-6) == tuple(vec)
    assert pytest.approx(cosine_similarity(vec, vec), rel=1e-6) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0

    # Mock OpenAI-compatible HTTP server with arbitrary non-'sk-' key
    seen_requests: list[tuple[str, dict[str, Any], str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body, request.headers.get("authorization")))
        if str(request.url).endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '```json\n{"parts": ["事件A", "事件B"]}\n```'
                            }
                        }
                    ]
                },
            )
        if str(request.url).endswith("/embeddings"):
            inputs = body["input"]
            # Deliberately return reversed index order to verify sorting!
            data = [
                {"index": idx, "embedding": [float(idx + 1), 0.5]}
                for idx in reversed(range(len(inputs)))
            ]
            return httpx.Response(200, json={"data": data})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        llm = OpenAICompatibleLLMProvider(
            base_url="https://api.custom-vendor.example/v1/",
            api_key="vendor_non_sk_key_123",
            model_name="deepseek-chat",
            client=client,
        )
        parts = llm.split_segment("原话内容", context_hint="diary:2026-12-09")
        assert parts == ["事件A", "事件B"]

        emb = OpenAICompatibleEmbeddingProvider(
            base_url="https://ollama.local/v1",
            api_key="local-arbitrary-token",
            model_name="bge-m3",
            batch_size=2,
            client=client,
        )
        vecs = emb.embed_texts(["t1", "t2", "t3"])
        assert vecs == [[1.0, 0.5], [2.0, 0.5], [1.0, 0.5]]

    # 1 LLM request + 2 batched embedding requests (batch_size=2 for 3 texts)
    assert len(seen_requests) == 3
    assert seen_requests[0][0] == "https://api.custom-vendor.example/v1/chat/completions"
    assert seen_requests[0][2] == "Bearer vendor_non_sk_key_123"
    assert seen_requests[1][0] == "https://ollama.local/v1/embeddings"
    assert len(seen_requests[1][1]["input"]) == 2
    assert len(seen_requests[2][1]["input"]) == 1


# ---------------------------------------------------------------------------
# 3. Natural-week ladder formula across ALL 7 weekdays (Mon..Sun) + year boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "business_date",
    [
        date(2026, 12, 14),  # Mon -> coarse=4
        date(2026, 12, 15),  # Tue -> coarse=5
        date(2026, 12, 16),  # Wed -> coarse=6
        date(2026, 12, 17),  # Thu -> coarse=7
        date(2026, 12, 18),  # Fri -> coarse=8
        date(2026, 12, 19),  # Sat -> coarse=9
        date(2026, 12, 20),  # Sun -> coarse=10
        date(2027, 1, 1),    # ISO year boundary (Fri)
    ],
)
def test_natural_week_ladder_zero_overlap_zero_gap_all_weekdays(business_date: date) -> None:
    win = compute_wake_windows(business_date)

    expected_w_cut = monday_of(business_date - timedelta(days=7))
    assert win.today == business_date
    assert win.w_cut == expected_w_cut
    assert win.w_cut.weekday() == 0  # Monday

    # Fine days: always exactly 3 ascending days [D-3, D-2, D-1]
    assert len(win.fine_days) == 3
    assert win.fine_days == (
        business_date - timedelta(days=3),
        business_date - timedelta(days=2),
        business_date - timedelta(days=1),
    )

    # Coarse days: strictly 4..10 ascending days [W_cut .. D-4]
    assert 4 <= len(win.coarse_days) <= 10
    assert win.coarse_days[0] == expected_w_cut
    assert win.coarse_days[-1] == business_date - timedelta(days=4)

    # Weeks: 3 full ISO natural weeks (Mon..Sun) = 21 days strictly before W_cut
    assert len(win.weeks) == 3
    week_dates: list[date] = []
    for w in win.weeks:
        assert len(w.days) == 7
        assert w.start_date.weekday() == 0
        assert w.end_date.weekday() == 6
        assert w.week_key == iso_week_key(w.start_date)
        assert w.days == iso_week_dates(w.week_key)
        week_dates.extend(w.days)
    assert len(week_dates) == 21
    assert week_dates[-1] == expected_w_cut - timedelta(days=1)

    # Exact union [W_cut - 21 .. D] with 0 duplicates and 0 gaps
    covered = win.all_covered_dates()
    start_bound = expected_w_cut - timedelta(days=21)
    expected_span = (business_date - start_bound).days + 1
    expected_all = [start_bound + timedelta(days=i) for i in range(expected_span)]
    assert covered == expected_all
    assert len(covered) == len(set(covered))


# ---------------------------------------------------------------------------
# 4. Dual-track summaries, keep_longer, >10k Map-Reduce & Week SQL Spy
# ---------------------------------------------------------------------------


def test_dual_track_summaries_keep_longer_caps_and_week_never_reads_raw(tmp_path: Path) -> None:
    spy_llm = SpyLLMProvider()
    svc = _make_service(tmp_path, llm_provider=spy_llm)

    # Populate 2 days in ISO week 2026-W48 (Mon 2026-11-23 .. Sun 2026-11-29)
    svc.ink(
        "diary",
        [
            {"content": "一起去了植物园散步，拍了银杏叶", "sensitivity": "light"},
            {
                "content": "我们正式约定明年春天去京都看樱花",
                "sensitivity": "light",
                "keep_longer": True,
            },
            {"content": "晚上在私密卧室里聊了很深的暗区心事", "sensitivity": "dark"},
        ],
        occurred_start="2026-11-24T20:00:00+08:00",
    )
    svc.ink(
        "diary",
        [
            {"content": "纯暗区独处记录，不应出现在明区摘要", "sensitivity": "dark"},
        ],
        occurred_start="2026-11-25T22:00:00+08:00",
    )

    # Even if LLM drops key_points and returns overlong strings, summaries.py MUST preserve keep_longer & enforce caps.
    spy_llm.drop_key_points = True
    spy_llm.overlong_output = True

    day1_light = generate_day_summary(svc.db, diary_date="2026-11-24", track="light", llm_provider=spy_llm)
    day1_full = generate_day_summary(svc.db, diary_date="2026-11-24", track="full", llm_provider=spy_llm)
    day2_light = generate_day_summary(svc.db, diary_date="2026-11-25", track="light", llm_provider=spy_llm)
    day2_full = generate_day_summary(svc.db, diary_date="2026-11-25", track="full", llm_provider=spy_llm)

    # Length caps enforced
    assert len(day1_light["fine_text"]) <= FINE_TEXT_MAX_CHARS
    assert len(day1_light["coarse_text"]) <= COARSE_DAY_MAX_CHARS
    # keep_longer anchor guaranteed preserved
    assert any("京都看樱花" in kp for kp in day1_light["key_points"])
    # Light track excludes dark content; full track includes dark content
    assert "暗区心事" not in spy_llm.day_calls[0]["entries_text"]
    assert "暗区心事" in spy_llm.day_calls[1]["entries_text"]
    # Pure dark day has zero-trace light summary
    assert day2_light["entry_count"] == 0
    assert day2_light["fine_text"] is None
    assert day2_light["coarse_text"] is None
    assert day2_light["status"] == "sealed"
    assert day2_full["entry_count"] == 1

    # Seal remaining empty days of 2026-W48 so all 7 days are sealed before week rollup spy
    for d in iso_week_dates("2026-W48"):
        if d.isoformat() not in ("2026-11-24", "2026-11-25"):
            generate_day_summary(svc.db, diary_date=d, track="light", llm_provider=spy_llm)

    # SQL Spy: intercept every SQL statement executed during generate_week_summary
    executed_sql: list[str] = []
    orig_open = svc.db._open_connection

    def traced_open(*, read_only: bool = False) -> sqlite3.Connection:
        conn = orig_open(read_only=read_only)
        conn.set_trace_callback(executed_sql.append)
        return conn

    svc.db._open_connection = traced_open  # type: ignore[method-assign]
    try:
        week_light = generate_week_summary(
            svc.db,
            week_key="2026-W48",
            track="light",
            llm_provider=spy_llm,
            auto_seal_days=True,
        )
    finally:
        svc.db._open_connection = orig_open  # type: ignore[method-assign]

    assert week_light["status"] == "sealed"
    assert len(week_light["coarse_text"]) <= COARSE_WEEK_MAX_CHARS
    assert any("京都看樱花" in kp for kp in week_light["key_points"])

    # CRITICAL INVARIANT: Week summary NEVER queried raw `entries` or `parts`!
    for sql in executed_sql:
        low = sql.lower()
        assert "from entries" not in low, f"Week summary illegally read entries: {sql}"
        assert "join entries" not in low, f"Week summary illegally joined entries: {sql}"
        assert "from parts" not in low, f"Week summary illegally read parts: {sql}"
        assert "join parts" not in low, f"Week summary illegally joined parts: {sql}"


def test_oversized_single_day_triggers_map_reduce(tmp_path: Path) -> None:
    spy_llm = SpyLLMProvider()
    svc = _make_service(tmp_path, llm_provider=spy_llm)

    # Write > 10,000 chars into a single diary day
    for i in range(6):
        svc.ink(
            "diary",
            [
                {
                    "content": f"第{i + 1}段长聊记录：" + ("今天聊了很多关于生活和未来的细节。" * 120),
                    "sensitivity": "light",
                    "keep_longer": i == 2,
                }
            ],
            occurred_start=f"2026-12-01T1{i}:00:00+08:00",
        )

    res = generate_day_summary(svc.db, diary_date="2026-12-01", track="light", llm_provider=spy_llm)
    assert res["used_map_reduce"] is True
    assert len(spy_llm.day_calls) == 0
    assert len(spy_llm.chunk_calls) >= 2
    assert len(spy_llm.reduce_calls) == 1
    assert len(res["fine_text"]) <= FINE_TEXT_MAX_CHARS
    assert len(res["coarse_text"]) <= COARSE_DAY_MAX_CHARS
    assert any("第3段长聊记录" in kp for kp in res["key_points"])


# ---------------------------------------------------------------------------
# 5. Zero-window wake(day) after light -> dark (with & without remaining light)
# ---------------------------------------------------------------------------


def test_zero_window_wake_day_after_light_to_dark(tmp_path: Path) -> None:
    llm = RuleBasedLLMProvider()
    svc = _make_service(tmp_path, llm_provider=llm)

    # Day A (2026-12-08): 2 light entries, one will be upgraded to dark -> remaining light fallback
    a1 = svc.ink(
        "diary",
        [{"content": "明区保留内容：中午一起吃了番茄牛腩面", "sensitivity": "light"}],
        occurred_start="2026-12-08T12:00:00+08:00",
    )
    a2 = svc.ink(
        "diary",
        [{"content": "即将升暗的敏感秘密内容XYZ", "sensitivity": "light"}],
        occurred_start="2026-12-08T21:00:00+08:00",
    )
    # Day B (2026-12-07): 1 light entry, will be upgraded to dark -> zero remaining light -> zero trace
    b1 = svc.ink(
        "diary",
        [{"content": "独苗明区内容将全部变暗ABC", "sensitivity": "light"}],
        occurred_start="2026-12-07T20:00:00+08:00",
    )

    # Seal both days on light track
    generate_day_summary(svc.db, diary_date="2026-12-08", track="light", llm_provider=llm)
    generate_day_summary(svc.db, diary_date="2026-12-07", track="light", llm_provider=llm)

    # Upgrade a2 and b1 from light -> dark
    svc.mend("set_sensitivity", entry_id=a2["entry_id"], sensitivity="dark")
    svc.mend("set_sensitivity", entry_id=b1["entry_id"], sensitivity="dark")

    # Immediately call wake(day, lazy_seal=False) during recomputation gap
    w = svc.wake(mode="day", now="2026-12-09T10:00:00+08:00", lazy_seal=False)
    full_text = w["rendered_text"]

    # Zero stale summary & zero dark leakage
    assert "敏感秘密内容XYZ" not in full_text
    assert "全部变暗ABC" not in full_text

    # Day A has remaining light entry -> emitted via minimal safe fallback snippet in dynamic section
    assert "番茄牛腩面" in w["dynamic_text"]
    assert "2026-12-08" not in w["static_text"]  # dirty day never shown as sealed static

    # Day B has ZERO remaining light -> ZERO date stamp & ZERO trace anywhere in wake(day)!
    assert "2026-12-07" not in full_text
    assert a1["entry_id"] in {fb["entry_id"] for fb in w["fallback_snippets"]}


# ---------------------------------------------------------------------------
# 6. Prompt Cache layout, code mode clean load, token_budget pruning & alert isolation
# ---------------------------------------------------------------------------


def test_wake_prompt_cache_static_layout_and_light_alert_isolation(tmp_path: Path) -> None:
    llm = RuleBasedLLMProvider()
    svc = _make_service(
        tmp_path,
        llm_provider=llm,
        backup_monitor_enabled=True,
        backup_alert_hours=48,
        wake_include_conflicts=True,
    )

    # Seed boot docs
    svc.ink("boot", [{"content": "用户昵称：婷", "sensitivity": "light"}], target_id="boot:profile")
    svc.ink("boot", [{"content": "暗区亲密边界偏好", "sensitivity": "dark"}], target_id="boot:intimate")

    # Seed past diary days across weeks/coarse/fine relative to D = 2026-12-16 (Wed)
    # W_cut = 2026-12-07 (Mon); weeks: W47 (Nov 16..22), W48 (Nov 23..29), W49 (Nov 30..Dec 6)
    # coarse: Dec 7..12; fine: Dec 13..15; today: Dec 16
    svc.ink("diary", [{"content": "十一月第三周整理书房", "sensitivity": "light"}], occurred_start="2026-11-18T10:00:00+08:00")
    svc.ink("diary", [{"content": "十二月八日去买咖啡豆", "sensitivity": "light"}], occurred_start="2026-12-08T10:00:00+08:00")
    svc.ink("diary", [{"content": "十二月十四日看了一场雪", "sensitivity": "light"}], occurred_start="2026-12-14T15:00:00+08:00")
    dark_fail = svc.ink("diary", [{"content": "暗区条目派生失败测试", "sensitivity": "dark"}], occurred_start="2026-12-16T08:00:00+08:00")
    dark_trash = svc.ink("diary", [{"content": "暗区条目放进回收站", "sensitivity": "dark"}], occurred_start="2026-12-16T08:30:00+08:00")

    # Mark dark entry as failed derivation + insert dark pending conflict + soft-delete dark_trash
    with svc.db.write_tx() as conn:
        conn.execute(
            "UPDATE entries SET derivation_status = 'failed', derivation_error = 'boom' WHERE id = ?",
            (dark_fail["entry_id"],),
        )
        dark_part_id = dark_fail["part_ids"][0]
        conn.execute(
            """
            INSERT INTO conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at)
            VALUES ('c_dark', ?, ?, 'dark conflict', 'dark', 'pending', '2026-12-16T09:00:00+08:00')
            """,
            (dark_part_id, dark_part_id),
        )
    svc.mend("soft_delete", entry_id=dark_trash["entry_id"], reason="cleanup", include_dark=True, now="2026-12-16T09:00:00+08:00")

    # Wake in day (lazy_seal=True seals overdue past days & weeks automatically)
    now_str = "2026-12-16T10:30:00+08:00"
    w_light = svc.wake(mode="day", now=now_str, lazy_seal=True)

    # Static vs dynamic separation
    assert "\n---动态区---\n" in w_light["rendered_text"]
    assert now_str not in w_light["static_text"]
    assert now_str in w_light["dynamic_text"]

    # Static text uses absolute dates YYYY-MM-DD (Dow) and ZERO relative time expressions
    assert format_absolute_date("2026-12-14") in w_light["static_text"]
    assert format_absolute_date("2026-12-08") in w_light["static_text"]
    for forbidden_relative in ("今天", "昨天", "前天", "天前", "小时前", "本周", "上周", "today", "yesterday", "days ago"):
        assert forbidden_relative not in w_light["static_text"], f"Relative word leaked into static_text: {forbidden_relative}"

    # Zero dark leakage in day boot docs, summaries, or alert counts
    assert "暗区亲密边界偏好" not in w_light["rendered_text"]
    assert w_light["alerts"]["derivation_failed_count"] == 0
    assert w_light["alerts"]["conflict_count"] == 0
    assert w_light["alerts"]["trash"]["count"] == 0
    # Backup 48h overdue warning IS shown
    assert "⚠ 已连续 2 天未成功备份，请检查" in w_light["dynamic_text"]

    # Recording backup clears the warning
    svc.record_backup_success(now="2026-12-16T10:00:00+08:00")
    w_light_ok = svc.wake(mode="day", now=now_str, lazy_seal=False)
    assert "未成功备份" not in w_light_ok["dynamic_text"]

    # Wake in night sees dark boot doc & all dark alerts
    w_dark = svc.wake(mode="night", now=now_str, lazy_seal=True)
    assert "暗区亲密边界偏好" in w_dark["static_text"]
    assert w_dark["alerts"]["derivation_failed_count"] == 1
    assert w_dark["alerts"]["conflict_count"] == 1
    assert w_dark["alerts"]["trash"]["count"] == 1


def test_wake_code_mode_clean_load_and_deterministic_token_budget_pruning(tmp_path: Path) -> None:
    llm = RuleBasedLLMProvider()
    svc = _make_service(tmp_path, llm_provider=llm)

    # Boot docs
    svc.ink("boot", [{"content": "通用聊天资料", "sensitivity": "light"}], target_id="boot:profile")
    svc.ink("boot", [{"content": "相处规矩：直接说人话", "sensitivity": "light"}], target_id="boot:rules")
    svc.ink("boot", [{"content": "Python 3.14 严格类型标注与单测规矩", "sensitivity": "light"}], target_id="boot:code_rules")
    svc.ink("boot", [{"content": "暗区私密底色", "sensitivity": "dark"}], target_id="boot:intimate")

    # Topics: active light, archived light, active dark-only
    svc.ink(
        "topic",
        [{"content": "Rosemary Phase 3 检索与唤醒开发", "sensitivity": "light"}],
        target_id="topic:rosemary",
        summary_hint="本地 SQLite MCP 记忆库",
    )
    svc.ink(
        "topic",
        [{"content": "已完成的老项目笔记", "sensitivity": "light"}],
        target_id="topic:legacy",
        summary_hint="已结项旧项目",
    )
    svc.mend("set_doc_status", doc_id="topic:legacy", status="archived")
    svc.ink(
        "topic",
        [{"content": "暗区私密专题笔记", "sensitivity": "dark"}],
        target_id="topic:secret_dark",
        summary_hint="不应在 code 模式暴露",
    )

    # Diary entries across 3 weeks + coarse days relative to D = 2026-12-16
    for dt_str, text in [
        ("2026-11-18T10:00:00+08:00", "第一周（W47）做了很长的旅行规划与采购清单" + "细节" * 40),
        ("2026-11-25T10:00:00+08:00", "第二周（W48）和朋友聚餐讨论摄影器材" + "细节" * 40),
        ("2026-12-02T10:00:00+08:00", "第三周（W49）完成年度总结与体检复查" + "细节" * 40),
        ("2026-12-07T10:00:00+08:00", "粗日一（Dec07）整理了书架并买新台灯" + "细节" * 30),
        ("2026-12-09T10:00:00+08:00", "粗日二（Dec09）去公园慢跑五公里" + "细节" * 30),
        ("2026-12-14T10:00:00+08:00", "细日（Dec14）写完核心单元测试"),
    ]:
        svc.ink("diary", [{"content": text, "sensitivity": "light"}], occurred_start=dt_str)

    # Bookmarks & postcards across channels and sensitivities
    with svc.db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO bookmarks (id, title, kind, scope, anchor_date, sensitivity, updated_at)
            VALUES
                ('bm_global', '感冒恢复中', 'since', 'global', '2026-12-14', 'light', '2026-12-16T09:00:00+08:00'),
                ('bm_talk', '纯聊天书签', 'ongoing', 'talk', NULL, 'light', '2026-12-16T09:00:00+08:00'),
                ('bm_dark', '暗区书签绝不泄露', 'since', 'global', '2026-12-10', 'dark', '2026-12-16T09:00:00+08:00')
            """
        )
        conn.execute(
            """
            INSERT INTO postcards (id, channel, content, sensitivity, created_at)
            VALUES
                ('pc_code_1', 'code', '代码频道交接：记得跑完整 pytest', 'light', '2026-12-16T08:00:00+08:00'),
                ('pc_talk_1', 'talk', '较旧明信片1：下午记得取快递' || '补充内容', 'light', '2026-12-16T07:00:00+08:00'),
                ('pc_talk_2', 'talk', '较新明信片2：晚饭想吃寿喜烧', 'light', '2026-12-16T09:00:00+08:00'),
                ('pc_night_dark', 'talk', '暗区明信片绝不出现在明区裁剪表', 'dark', '2026-12-16T07:30:00+08:00')
            """
        )

    now_str = "2026-12-16T10:00:00+08:00"

    # A. code mode clean loading (loads boot:profile + boot:rules + boot:code_rules, NEVER boot:intimate)
    w_code = svc.wake(mode="code", now=now_str, lazy_seal=True)
    assert w_code["windows"] is None
    assert "Python 3.14 严格类型标注" in w_code["static_text"]
    assert "通用聊天资料" in w_code["static_text"]
    assert "相处规矩：直接说人话" in w_code["static_text"]
    assert "暗区私密底色" not in w_code["rendered_text"]
    # Active light code topic present; archived & dark-only topics excluded
    topic_slugs = [t["slug"] for t in w_code["topics"]]
    assert topic_slugs == ["topic:rosemary"]
    assert "topic:legacy" not in w_code["rendered_text"]
    assert "topic:secret_dark" not in w_code["rendered_text"]
    # No monthly diary timeline in code mode
    assert "旅行规划" not in w_code["rendered_text"]
    assert "写完核心单元测试" not in w_code["rendered_text"]
    # Code postcards & light global bookmark present; talk/dark excluded
    assert "记得跑完整 pytest" in w_code["dynamic_text"]
    assert "感冒恢复中" in w_code["dynamic_text"]
    assert "纯聊天书签" not in w_code["rendered_text"]
    assert "暗区书签" not in w_code["rendered_text"]
    assert "较旧明信片1" not in w_code["rendered_text"]

    # B. Deterministic token_budget pruning in day mode
    # First wake without budget to seal all weeks & coarse/fine days
    w_full = svc.wake(mode="day", now=now_str, lazy_seal=True)
    assert len(w_full["week_summaries"]) == 3
    assert len(w_full["coarse_day_summaries"]) == 2
    assert len(w_full["postcards"]) == 2
    assert w_full["truncated"] == []

    # Tight budget forcing pruning through all weeks -> coarse days -> older postcards
    w_pruned = svc.wake(mode="day", now=now_str, lazy_seal=False, token_budget=10)
    expected_prefix = [
        "summary:week:2026-W47",
        "summary:week:2026-W48",
        "summary:week:2026-W49",
        "summary:day_coarse:2026-12-07",
        "summary:day_coarse:2026-12-09",
        "postcard:pc_talk_1",
        "postcard:pc_talk_2",
    ]
    assert w_pruned["truncated"] == expected_prefix
    assert "已裁剪 (truncated)" in w_pruned["dynamic_text"]
    # Dark postcard ID MUST NEVER appear in truncated list!
    assert "pc_night_dark" not in w_pruned["truncated"]
    assert "pc_night_dark" not in w_pruned["rendered_text"]


# ---------------------------------------------------------------------------
# 7. DerivationWorker: priority, backoff/exhaustion, verbatim bypass & stale write guard
# ---------------------------------------------------------------------------


def test_worker_priority_verbatim_bypass_and_backoff_failure(tmp_path: Path) -> None:
    spy_llm = SpyLLMProvider()
    embed = FakeEmbedProvider("embed-v1")
    svc = _make_service(tmp_path, llm_provider=spy_llm, embed_provider=embed)

    # Enqueue low-priority (10) entry first, then high-priority (1) entry later
    low = svc.ink(
        "topic",
        [{"content": "低优迁移长文第一段||低优迁移长文第二段", "sensitivity": "light"}],
        target_id="topic:mig",
        job_priority=10,
        server_received_at="2026-12-09T10:00:00+08:00",
    )
    high = svc.ink(
        "topic",
        [
            {"content": "关键原话必须一字不改", "sensitivity": "light", "verbatim": True, "keep_longer": True},
            {"content": "普通段落一||普通段落二", "sensitivity": "dark", "playful": True},
        ],
        target_id="topic:live",
        job_priority=1,
        server_received_at="2026-12-09T10:01:00+08:00",
    )

    worker = DerivationWorker(svc, llm_provider=spy_llm, embed_provider=embed, base_backoff_seconds=10.0)

    # First run_once MUST pick priority=1 before priority=10!
    first_res = worker.run_once(now="2026-12-09T10:02:00+08:00")
    assert first_res is not None
    assert first_res["priority"] == 1
    assert first_res["status"] == "done"
    assert first_res["outcome"]["entry_id"] == high["entry_id"]

    # Verbatim segment bypassed LLM completely; only non-verbatim segment called split_segment
    assert len(spy_llm.split_calls) == 1
    assert spy_llm.split_calls[0][0] == "普通段落一||普通段落二"

    with svc.db.read_conn() as conn:
        parts = conn.execute(
            "SELECT seg_id, source, content, sensitivity, is_verbatim, is_playful, keep_longer FROM parts WHERE entry_id = ? ORDER BY part_index ASC",
            (high["entry_id"],),
        ).fetchall()
        embs = conn.execute(
            "SELECT part_id, model_name, dim FROM part_embeddings WHERE part_id IN (SELECT id FROM parts WHERE entry_id = ?)",
            (high["entry_id"],),
        ).fetchall()
    assert len(parts) == 3
    assert (parts[0]["source"], parts[0]["content"], parts[0]["sensitivity"], parts[0]["is_verbatim"], parts[0]["keep_longer"]) == (
        "verbatim_bypass",
        "关键原话必须一字不改",
        "light",
        1,
        1,
    )
    assert (parts[1]["source"], parts[1]["content"], parts[1]["sensitivity"], parts[1]["is_playful"]) == (
        "llm_split",
        "普通段落一",
        "dark",
        1,
    )
    assert (parts[2]["source"], parts[2]["content"], parts[2]["sensitivity"], parts[2]["is_playful"]) == (
        "llm_split",
        "普通段落二",
        "dark",
        1,
    )
    assert len(embs) == 3
    assert all(e["model_name"] == "embed-v1" and e["dim"] == 4 for e in embs)

    # Second run_once processes priority=10 job
    second_res = worker.run_once(now="2026-12-09T10:02:01+08:00")
    assert second_res is not None
    assert second_res["priority"] == 10
    assert second_res["outcome"]["entry_id"] == low["entry_id"]

    # Exponential backoff & 3-attempt exhaustion (never retries infinitely)
    class AlwaysFailLLM(RuleBasedLLMProvider):
        def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
            raise RuntimeError("upstream 503 unavailable")

    bad_entry = svc.ink(
        "topic",
        [{"content": "会触发失败重试的内容", "sensitivity": "light"}],
        target_id="topic:fail",
        server_received_at="2026-12-09T11:00:00+08:00",
    )
    fail_worker = DerivationWorker(svc, llm_provider=AlwaysFailLLM(), base_backoff_seconds=10.0)

    # Attempt 1 at 11:00:00 -> fails, schedules retry at +10s (11:00:10)
    r1 = fail_worker.run_once(now="2026-12-09T11:00:00+08:00")
    assert r1 is not None and r1["status"] == "retry_scheduled" and r1["attempts"] == 1
    assert r1["next_run_at"] == "2026-12-09T11:00:10+08:00"
    # Before backoff expires -> not due yet
    assert fail_worker.run_once(now="2026-12-09T11:00:09+08:00") is None

    # Attempt 2 at 11:00:10 -> fails, schedules retry at +20s (11:00:30)
    r2 = fail_worker.run_once(now="2026-12-09T11:00:10+08:00")
    assert r2 is not None and r2["status"] == "retry_scheduled" and r2["attempts"] == 2
    assert r2["next_run_at"] == "2026-12-09T11:00:30+08:00"
    assert fail_worker.run_once(now="2026-12-09T11:00:29+08:00") is None

    # Attempt 3 at 11:00:30 -> exhausted -> failed!
    r3 = fail_worker.run_once(now="2026-12-09T11:00:30+08:00")
    assert r3 is not None and r3["status"] == "failed" and r3["attempts"] == 3

    # Never retries infinitely
    assert fail_worker.run_once(now="2026-12-09T12:00:00+08:00") is None

    status_view = svc.leaf("derivation_status", entry_id=bad_entry["entry_id"])
    assert status_view["counts"]["failed"] == 1
    assert status_view["entries"][0]["derivation_attempts"] == 3
    assert "upstream 503 unavailable" in status_view["entries"][0]["derivation_error"]


def test_worker_stale_write_guard_discards_outdated_derivation(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    created = svc.ink(
        "topic",
        [{"content": "版本一旧文案", "sensitivity": "light"}],
        target_id="topic:stale",
        server_received_at="2026-12-09T10:00:00+08:00",
    )

    class MidFlightMutatingLLM(RuleBasedLLMProvider):
        def __init__(self) -> None:
            super().__init__()
            self.mutated_once = False

        def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
            if not self.mutated_once:
                self.mutated_once = True
                # Concurrent mend bumps entry version 1 -> 2 while worker is mid-flight!
                svc.mend(
                    "patch_entry",
                    entry_id=created["entry_id"],
                    expected_version=1,
                    patches=[{"old_text": "版本一旧文案", "new_text": "版本二新文案"}],
                    now="2026-12-09T10:00:05+08:00",
                )
                return ["STALE_V1_SHOULD_BE_DISCARDED"]
            return [f"FRESH_V2: {content}"]

    worker = DerivationWorker(svc, llm_provider=MidFlightMutatingLLM())

    # First run processes v1 job, sees version bumped to 2 inside BEGIN IMMEDIATE -> discards stale output!
    res1 = worker.run_once(now="2026-12-09T10:00:06+08:00")
    assert res1 is not None
    assert res1["outcome"]["action"] == "stale_discarded"

    with svc.db.read_conn() as conn:
        parts_after_stale = [
            r["content"]
            for r in conn.execute("SELECT content FROM parts WHERE entry_id = ?", (created["entry_id"],)).fetchall()
        ]
        job_row = conn.execute(
            "SELECT status, payload_json FROM jobs WHERE dedup_key = ?",
            (f"derive_entry:{created['entry_id']}",),
        ).fetchone()

    assert "STALE_V1_SHOULD_BE_DISCARDED" not in parts_after_stale
    assert parts_after_stale == ["版本二新文案"]
    # Critically, the newly enqueued pending v2 job was NOT clobbered!
    assert job_row["status"] == "pending"
    assert json.loads(job_row["payload_json"])["expected_version"] == 2

    # Second run processes the fresh v2 job cleanly
    res2 = worker.run_once(now="2026-12-09T10:00:07+08:00")
    assert res2 is not None
    assert res2["outcome"]["action"] == "derived"
    assert res2["outcome"]["version"] == 2

    with svc.db.read_conn() as conn:
        parts_v2 = [
            r["content"]
            for r in conn.execute("SELECT content FROM parts WHERE entry_id = ?", (created["entry_id"],)).fetchall()
        ]
    assert parts_v2 == ["FRESH_V2: 版本二新文案"]


# ---------------------------------------------------------------------------
# 8. Recall tests: boot custom dict, FTS5 escaping, 1-2 CJK LIKE fallback,
#    vector model_name isolation + degradation, RRF fusion, context_window isolation
# ---------------------------------------------------------------------------


def test_recall_boot_dict_fts_escape_and_short_cjk_like_fallback(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, isolated_tokenizer=True)

    # Light boot term should be auto-loaded; dark boot term MUST NEVER leak into shared light tokenizer!
    svc.ink(
        "boot",
        [{"content": "常去的地方：「星海迷迭馆」\n好友：林秋然", "sensitivity": "light"}],
        target_id="boot:profile",
    )
    svc.ink(
        "boot",
        [{"content": "暗区专名：「暗影密语阁」", "sensitivity": "dark"}],
        target_id="boot:intimate",
    )

    assert "星海迷迭馆" in svc.tokenizer.custom_terms
    assert "林秋然" in svc.tokenizer.custom_terms
    assert "暗影密语阁" not in svc.tokenizer.custom_terms

    # Ink diary memories
    e_light = svc.ink(
        "diary",
        [{"content": "昨天在星海迷迭馆和林秋然聊了猫", "sensitivity": "light"}],
        occurred_start="2026-12-05T18:30:00+08:00",
    )
    e_dark = svc.ink(
        "diary",
        [{"content": "暗区里也养了一只黑猫", "sensitivity": "dark"}],
        occurred_start="2026-12-05T23:00:00+08:00",
    )
    e_deleted = svc.ink(
        "diary",
        [{"content": "这条关于猫的记录已被删进回收站", "sensitivity": "light"}],
        occurred_start="2026-12-06T09:00:00+08:00",
    )
    svc.mend("soft_delete", entry_id=e_deleted["entry_id"], reason="test trash")

    # Custom term recall + primary occurred_start + recorded_tz display
    res_term = svc.recall("星海迷迭馆", exclude_doc_types=["boot"])
    assert res_term["total"] == 1
    hit = res_term["results"][0]
    assert hit["entry_id"] == e_light["entry_id"]
    assert hit["occurred_start"] == "2026-12-05T18:30:00+08:00"
    assert hit["recorded_tz"] == "Asia/Shanghai"
    assert hit["occurred_display"] == "2026-12-05T18:30:00+08:00 (Asia/Shanghai)"
    assert "created_at" in hit

    # FTS5 special chars & boolean operators never crash
    for weird in ['"星海":OR NOT (AND) * ^', "foo:bar -baz +qux", "((()))", "---"]:
        r_weird = svc.recall(weird)
        assert isinstance(r_weird["results"], list)

    # 1-char CJK short query triggers LIKE fallback when FTS hits < 3, strictly excluding dark & deleted!
    res_short = svc.recall("猫", exclude_doc_types=["boot"])
    assert res_short["like_fallback_used"] is True
    hit_eids = [r["entry_id"] for r in res_short["results"]]
    assert e_light["entry_id"] in hit_eids
    assert e_dark["entry_id"] not in hit_eids
    assert e_deleted["entry_id"] not in hit_eids

    # include_dark=True can see dark hit too (still never deleted)
    res_short_dark = svc.recall("猫", include_dark=True, exclude_doc_types=["boot"])
    dark_eids = [r["entry_id"] for r in res_short_dark["results"]]
    assert e_light["entry_id"] in dark_eids
    assert e_dark["entry_id"] in dark_eids
    assert e_deleted["entry_id"] not in dark_eids

    # Flashback returns eligible light non-boot memories with zero dark/deleted leakage
    fb = svc.recall(mode="flashback", flashback_seed=42)
    assert fb["mode"] == "flashback"
    assert fb["total"] >= 1
    fb_eids = [r["entry_id"] for r in fb["results"]]
    assert e_light["entry_id"] in fb_eids
    assert e_dark["entry_id"] not in fb_eids
    assert e_deleted["entry_id"] not in fb_eids


def test_recall_vector_model_isolation_rrf_degradation_and_context_window(tmp_path: Path) -> None:
    embed_a = FakeEmbedProvider("model-A")
    svc = _make_service(tmp_path, embed_provider=embed_a)

    # Multi-part document to test context_window light/dark isolation
    e0 = svc.ink(
        "diary",
        [
            {"content": "清晨买了一杯热拿铁拉花很漂亮", "sensitivity": "light"},
            {"content": "夹在中间的暗区私密段落绝对不能泄露给明区上下文", "sensitivity": "dark"},
            {"content": "下午去海边看夕阳听海浪", "sensitivity": "light", "keep_longer": True},
            {"content": "傍晚回来整理照片和咖啡笔记", "sensitivity": "light"},
        ],
        occurred_start="2026-12-08T14:00:00+08:00",
    )
    e1 = svc.ink(
        "diary",
        [{"content": "只在语义上聊到手冲coffee豆子", "sensitivity": "light"}],
        occurred_start="2026-12-09T09:00:00+08:00",
    )

    # Derive & embed all entries under model-A
    worker = DerivationWorker(svc, embed_provider=embed_a)
    worker.drain()

    # Manually insert an embedding under a DIFFERENT model-B for a different part to verify strict model_name filter
    with svc.db.write_tx() as conn:
        sea_part = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ? AND content LIKE '%海边%'",
            (e0["entry_id"],),
        ).fetchone()
        conn.execute(
            "INSERT INTO part_embeddings (part_id, model_name, dim, vector) VALUES (?, 'model-B', 4, ?)",
            (sea_part["id"], pack_vector([1.0, 0.0, 0.0, 0.1])),  # falsely aligned with coffee axis ONLY in model-B
        )

    # 1. Hybrid RRF query for "咖啡":
    #    - "整理照片和咖啡笔记" hits BOTH BM25 ("咖啡") + Vector (coffee axis) -> highest RRF score!
    #    - "热拿铁拉花" & "coffee豆子" hit via Vector (coffee axis under model-A)
    #    - "海边看夕阳" has coffee vector ONLY under model-B -> MUST NOT be boosted under model-A!
    res_hybrid = svc.recall("咖啡", mode="hybrid", context_window=0, limit=5, min_vector_similarity=0.45)
    assert res_hybrid["used_vector"] is True
    assert res_hybrid["embed_model"] == "model-A"
    assert res_hybrid["degraded_to_bm25"] is False
    top_hit = res_hybrid["results"][0]
    assert "咖啡笔记" in top_hit["content"]
    assert top_hit["bm25_rank"] is not None
    assert top_hit["vector_rank"] is not None
    assert any("coffee豆子" in r["content"] for r in res_hybrid["results"])
    # Sea part should NOT appear in top vector coffee hits under model-A
    assert not any("海边" in r["content"] and r["vector_rank"] == 1 for r in res_hybrid["results"])

    # 2. Exact mode ignores vector noise and returns only literal/FTS hits
    res_exact = svc.recall("咖啡", mode="exact", context_window=0)
    assert res_exact["used_vector"] is False
    assert len(res_exact["results"]) == 1
    assert "咖啡笔记" in res_exact["results"][0]["content"]

    # 3. Model switch (model-C has no embeddings yet) -> seamlessly degrades to pure BM25!
    svc.embed_provider = FakeEmbedProvider("model-C")
    res_no_emb = svc.recall("咖啡", mode="hybrid", context_window=0)
    assert res_no_emb["used_vector"] is False
    assert res_no_emb["degraded_to_bm25"] is True
    assert len(res_no_emb["results"]) == 1
    assert "咖啡笔记" in res_no_emb["results"][0]["content"]

    # 4. Failing/offline embedding provider -> seamlessly degrades to pure BM25 without raising!
    svc.embed_provider = FakeEmbedProvider("model-A", fail=True)
    res_offline = svc.recall("咖啡", mode="hybrid", context_window=0)
    assert res_offline["used_vector"] is False
    assert res_offline["degraded_to_bm25"] is True
    assert len(res_offline["results"]) == 1

    # 5. context_window strictly respects include_dark!
    svc.embed_provider = None
    res_ctx_light = svc.recall("海边", include_dark=False, context_window=1, only_key=True)
    assert res_ctx_light["total"] == 1
    hit_sea = res_ctx_light["results"][0]
    assert len(hit_sea["context_before"]) == 1
    assert "热拿铁拉花" in hit_sea["context_before"][0]["content"]
    assert "暗区私密段落" not in hit_sea["context_before"][0]["content"]
    assert len(hit_sea["context_after"]) == 1
    assert "咖啡笔记" in hit_sea["context_after"][0]["content"]

    res_ctx_dark = svc.recall("海边", include_dark=True, context_window=1)
    hit_sea_dark = res_ctx_dark["results"][0]
    assert len(hit_sea_dark["context_before"]) == 1
    assert "暗区私密段落" in hit_sea_dark["context_before"][0]["content"]

    # 6. Date range, scope & exclude_entry_ids filters
    res_date = svc.recall("coffee", mode="exact", date_from="2026-12-09", date_to="2026-12-09")
    assert res_date["total"] == 1
    assert res_date["results"][0]["entry_id"] == e1["entry_id"]

    res_excl = svc.recall("coffee", mode="exact", exclude_entry_ids=[e1["entry_id"]])
    assert res_excl["total"] == 0


def test_wake_surfaces_day_cutoff_and_ink_emits_cross_day_reminder(tmp_path: Path) -> None:
    """wake() dynamic section exposes day_cutoff/business_date; ink() emits a one-shot cross_day_reminder across cutoff."""
    # 1. Default 00:00 cutoff: wake on 2026-12-28 22:00 -> ink on 2026-12-29 08:00
    svc = _make_service(tmp_path)
    w1 = svc.wake(mode="day", now="2026-12-28T22:00:00+08:00", lazy_seal=False)
    assert w1["day_cutoff"] == "00:00"
    assert "切天点: 00:00（当前业务日: 2026-12-28，时区: Asia/Shanghai）" in w1["dynamic_text"]
    assert "切天点:" not in w1["static_text"]

    # Same-day ink -> no cross_day_reminder
    same_day = svc.ink(
        "diary",
        [{"content": "当晚十一点的正常记录", "sensitivity": "light"}],
        server_received_at="2026-12-28T23:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert "cross_day_reminder" not in same_day

    # Cross-midnight ink landing on today -> one-shot cross_day_reminder
    crossed = svc.ink(
        "diary",
        [{"content": "隔天早上八点直接归档", "sensitivity": "light"}],
        server_received_at="2026-12-29T08:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert "cross_day_reminder" in crossed
    assert "2026-12-28" in crossed["cross_day_reminder"]
    assert "00:00" in crossed["cross_day_reminder"]

    # Second write on same cross-day pair does NOT spam reminder again
    crossed_2 = svc.ink(
        "diary",
        [{"content": "早上九点再写一条", "sensitivity": "light"}],
        server_received_at="2026-12-29T09:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert "cross_day_reminder" not in crossed_2

    # 2. If AI proactively backfills yesterday first, subsequent today write stays silent
    svc.wake(mode="night", now="2026-12-29T22:00:00+08:00", lazy_seal=False)
    backfill_yest = svc.ink(
        "diary",
        [{"content": "主动先补昨晚 12-29 的记录", "sensitivity": "light"}],
        occurred_start="2026-12-29T23:30:00+08:00",
        server_received_at="2026-12-30T08:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert "cross_day_reminder" not in backfill_yest
    then_today = svc.ink(
        "diary",
        [{"content": "接着写今天 12-30 早上的记录", "sensitivity": "light"}],
        server_received_at="2026-12-30T08:05:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert "cross_day_reminder" not in then_today

    # 3. Custom 04:00 cutoff: 02:30 still belongs to previous business day (no false positive!)
    cfg4 = RosemaryConfig(
        db_path=tmp_path / "cross_day_04.db",
        user_tz="Asia/Shanghai",
        day_cutoff="04:00",
        auth_tokens=["test-token"],
    )
    svc4 = RosemaryService(cfg4, tokenizer=ChineseTokenizer(isolated=True))
    w4 = svc4.wake(mode="day", now="2026-12-28T23:00:00+08:00", lazy_seal=False)
    assert "切天点: 04:00（当前业务日: 2026-12-28，时区: Asia/Shanghai）" in w4["dynamic_text"]

    late_night = svc4.ink(
        "diary",
        [{"content": "凌晨两点半睡前归档，按 04:00 切天点仍属 12-28", "sensitivity": "light"}],
        server_received_at="2026-12-29T02:30:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert late_night["diary_date"] == "2026-12-28"
    assert "cross_day_reminder" not in late_night

    after_cutoff = svc4.ink(
        "diary",
        [{"content": "早上八点已经跨过 04:00 切天点", "sensitivity": "light"}],
        server_received_at="2026-12-29T08:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    assert after_cutoff["diary_date"] == "2026-12-29"
    assert "cross_day_reminder" in after_cutoff
    assert "04:00" in after_cutoff["cross_day_reminder"]

