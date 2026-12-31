"""Phase 6 Final End-to-End Red-Line Integration Verification & Hardening Suite.

Exercises the full Rosemary stack (MCP + HTTP REST + /recall-hook + DerivationWorker
+ summaries + hot backup + exporter + CLI + OB migration) across 4 realistic
end-to-end scenarios plus repository line-ending hardening checks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from rosemary.backup import verify_sqlite_integrity
from rosemary.cli import main as cli_main
from rosemary.config import RosemaryConfig
from rosemary.exporter import export_markdown
import rosemary.http_app as http_app_mod
from rosemary.http_app import create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.migrate_ob import run_ob_migration
from rosemary.providers import EmbeddingProvider, LLMProvider, RuleBasedLLMProvider
from rosemary.service import RosemaryService
from rosemary.summaries import compute_wake_windows, seal_overdue_summaries
from rosemary.time_utils import format_absolute_date, get_zoneinfo, iso_week_key, parse_iso
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
_ABS_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2} \((Mon|Tue|Wed|Thu|Fri|Sat|Sun)\)")
_RELATIVE_TIME_TERMS = ("今天", "昨天", "前天", "天前", "周前", "刚刚", "当前时间")


# ---------------------------------------------------------------------------
# Deterministic test doubles & helpers
# ---------------------------------------------------------------------------


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def _make_logger(name: str) -> tuple[logging.Logger, _ListLogHandler]:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.filters.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _ListLogHandler()
    logger.addHandler(handler)
    return logger, handler


class _DeterministicEmbedProvider(EmbeddingProvider):
    """Deterministic zero-network sparse token-hashed embedding provider for E2E verification.

    Uses separate hash subspaces for CJK bigrams (0..127) and ASCII tokens (128..639)
    so unrelated ASCII markers and Chinese text stay orthogonal (cosine == 0.0).
    """

    _CJK_BUCKETS = 128
    _ASCII_BUCKETS = 512
    _DIM = _CJK_BUCKETS + _ASCII_BUCKETS
    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

    def __init__(self, model_name: str = "e2e-embed-v1") -> None:
        self.model_name = model_name
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._DIM
            for tok in self._TOKEN_RE.findall(text.lower()):
                if tok.isascii():
                    digest = hashlib.sha256(tok.encode("utf-8")).digest()
                    idx = self._CJK_BUCKETS + (int.from_bytes(digest[:4], "big") % self._ASCII_BUCKETS)
                    vec[idx] += 1.0
                else:
                    feats = [tok] if len(tok) <= 2 else [tok[i : i + 2] for i in range(len(tok) - 1)]
                    for feat in feats:
                        digest = hashlib.sha256(feat.encode("utf-8")).digest()
                        idx = int.from_bytes(digest[:4], "big") % self._CJK_BUCKETS
                        vec[idx] += 1.0
            vectors.append(vec)
        return vectors


class _FailingLLMProvider(LLMProvider):
    """Simulates a completely offline / failing LLM endpoint."""

    def __init__(self, error_message: str = "Simulated upstream LLM outage (503)") -> None:
        self.error_message = error_message
        self.call_count = 0

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        self.call_count += 1
        raise RuntimeError(self.error_message)

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        self.call_count += 1
        raise RuntimeError(self.error_message)

    def summarize_chunk(
        self,
        chunk_text: str,
        *,
        keep_longer_items: list[str],
        diary_date: str,
    ) -> dict[str, Any]:
        self.call_count += 1
        raise RuntimeError(self.error_message)

    def reduce_day_summaries(
        self,
        chunk_summaries: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        self.call_count += 1
        raise RuntimeError(self.error_message)

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        self.call_count += 1
        raise RuntimeError(self.error_message)


class _MidFlightMutatingLLMProvider(RuleBasedLLMProvider):
    """Triggers a concurrent mutation on the first split_segment call to verify stale-write guards."""

    def __init__(self, on_first_split: Any) -> None:
        super().__init__()
        self._on_first_split = on_first_split
        self._fired = False

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        if not self._fired:
            self._fired = True
            self._on_first_split()
            return [f"STALE_V1_DERIVED_RESULT::{content}"]
        return super().split_segment(content, context_hint=context_hint)


async def _call_mcp_json(mcp: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    res = await mcp.call_tool(tool_name, arguments)
    assert not res.is_error, f"MCP tool {tool_name} unexpectedly errored: {res}"
    return json.loads(res.content[0].text)


# ---------------------------------------------------------------------------
# 0. Repo Hardening Check: .gitattributes & scripts/backup.sh pure LF
# ---------------------------------------------------------------------------


def test_gitattributes_and_backup_sh_lf_hardening() -> None:
    gitattributes_path = REPO_ROOT / ".gitattributes"
    assert gitattributes_path.exists(), ".gitattributes must exist at repo root"
    gitattributes_text = gitattributes_path.read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in gitattributes_text

    backup_sh = REPO_ROOT / "scripts" / "backup.sh"
    assert backup_sh.exists(), "scripts/backup.sh must exist"
    raw_bytes = backup_sh.read_bytes()
    assert b"\r" not in raw_bytes, "scripts/backup.sh must have pure LF line endings (zero CR bytes)"
    assert b"\n" in raw_bytes


# ---------------------------------------------------------------------------
# Scenario 1: 40-day lifecycle, timezone lock & natural-week ladder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scenario1_40day_lifecycle_timezone_lock_and_natural_week_ladder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full 40-day lifecycle via HTTP + MCP, worker + seal, wake views, and non-retroactive TZ switch."""
    auth_token = "e2e-scenario1-main-token-abcdef123456"
    cfg = RosemaryConfig(
        db_path=tmp_path / "scenario1.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[auth_token],
        backup_monitor_enabled=False,
    )
    llm = RuleBasedLLMProvider()
    embedder = _DeterministicEmbedProvider("e2e-embed-s1")
    service = RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm,
        embed_provider=embedder,
    )
    mcp = create_mcp_server(service)
    app = create_app(service)
    auth_headers = {"Authorization": f"Bearer {auth_token}"}

    # Verify MCP exposes strictly the 8 Rosemary tools (never purge)
    tools = await mcp.list_tools()
    tool_names = [t.name for t in tools]
    assert set(tool_names) == set(MCP_TOOL_NAMES)
    assert len(tool_names) == 8
    assert "purge" not in tool_names

    # Anchor "today" as Wednesday 2026-12-16 -> 40 days cover 2026-11-07 .. 2026-12-16
    today = date(2026, 12, 16)
    now_shanghai = "2026-12-16T10:00:00+08:00"
    orig_resolve_now = service._resolve_now
    monkeypatch.setattr(
        service,
        "_resolve_now",
        lambda now=None: orig_resolve_now(now_shanghai if now in (None, "") else now),
    )
    monkeypatch.setattr(http_app_mod, "now_iso", lambda *_a, **_kw: now_shanghai)
    windows = compute_wake_windows(today)
    # W_cut = 2026-12-07 (Mon); weeks = W47 (11-16..11-22), W48 (11-23..11-29), W49 (11-30..12-06)
    assert windows.w_cut == date(2026, 12, 7)
    assert len(windows.weeks) == 3
    assert len(windows.coarse_days) == 6  # 12-07 .. 12-12
    assert len(windows.fine_days) == 3  # 12-13, 12-14, 12-15

    pure_dark_coarse_day = date(2026, 12, 10)  # inside coarse_days
    pure_dark_fine_day = date(2026, 12, 13)  # inside fine_days
    mixed_fine_day = date(2026, 12, 14)  # inside fine_days
    keep_longer_week_day = date(2026, 11, 24)  # inside 2026-W48
    keep_longer_coarse_day = date(2026, 12, 8)  # inside coarse_days
    verbatim_playful_day = date(2026, 12, 15)  # D-1 (also receives overnight backfill)

    keep_week_anchor = "生日晚宴正式决定明年秋天一起去京都看红叶。"
    keep_coarse_anchor = "敲定迷迭香一期主力切换与全量验收清单。"
    verbatim_exact_text = "关键原话保留测试：风起于青萍之末，慢一点也没关系，绝不可改写！"
    playful_text = "开玩笑说要把所有并发竞态 bug 打包发射去火星。"
    backfill_text = "昨夜跨午夜前补录：散步回来喝了热姜茶聊到深夜。"

    historical_entry_snapshots: list[tuple[str, str, str, str]] = []

    with TestClient(app) as client:
        # 1. Seed boot docs (mix of HTTP and MCP)
        r_boot_profile = client.post(
            "/api/v1/ink",
            headers=auth_headers,
            json={
                "target_type": "boot",
                "target_id": "boot:profile",
                "author": "human_edit",
                "occurred_start": "2026-11-01T09:00:00+08:00",
                "segments": [
                    {
                        "content": "常驻档案：偏好本地优先工具，昵称「星河旅人」。",
                        "sensitivity": "light",
                    }
                ],
            },
        )
        assert r_boot_profile.status_code == 200

        await _call_mcp_json(
            mcp,
            "ink",
            {
                "target_type": "boot",
                "target_id": "boot:rules",
                "author": "human_edit",
                "occurred_start": "2026-11-01T09:05:00+08:00",
                "segments": [
                    {
                        "content": "相处规矩：直接说人话，不写套话总结。",
                        "sensitivity": "light",
                    }
                ],
            },
        )

        r_boot_code = client.post(
            "/api/v1/ink",
            headers=auth_headers,
            json={
                "target_type": "boot",
                "target_id": "boot:code_rules",
                "author": "human_edit",
                "occurred_start": "2026-11-01T09:10:00+08:00",
                "segments": [
                    {
                        "content": "工程规矩：SQLite 写事务统一 BEGIN IMMEDIATE，严禁硬编码密钥。",
                        "sensitivity": "light",
                    }
                ],
            },
        )
        assert r_boot_code.status_code == 200

        await _call_mcp_json(
            mcp,
            "ink",
            {
                "target_type": "boot",
                "target_id": "boot:intimate",
                "author": "human_edit",
                "occurred_start": "2026-11-01T09:15:00+08:00",
                "segments": [
                    {
                        "content": "DARK_BOOT_SECRET_ALPHA：仅在暗聊模式加载的私密底色偏好。",
                        "sensitivity": "dark",
                    }
                ],
            },
        )

        # 2. Seed active, archived, and dark-only topics
        r_topic_active = client.post(
            "/api/v1/ink",
            headers=auth_headers,
            json={
                "target_type": "topic",
                "target_id": "rosemary-core",
                "title": "Rosemary 核心引擎",
                "summary_hint": "本地 SQLite MCP 记忆库一期开发",
                "occurred_start": "2026-11-10T14:00:00+08:00",
                "segments": [
                    {
                        "content": "完成了自然周阶梯摘要和双路中文检索架构。",
                        "sensitivity": "light",
                    }
                ],
            },
        )
        assert r_topic_active.status_code == 200

        r_topic_arch = client.post(
            "/api/v1/ink",
            headers=auth_headers,
            json={
                "target_type": "topic",
                "target_id": "legacy-archive",
                "title": "旧版归档项目",
                "summary_hint": "已结项不应出现在 code 开机目录",
                "occurred_start": "2026-11-08T14:00:00+08:00",
                "segments": [
                    {
                        "content": "ARCHIVED_TOPIC_UNIQUE_ANCHOR：旧版本已经结项归档。",
                        "sensitivity": "light",
                    }
                ],
            },
        )
        assert r_topic_arch.status_code == 200
        r_arch_mend = client.post(
            "/api/v1/mend",
            headers=auth_headers,
            json={
                "action": "set_doc_status",
                "doc_id": "topic:legacy-archive",
                "status": "archived",
            },
        )
        assert r_arch_mend.status_code == 200

        await _call_mcp_json(
            mcp,
            "ink",
            {
                "target_type": "topic",
                "target_id": "secret-vault",
                "title": "纯暗区专题本",
                "summary_hint": "DARK_TOPIC_HINT_NEVER_IN_CODE",
                "occurred_start": "2026-11-12T23:00:00+08:00",
                "segments": [
                    {
                        "content": "DARK_TOPIC_SECRET_CONTENT：绝不能在 code 模式暴露。",
                        "sensitivity": "dark",
                    }
                ],
            },
        )

        # 3. Write 40 days of diaries (2026-11-07 .. 2026-12-16)
        start_day = today - timedelta(days=39)
        for day_offset in range(40):
            d = start_day + timedelta(days=day_offset)
            d_str = d.isoformat()
            occ = f"{d_str}T20:00:00+08:00"

            if d == pure_dark_coarse_day:
                segments = [
                    {
                        "content": "PURE_DARK_COARSE_SECRET_1210：纯暗区粗日窗记录，明聊不可见任何日期痕迹。",
                        "sensitivity": "dark",
                    }
                ]
            elif d == pure_dark_fine_day:
                segments = [
                    {
                        "content": "PURE_DARK_FINE_SECRET_1213：纯暗区细日窗记录，明聊必须零存在性泄露。",
                        "sensitivity": "dark",
                    }
                ]
            elif d == mixed_fine_day:
                segments = [
                    {
                        "content": f"{d_str} 下午在书店翻了设计书并买了挂耳咖啡。",
                        "sensitivity": "light",
                    },
                    {
                        "content": "MIXED_FINE_DARK_SECRET_1214：同日暗区片段只进暗聊视图。",
                        "sensitivity": "dark",
                    },
                ]
            elif d == keep_longer_week_day:
                segments = [
                    {
                        "content": f"{d_str} 白天正常收尾日常工作。",
                        "sensitivity": "light",
                    },
                    {
                        "content": keep_week_anchor,
                        "sensitivity": "light",
                        "keep_longer": True,
                    },
                ]
            elif d == keep_longer_coarse_day:
                segments = [
                    {
                        "content": keep_coarse_anchor,
                        "sensitivity": "light",
                        "keep_longer": True,
                    }
                ]
            elif d == verbatim_playful_day:
                segments = [
                    {
                        "content": verbatim_exact_text,
                        "sensitivity": "light",
                        "verbatim": True,
                    },
                    {
                        "content": playful_text,
                        "sensitivity": "light",
                        "playful": True,
                    },
                ]
            elif d == today:
                segments = [
                    {
                        "content": "今早打开工作台检查 40 天长期生命周期验收进展。",
                        "sensitivity": "light",
                    }
                ]
                occ = "2026-12-16T08:30:00+08:00"
            else:
                segments = [
                    {
                        "content": f"第 {day_offset + 1} 天日常记录（{d_str}）：散步、看书、整理工程笔记。",
                        "sensitivity": "light",
                    }
                ]

            if day_offset % 2 == 0:
                _prev_resolve_now = service._resolve_now
                service._resolve_now = lambda now=None, _occ=occ, _orig=_prev_resolve_now: _orig(
                    _occ if now in (None, "") else now
                )
                try:
                    resp = client.post(
                        "/api/v1/ink",
                        headers=auth_headers,
                        json={
                            "target_type": "diary",
                            "occurred_start": occ,
                            "author": "mixed",
                            "segments": segments,
                        },
                    )
                finally:
                    service._resolve_now = _prev_resolve_now
                assert resp.status_code == 200, resp.text
                ink_data = resp.json()
            else:
                ink_data = await _call_mcp_json(
                    mcp,
                    "ink",
                    {
                        "target_type": "diary",
                        "occurred_start": occ,
                        "author": "mixed",
                        "segments": segments,
                    },
                )

            assert ink_data["diary_date"] == d_str
            assert ink_data["recorded_tz"] == "Asia/Shanghai"
            historical_entry_snapshots.append(
                (
                    ink_data["entry_id"],
                    ink_data["occurred_start"],
                    ink_data["recorded_tz"],
                    ink_data["diary_date"],
                )
            )

        # 4. Run worker + seal overdue summaries BEFORE overnight backfill
        worker = DerivationWorker(service, llm_provider=llm, embed_provider=embedder)
        drained_initial = worker.drain(max_jobs=500, now=now_shanghai)
        assert len(drained_initial) > 0
        assert all(item["status"] == "done" for item in drained_initial)

        seal_overdue_summaries(
            service.db,
            config=service.config,
            llm_provider=llm,
            now=now_shanghai,
        )

        # Verify 2026-12-15 is sealed before overnight backfill arrives
        with service.db.read_conn() as conn:
            pre_backfill_row = conn.execute(
                "SELECT status, entry_count FROM summaries WHERE granularity='day' AND period_key='2026-12-15' AND track='light'"
            ).fetchone()
            assert pre_backfill_row is not None
            assert pre_backfill_row["status"] == "sealed"
            assert int(pre_backfill_row["entry_count"]) == 1

        # 5. Overnight backfill on 2026-12-16 09:30 with explicit occurred_start from 2026-12-15 23:15
        _prev_resolve_now = service._resolve_now
        service._resolve_now = lambda now=None, _orig=_prev_resolve_now: _orig(
            "2026-12-16T09:30:00+08:00" if now in (None, "") else now
        )
        try:
            r_backfill = client.post(
                "/api/v1/ink",
                headers=auth_headers,
                json={
                    "target_type": "diary",
                    "occurred_start": "2026-12-15T23:15:00+08:00",
                    "author": "mixed",
                    "segments": [
                        {
                            "content": backfill_text,
                            "sensitivity": "light",
                        }
                    ],
                },
            )
        finally:
            service._resolve_now = _prev_resolve_now
        assert r_backfill.status_code == 200
        backfill_data = r_backfill.json()
        assert backfill_data["diary_date"] == "2026-12-15"
        assert backfill_data["doc_slug"] == "diary:2026-12-15"
        assert backfill_data["occurred_start"] == "2026-12-15T23:15:00+08:00"
        assert backfill_data["recorded_tz"] == "Asia/Shanghai"
        historical_entry_snapshots.append(
            (
                backfill_data["entry_id"],
                backfill_data["occurred_start"],
                backfill_data["recorded_tz"],
                backfill_data["diary_date"],
            )
        )

        # Sealed summary for 2026-12-15 was broken -> dirty; drain & re-seal
        with service.db.read_conn() as conn:
            mid_row = conn.execute(
                "SELECT status FROM summaries WHERE granularity='day' AND period_key='2026-12-15' AND track='light'"
            ).fetchone()
            assert mid_row["status"] == "dirty"

        drained_post = worker.drain(max_jobs=100, now=now_shanghai)
        assert all(item["status"] == "done" for item in drained_post)
        seal_overdue_summaries(
            service.db,
            config=service.config,
            llm_provider=llm,
            now=now_shanghai,
        )

        # Verify verbatim bypass & playful flag persisted intact
        with service.db.read_conn() as conn:
            v_part = conn.execute(
                """
                SELECT p.source, p.content, p.is_verbatim
                FROM parts p
                JOIN documents d ON d.id = p.doc_id
                WHERE d.diary_date = '2026-12-15' AND p.is_verbatim = 1
                """
            ).fetchone()
            assert v_part is not None
            assert v_part["source"] == "verbatim_bypass"
            assert v_part["content"] == verbatim_exact_text

            p_part = conn.execute(
                """
                SELECT p.content, p.is_playful
                FROM parts p
                JOIN documents d ON d.id = p.doc_id
                WHERE d.diary_date = '2026-12-15' AND p.is_playful = 1
                """
            ).fetchone()
            assert p_part is not None
            assert "火星" in p_part["content"]

        # 6. Verify wake(day) via HTTP and MCP
        r_wake_light = client.post(
            "/api/v1/wake",
            headers=auth_headers,
            json={"mode": "day"},
        )
        assert r_wake_light.status_code == 200
        wake_light = r_wake_light.json()
        wake_light_mcp = await _call_mcp_json(
            mcp,
            "wake",
            {"mode": "day"},
        )
        assert list(wake_light_mcp.keys()) == ["mode", "rendered_text", "truncated"]
        assert wake_light["rendered_text"] == wake_light_mcp["rendered_text"]

        static_text = wake_light["static_text"]
        rendered_light = wake_light["rendered_text"]

        # Zero relative time & zero current_time in static prefix
        assert now_shanghai not in static_text
        for rel_word in _RELATIVE_TIME_TERMS:
            assert rel_word not in static_text, f"Unexpected relative term {rel_word!r} in static_text"

        # Absolute YYYY-MM-DD (Dow) formatting on all weeks, coarse days, fine days
        assert len(wake_light["week_summaries"]) == 3
        for w in wake_light["week_summaries"]:
            matches = _ABS_DATE_RE.findall(w["date_range_display"])
            assert len(matches) == 2
        for c in wake_light["coarse_day_summaries"]:
            assert _ABS_DATE_RE.fullmatch(c["date_display"])
        for f in wake_light["fine_day_summaries"]:
            assert _ABS_DATE_RE.fullmatch(f["date_display"])

        # Pure-dark days must NOT leave date stamps or any content/counts in day mode!
        assert pure_dark_coarse_day.isoformat() not in rendered_light
        assert format_absolute_date(pure_dark_coarse_day) not in rendered_light
        assert pure_dark_fine_day.isoformat() not in rendered_light
        assert format_absolute_date(pure_dark_fine_day) not in rendered_light
        for dark_secret in (
            "DARK_BOOT_SECRET_ALPHA",
            "DARK_TOPIC_SECRET_CONTENT",
            "DARK_TOPIC_HINT_NEVER_IN_CODE",
            "PURE_DARK_COARSE_SECRET_1210",
            "PURE_DARK_FINE_SECRET_1213",
            "MIXED_FINE_DARK_SECRET_1214",
        ):
            assert dark_secret not in rendered_light

        # Overnight backfill landed in 2026-12-15 summary
        day_1215 = next(f for f in wake_light["fine_day_summaries"] if f["date"] == "2026-12-15")
        assert "热姜茶" in day_1215["text"]

        # keep_longer propagated from day -> week summary (2026-W48) and coarse day (2026-12-08)
        w48_key = iso_week_key(keep_longer_week_day)
        w48 = next(w for w in wake_light["week_summaries"] if w["week_key"] == w48_key)
        assert any("京都看红叶" in kp for kp in w48["key_points"])
        assert "京都看红叶" in static_text

        c_1208 = next(c for c in wake_light["coarse_day_summaries"] if c["date"] == "2026-12-08")
        assert any("迷迭香一期" in kp for kp in c_1208["key_points"])

        # Natural-week ladder zero overlap & zero gaps across [W_cut - 21 .. D]
        covered = windows.all_covered_dates()
        assert len(covered) == len(set(covered))
        expected_span = (today - (windows.w_cut - timedelta(days=21))).days + 1
        assert len(covered) == expected_span
        assert covered == [
            windows.w_cut - timedelta(days=21) + timedelta(days=i) for i in range(expected_span)
        ]
        # Days older than the 3-week ladder (e.g., 2026-11-07) are NOT in static wake, only in recall
        assert "2026-11-07" not in static_text
        old_recall = client.post(
            "/api/v1/recall",
            headers=auth_headers,
            json={"query": "2026-11-07", "include_dark": False},
        ).json()
        assert old_recall["total"] >= 1
        assert any(hit["diary_date"] == "2026-11-07" for hit in old_recall["results"])

        # 7. Verify wake(night) sees BOTH light and dark (boot:intimate + pure-dark days + mixed dark + dark topics)
        wake_dark = client.post(
            "/api/v1/wake",
            headers=auth_headers,
            json={"mode": "night"},
        ).json()
        rendered_dark = wake_dark["rendered_text"]
        assert "DARK_BOOT_SECRET_ALPHA" in rendered_dark
        assert any(c["date"] == pure_dark_coarse_day.isoformat() for c in wake_dark["coarse_day_summaries"])
        assert any(f["date"] == pure_dark_fine_day.isoformat() for f in wake_dark["fine_day_summaries"])
        assert "PURE_DARK_COARSE_SECRET_1210" in rendered_dark
        assert "PURE_DARK_FINE_SECRET_1213" in rendered_dark
        assert "MIXED_FINE_DARK_SECRET_1214" in rendered_dark
        assert "京都看红叶" in rendered_dark

        # 8. Verify wake(code) stays clean and hides archived & dark topics
        wake_code = client.post(
            "/api/v1/wake",
            headers=auth_headers,
            json={"mode": "code"},
        ).json()
        assert wake_code["week_summaries"] == []
        assert wake_code["coarse_day_summaries"] == []
        assert wake_code["fine_day_summaries"] == []
        assert wake_code["today_draft"] is None
        boot_slugs_code = [b["slug"] for b in wake_code["boot_docs"]]
        assert "boot:profile" in boot_slugs_code
        assert "boot:rules" in boot_slugs_code
        assert "boot:code_rules" in boot_slugs_code
        assert "boot:intimate" not in boot_slugs_code
        topic_slugs_code = [t["slug"] for t in wake_code["topics"]]
        assert "topic:rosemary-core" in topic_slugs_code
        assert "topic:legacy-archive" not in topic_slugs_code
        assert "topic:secret-vault" not in topic_slugs_code
        assert "DARK_BOOT_SECRET_ALPHA" not in wake_code["rendered_text"]

        # Archived topic remains searchable via recall(include_archived=True)
        arch_recall = await _call_mcp_json(
            mcp,
            "recall",
            {"query": "ARCHIVED_TOPIC_UNIQUE_ANCHOR", "include_archived": True},
        )
        assert arch_recall["total"] >= 1
        assert arch_recall["results"][0]["doc_slug"] == "topic:legacy-archive"

        # 9. Switch user_tz to America/Los_Angeles -> non-retroactive timezone lock!
        service.config.user_tz = "America/Los_Angeles"
        # 2026-12-16 22:00 PST (-08:00) is already 2026-12-17 14:00 in Asia/Shanghai,
        # but under America/Los_Angeles it belongs to diary_date 2026-12-16.
        _prev_resolve_now = service._resolve_now
        service._resolve_now = lambda now=None, _orig=_prev_resolve_now: _orig(
            "2026-12-16T22:00:00-08:00" if now in (None, "") else now
        )
        try:
            r_la = client.post(
                "/api/v1/ink",
                headers=auth_headers,
                json={
                    "target_type": "diary",
                    "author": "mixed",
                    "segments": [
                        {
                            "content": "抵达洛杉矶后的第一条日记，按美西时区记录。",
                            "sensitivity": "light",
                        }
                    ],
                },
            )
        finally:
            service._resolve_now = _prev_resolve_now
        assert r_la.status_code == 200
        la_data = r_la.json()
        assert la_data["recorded_tz"] == "America/Los_Angeles"
        assert la_data["occurred_start"].endswith("-08:00")
        assert la_data["diary_date"] == "2026-12-16"

        # Verify ALL 41 historical entries kept original occurred_start, recorded_tz='Asia/Shanghai', diary_date
        with service.db.read_conn() as conn:
            for eid, orig_occ, orig_tz, orig_dd in historical_entry_snapshots:
                row = conn.execute(
                    """
                    SELECT e.occurred_start, e.recorded_tz, d.diary_date
                    FROM entries e
                    JOIN documents d ON d.id = e.doc_id
                    WHERE e.id = ?
                    """,
                    (eid,),
                ).fetchone()
                assert row is not None
                assert row["occurred_start"] == orig_occ
                assert row["recorded_tz"] == "Asia/Shanghai" == orig_tz
                assert row["diary_date"] == orig_dd


# ---------------------------------------------------------------------------
# Scenario 2: Zero-window light -> dark seal across ALL read surfaces + One-Way Ratchet
# ---------------------------------------------------------------------------


def test_scenario2_zero_window_light_to_dark_across_all_surfaces_and_one_way_ratchet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify immediate zero-window seal across wake/recall/recall-hook/leaf/export & one-way ratchet."""
    auth_token = "e2e-scenario2-main-token-1234567890"
    cfg = RosemaryConfig(
        db_path=tmp_path / "scenario2.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[auth_token],
        backup_monitor_enabled=False,
        wake_include_conflicts=True,
    )
    llm = RuleBasedLLMProvider()
    embedder = _DeterministicEmbedProvider("e2e-embed-s2")
    service = RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm,
        embed_provider=embedder,
    )
    app = create_app(service)
    headers = {"Authorization": f"Bearer {auth_token}"}

    # Anchor today = 2026-12-16 ->
    #   2026-12-02 & 2026-12-03 are in 2026-W49 (sealed week)
    #   2026-12-10 is in coarse_days (AND > 3 days before 12-16 -> eligible for /recall-hook!)
    #   2026-12-14 is in fine_days (mixed day: one entry sealed dark, one remains light)
    now_str = "2026-12-16T12:00:00+08:00"
    orig_resolve_now = service._resolve_now
    monkeypatch.setattr(
        service,
        "_resolve_now",
        lambda now=None: orig_resolve_now(now_str if now in (None, "") else now),
    )
    monkeypatch.setattr(http_app_mod, "now_iso", lambda *_a, **_kw: now_str)

    token_solo_day = "SEAL_SOLO_OMEGA_9911"
    token_week_day = "SEAL_WEEK_ALPHA_7722"
    token_mixed_seal = "SEAL_MIXED_BETA_5533"
    token_mixed_keep = "REMAIN_LIGHT_GAMMA_3344"

    with TestClient(app) as client:
        # Write entries across week, coarse solo day, and fine mixed day
        e_week = client.post(
            "/api/v1/ink",
            headers=headers,
            json={
                "target_type": "diary",
                "occurred_start": "2026-12-02T19:00:00+08:00",
                "segments": [
                    {
                        "content": f"周三散步时提起的秘密计划 {token_week_day}。",
                        "sensitivity": "light",
                        "keep_longer": True,
                    }
                ],
            },
        ).json()

        e_week_other = client.post(
            "/api/v1/ink",
            headers=headers,
            json={
                "target_type": "diary",
                "occurred_start": "2026-12-03T19:00:00+08:00",
                "segments": [
                    {
                        "content": "周四正常看展喝手冲咖啡，保持明区公开记录。",
                        "sensitivity": "light",
                    }
                ],
            },
        ).json()

        e_solo = client.post(
            "/api/v1/ink",
            headers=headers,
            json={
                "target_type": "diary",
                "occurred_start": "2026-12-10T21:00:00+08:00",
                "segments": [
                    {
                        "content": f"滨江步道夜聊代号 {token_solo_day} 记在明区日记里。",
                        "sensitivity": "light",
                    }
                ],
            },
        ).json()

        e_mix_seal = client.post(
            "/api/v1/ink",
            headers=headers,
            json={
                "target_type": "diary",
                "occurred_start": "2026-12-14T20:00:00+08:00",
                "segments": [
                    {
                        "content": f"晚饭后私下约定 {token_mixed_seal} 稍后要转暗区。",
                        "sensitivity": "light",
                    }
                ],
            },
        ).json()

        e_mix_keep = client.post(
            "/api/v1/ink",
            headers=headers,
            json={
                "target_type": "diary",
                "occurred_start": "2026-12-14T21:30:00+08:00",
                "segments": [
                    {
                        "content": f"同日保留的明区生活记录 {token_mixed_keep}。",
                        "sensitivity": "light",
                    }
                ],
            },
        ).json()

        # Run worker + seal all day & week summaries on light + full tracks
        worker = DerivationWorker(service, llm_provider=llm, embed_provider=embedder)
        worker.drain(max_jobs=100, now=now_str)
        seal_overdue_summaries(service.db, config=service.config, llm_provider=llm, now=now_str)

        # Fetch part IDs for conflict & transitive sensitivity_links setup
        with service.db.read_conn() as conn:
            solo_part_id = conn.execute(
                "SELECT id FROM parts WHERE entry_id = ? LIMIT 1",
                (e_solo["entry_id"],),
            ).fetchone()["id"]
            other_part_id = conn.execute(
                "SELECT id FROM parts WHERE entry_id = ? LIMIT 1",
                (e_week_other["entry_id"],),
            ).fetchone()["id"]

        # Seed linked light rows in ALL 4 auxiliary tables + transitive sensitivity_links
        with service.db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO bookmarks (id, title, kind, scope, anchor_date, sensitivity, source_entry_id, updated_at)
                VALUES ('bm_direct', '直连书签', 'since', 'talk', '2026-12-10', 'light', ?, ?),
                       ('bm_trans',  '传递书签', 'ongoing', 'talk', NULL, 'light', NULL, ?)
                """,
                (e_solo["entry_id"], now_str, now_str),
            )
            conn.execute(
                """
                INSERT INTO reminders (id, title, notes, due_at, sensitivity, source_entry_id, updated_at)
                VALUES ('rem_direct', '直连提醒', '备注', '2026-12-16T09:00:00+08:00', 'light', ?, ?),
                       ('rem_trans',  '传递提醒', '备注', '2026-12-16T09:00:00+08:00', 'light', NULL, ?)
                """,
                (e_solo["entry_id"], now_str, now_str),
            )
            conn.execute(
                """
                INSERT INTO postcards (id, channel, content, sensitivity, source_entry_id, created_at)
                VALUES ('pc_direct', 'talk', '直连明信片内容', 'light', ?, ?),
                       ('pc_trans',  'talk', '传递明信片内容', 'light', NULL, ?)
                """,
                (e_solo["entry_id"], now_str, now_str),
            )
            conn.execute(
                """
                INSERT INTO conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status, created_at)
                VALUES ('cf_direct', ?, ?, '直接冲突证据', 'light', 'pending', ?),
                       ('cf_trans',  ?, ?, '传递冲突证据', 'light', 'pending', ?)
                """,
                (solo_part_id, other_part_id, now_str, other_part_id, other_part_id, now_str),
            )
            # Multi-hop transitive sensitivity_links
            conn.executemany(
                "INSERT INTO sensitivity_links (source_type, source_id, target_type, target_id) VALUES (?, ?, ?, ?)",
                [
                    ("bookmark", "bm_direct", "bookmark", "bm_trans"),
                    ("entry", e_solo["entry_id"], "reminder", "rem_trans"),
                    ("postcard", "pc_direct", "postcard", "pc_trans"),
                    ("conflict", "cf_direct", "conflict", "cf_trans"),
                ],
            )

        # Sanity pre-check: light surfaces see the content before sealing
        pre_wake = client.post(
            "/api/v1/wake",
            headers=headers,
            json={"mode": "day", "lazy_seal": False},
        ).json()
        assert token_solo_day in pre_wake["rendered_text"]
        assert token_week_day in pre_wake["rendered_text"]
        assert token_mixed_seal in pre_wake["rendered_text"]
        assert pre_wake["alerts"]["conflict_count"] == 2

        pre_hook = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": token_solo_day, "mode": "light"},
        ).json()
        assert pre_hook["total"] == 1

        # === TRIGGER light -> dark via POST /api/v1/mend (DO NOT RUN WORKER!) ===
        for target_eid in (e_solo["entry_id"], e_week["entry_id"], e_mix_seal["entry_id"]):
            r_seal = client.post(
                "/api/v1/mend",
                headers=headers,
                json={
                    "action": "set_sensitivity",
                    "entry_id": target_eid,
                    "sensitivity": "dark",
                },
            )
            assert r_seal.status_code == 200, r_seal.text

        # 1) wake(day) IMMEDIATELY (lazy_seal=False AND lazy_seal=True): zero stale text, zero leakage
        for lazy_flag in (False, True):
            post_wake_light = client.post(
                "/api/v1/wake",
                headers=headers,
                json={"mode": "day", "lazy_seal": lazy_flag},
            ).json()
            rendered = post_wake_light["rendered_text"]
            for secret in (token_solo_day, token_week_day, token_mixed_seal):
                assert secret not in rendered
            # Pure-darkened solo day 2026-12-10 leaves ZERO date stamp
            assert "2026-12-10" not in rendered
            # Remaining light content on mixed day 2026-12-14 is still safely shown!
            assert token_mixed_keep in rendered
            # Linked auxiliary items were ratcheted -> invisible in day mode!
            assert post_wake_light["bookmarks"] == []
            assert post_wake_light["reminders"] == []
            assert post_wake_light["postcards"] == []
            assert post_wake_light["alerts"]["conflict_count"] == 0

        # 2) recall(include_dark=False) returns 0 hits; include_dark=True still finds them
        for secret in (token_solo_day, token_week_day, token_mixed_seal):
            r_rec_light = client.post(
                "/api/v1/recall",
                headers=headers,
                json={"query": secret, "include_dark": False},
            ).json()
            assert r_rec_light["total"] == 0

            r_rec_dark = client.post(
                "/api/v1/recall",
                headers=headers,
                json={"query": secret, "include_dark": True},
            ).json()
            assert r_rec_dark["total"] >= 1

        # 3) POST /recall-hook (mode="light") returns 0 hits; mode="dark" finds it
        hook_light = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": token_solo_day, "mode": "light"},
        ).json()
        assert hook_light["total"] == 0
        assert hook_light["context_text"] == ""

        hook_dark = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": token_solo_day, "mode": "dark"},
        ).json()
        assert hook_dark["total"] == 1
        assert token_solo_day in hook_dark["context_text"]

        # 4) leaf(include_dark=False) returns 404 / zero existence leakage
        r_leaf_entry = client.post(
            "/api/v1/leaf",
            headers=headers,
            json={"action": "get_entry", "entry_id": e_solo["entry_id"], "include_dark": False},
        )
        assert r_leaf_entry.status_code == 404

        r_leaf_doc = client.post(
            "/api/v1/leaf",
            headers=headers,
            json={"action": "get_doc", "doc_id": "diary:2026-12-10", "include_dark": False},
        )
        assert r_leaf_doc.status_code == 404

        r_leaf_list = client.post(
            "/api/v1/leaf",
            headers=headers,
            json={"action": "list_docs", "doc_type": "diary", "include_dark": False},
        ).json()
        assert all(doc["slug"] != "diary:2026-12-10" for doc in r_leaf_list["documents"])

        # 5) export_markdown(include_dark=False) writes zero dark content in light/
        exp_dir = tmp_path / "md_export_s2"
        exp_res = export_markdown(service, exp_dir, include_dark=False)
        assert exp_res["dark"] is None
        assert not (exp_dir / "dark").exists()
        assert not (exp_dir / "light" / "diary" / "2026-12-10.md").exists()
        all_light_md = "\n".join(
            p.read_text(encoding="utf-8") for p in (exp_dir / "light").rglob("*.md")
        )
        for secret in (token_solo_day, token_week_day, token_mixed_seal):
            assert secret not in all_light_md
        assert token_mixed_keep in all_light_md

        # 6) ALL 4 linked tables (direct + transitive) were ratcheted to dark
        def _assert_all_4_tables_dark() -> None:
            with service.db.read_conn() as conn:
                for table in ("bookmarks", "reminders", "postcards", "conflicts"):
                    rows = conn.execute(f"SELECT id, sensitivity FROM {table}").fetchall()
                    assert len(rows) == 2
                    assert all(r["sensitivity"] == "dark" for r in rows), (
                        f"Expected all rows in {table} to be dark: {[dict(r) for r in rows]}"
                    )

        _assert_all_4_tables_dark()

        # 7) Explicit declassify (dark -> light) requires confirm_declassify=True + reason,
        #    and MUST keep ALL 4 linked tables dark (STRICT ONE-WAY RATCHET)!
        r_decl_hidden = client.post(
            "/api/v1/mend",
            headers=headers,
            json={
                "action": "set_sensitivity",
                "entry_id": e_solo["entry_id"],
                "sensitivity": "light",
                "reason": "test",
            },
        )
        assert r_decl_hidden.status_code == 404

        r_decl_no_reason = client.post(
            "/api/v1/mend",
            headers=headers,
            json={
                "action": "set_sensitivity",
                "entry_id": e_solo["entry_id"],
                "sensitivity": "light",
                "confirm_declassify": True,
                "include_dark": True,
            },
        )
        assert r_decl_no_reason.status_code == 400

        r_decl_stage1 = client.post(
            "/api/v1/mend",
            headers=headers,
            json={
                "action": "set_sensitivity",
                "entry_id": e_solo["entry_id"],
                "sensitivity": "light",
                "confirm_declassify": True,
                "reason": "human confirmed declassification",
                "include_dark": True,
            },
        )
        assert r_decl_stage1.status_code == 200
        assert r_decl_stage1.json()["requires_confirmation"] is True

        r_decl_ok = client.post(
            "/api/v1/mend",
            headers=headers,
            json={
                "action": "set_sensitivity",
                "entry_id": e_solo["entry_id"],
                "sensitivity": "light",
                "reason": "human confirmed declassification",
                "confirm_token": r_decl_stage1.json()["confirm_token"],
                "include_dark": True,
            },
        )
        assert r_decl_ok.status_code == 200
        assert r_decl_ok.json()["has_dark"] is False

        # ONE-WAY RATCHET INVARIANT: all 4 linked tables remain 'dark'!
        _assert_all_4_tables_dark()


# ---------------------------------------------------------------------------
# Scenario 3: Offline degradation, Stale Write, patch_entry strictness,
#             30d trash & MCP purge ban vs CLI purge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scenario3_offline_stale_write_patch_trash_and_purge_boundary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise offline LLM failure, stale-write discard, strict patch_entry, 30d trash, and CLI purge."""
    db_path = tmp_path / "scenario3.db"
    auth_token = "e2e-scenario3-main-token-abcdef123456"
    cfg = RosemaryConfig(
        db_path=db_path,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[auth_token],
        backup_monitor_enabled=False,
    )
    failing_llm = _FailingLLMProvider()
    embedder = _DeterministicEmbedProvider("e2e-embed-s3")
    service = RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=failing_llm,
        embed_provider=embedder,
    )
    mcp = create_mcp_server(service)
    app = create_app(service)
    headers = {"Authorization": f"Bearer {auth_token}"}

    t0 = datetime(2026, 12, 16, 10, 0, 0, tzinfo=get_zoneinfo("Asia/Shanghai"))
    t0_str = t0.isoformat(timespec="seconds")
    current_now = [t0_str]
    orig_resolve_now = service._resolve_now
    monkeypatch.setattr(
        service,
        "_resolve_now",
        lambda now=None: orig_resolve_now(current_now[0] if now in (None, "") else now),
    )
    monkeypatch.setattr(http_app_mod, "now_iso", lambda *_a, **_kw: current_now[0])

    # 1. Offline degradation: ink via MCP -> immediately searchable via raw_fallback FTS
    light_off = await _call_mcp_json(
        mcp,
        "ink",
        {
            "target_type": "diary",
            "occurred_start": "2026-12-16T09:00:00+08:00",
            "segments": [
                {
                    "content": "断网降级明区测试词组：青柠苏打水与离线直通检索。",
                    "sensitivity": "light",
                }
            ],
        },
    )
    dark_off = await _call_mcp_json(
        mcp,
        "ink",
        {
            "target_type": "diary",
            "occurred_start": "2026-12-16T09:05:00+08:00",
            "segments": [
                {
                    "content": "OFFLINE_DARK_FAILURE_SECRET：暗区断网派生失败绝不可泄露计数。",
                    "sensitivity": "dark",
                }
            ],
        },
    )

    # Immediately searchable via MCP recall BEFORE worker runs!
    immediate_hit = await _call_mcp_json(mcp, "recall", {"query": "青柠苏打水"})
    assert immediate_hit["total"] == 1
    assert immediate_hit["results"][0]["entry_id"] == light_off["entry_id"]
    assert immediate_hit["results"][0]["source"] == "raw_fallback"

    # Worker fails 3 times with exponential backoff -> derivation_status='failed'
    failing_worker = DerivationWorker(
        service,
        llm_provider=failing_llm,
        embed_provider=embedder,
        base_backoff_seconds=10.0,
    )
    # Remove summary refresh jobs for clean focus on derive_entry retries (or let all fail 3x)
    # Advance through 3 retry rounds (base, +15s, +45s, +100s) using wall-clock-safe base
    drain_base = max(t0, parse_iso(dark_off["created_at"]))
    for delta_sec in (0, 15, 45, 100):
        step_now = (drain_base + timedelta(seconds=delta_sec)).isoformat(timespec="seconds")
        failing_worker.drain(max_jobs=50, now=step_now)

    with service.db.read_conn() as conn:
        l_row = conn.execute(
            "SELECT derivation_status, derivation_attempts, derivation_error FROM entries WHERE id = ?",
            (light_off["entry_id"],),
        ).fetchone()
        d_row = conn.execute(
            "SELECT derivation_status, derivation_attempts, derivation_error FROM entries WHERE id = ?",
            (dark_off["entry_id"],),
        ).fetchone()
        assert l_row["derivation_status"] == "failed"
        assert int(l_row["derivation_attempts"]) == 3
        assert "503" in l_row["derivation_error"]
        assert d_row["derivation_status"] == "failed"
        assert int(d_row["derivation_attempts"]) == 3

    # wake(day) survives failing LLM AND reports ONLY 1 light failure (zero dark failure leak!)
    wake_light_off = await _call_mcp_json(mcp, "wake", {"mode": "day"})
    assert list(wake_light_off.keys()) == ["mode", "rendered_text", "truncated"]
    assert "派生失败 1 条" in wake_light_off["rendered_text"]
    assert "OFFLINE_DARK_FAILURE_SECRET" not in wake_light_off["rendered_text"]
    assert service.wake(mode="day", now=t0_str, lazy_seal=False)["alerts"]["derivation_failed_count"] == 1

    wake_dark_off = await _call_mcp_json(mcp, "wake", {"mode": "night"})
    assert "派生失败 2 条" in wake_dark_off["rendered_text"]
    assert service.wake(mode="night", now=t0_str, lazy_seal=False)["alerts"]["derivation_failed_count"] == 2

    # leaf(derivation_status, include_dark=False) also hides the dark failure
    ds_light = await _call_mcp_json(
        mcp,
        "leaf",
        {"action": "derivation_status", "include_dark": False},
    )
    assert ds_light["counts"]["failed"] == 1
    assert all(item["entry_id"] != dark_off["entry_id"] for item in ds_light["entries"])

    # 2. Stale Write protection during mid-flight concurrent edit
    stale_ink = await _call_mcp_json(
        mcp,
        "ink",
        {
            "target_type": "topic",
            "target_id": "stale-write-check",
            "occurred_start": "2026-12-16T10:10:00+08:00",
            "segments": [{"content": "旧计划：周末去植物园散步。", "sensitivity": "light"}],
        },
    )
    stale_eid = stale_ink["entry_id"]

    stale_base = max(parse_iso("2026-12-16T10:10:10+08:00"), parse_iso(stale_ink["created_at"]))

    def _mutate_entry_mid_flight() -> None:
        service.mend(
            action="edit_entry",
            entry_id=stale_eid,
            expected_version=1,
            segments=[{"seg_id": "seg_1", "content": "新计划：周末改去美术馆看展。", "sensitivity": "light"}],
            reason="mid-flight user edit",
            now=stale_base.isoformat(timespec="seconds"),
        )

    stale_worker = DerivationWorker(
        service,
        llm_provider=_MidFlightMutatingLLMProvider(_mutate_entry_mid_flight),
        embed_provider=embedder,
    )
    # Run the v1 derive job (mid-flight mutates entry to v2) -> MUST discard stale v1 result!
    stale_outcome = stale_worker.run_once(now=(stale_base + timedelta(seconds=1)).isoformat(timespec="seconds"))
    assert stale_outcome is not None
    assert stale_outcome["status"] == "done"
    assert stale_outcome["outcome"]["action"] == "stale_discarded"
    assert stale_outcome["outcome"]["reason"] == "version_changed_during_compute"

    with service.db.read_conn() as conn:
        parts_after_stale = [
            r["content"]
            for r in conn.execute("SELECT content FROM parts WHERE entry_id = ?", (stale_eid,)).fetchall()
        ]
        assert all("STALE_V1_DERIVED_RESULT" not in c for c in parts_after_stale)
        assert any("美术馆" in c for c in parts_after_stale)

    # Drain the v2 job -> derives cleanly with embeddings!
    v2_outcomes = stale_worker.drain(max_jobs=10, now=(stale_base + timedelta(seconds=5)).isoformat(timespec="seconds"))
    assert any(
        o["job_type"] == "derive_entry"
        and o["status"] == "done"
        and o["outcome"]["action"] == "derived"
        and o["outcome"]["version"] == 2
        for o in v2_outcomes
    )

    # 3. patch_entry strictness on boot:rules (exact succeeds; 0-match & 2-match atomic rollback)
    boot_ink = await _call_mcp_json(
        mcp,
        "ink",
        {
            "target_type": "boot",
            "target_id": "boot:rules",
            "author": "human_edit",
            "occurred_start": "2026-12-16T10:15:00+08:00",
            "segments": [
                {
                    "content": "规矩一：保持简洁。\n重复项测试：苹果。\n再次出现：苹果。\n规矩二：写完必测。",
                    "sensitivity": "light",
                }
            ],
        },
    )
    boot_eid = boot_ink["entry_id"]

    # Exact 1-match succeeds -> v2
    patch_ok = await _call_mcp_json(
        mcp,
        "mend",
        {
            "action": "patch_entry",
            "entry_id": boot_eid,
            "expected_version": 1,
            "patches": [{"old_text": "保持简洁", "new_text": "保持简洁清晰"}],
            "reason": "clarify rule 1",
        },
    )
    assert patch_ok["version"] == 2

    # 0-match in second patch rolls back entire transaction (first patch must NOT apply!)
    with pytest.raises(ToolError, match="patch_no_match"):
        await mcp.call_tool(
            "mend",
            {
                "action": "patch_entry",
                "entry_id": boot_eid,
                "expected_version": 2,
                "patches": [
                    {"old_text": "写完必测", "new_text": "SHOULD_ROLLBACK_ZERO"},
                    {"old_text": "不存在的文本片段", "new_text": "任意替换"},
                ],
            },
        )

    # 2-match in second patch rolls back entire transaction (first patch must NOT apply!)
    with pytest.raises(ToolError, match="patch_ambiguous_match"):
        await mcp.call_tool(
            "mend",
            {
                "action": "patch_entry",
                "entry_id": boot_eid,
                "expected_version": 2,
                "patches": [
                    {"old_text": "写完必测", "new_text": "SHOULD_ROLLBACK_TWO"},
                    {"old_text": "苹果", "new_text": "雪梨"},
                ],
            },
        )

    boot_after = await _call_mcp_json(mcp, "leaf", {"action": "get_entry", "entry_id": boot_eid})
    assert boot_after["entry"]["version"] == 2
    boot_text = boot_after["entry"]["segments"][0]["content"]
    assert "保持简洁清晰" in boot_text
    assert "写完必测" in boot_text
    assert "SHOULD_ROLLBACK_ZERO" not in boot_text
    assert "SHOULD_ROLLBACK_TWO" not in boot_text
    assert boot_text.count("苹果") == 2

    # 4. 30d trash -> light-only wake alert -> restore keeps embeddings untouched ->
    #    MCP purge rejected -> CLI purge wipes all traces cleanly
    healthy_worker = DerivationWorker(service, llm_provider=RuleBasedLLMProvider(), embed_provider=embedder)
    t_light = await _call_mcp_json(
        mcp,
        "ink",
        {
            "target_type": "topic",
            "target_id": "trash-verify",
            "occurred_start": "2026-12-16T10:20:00+08:00",
            "segments": [{"content": "回收站明区测试条目：松针茶与木质桌面。", "sensitivity": "light"}],
        },
    )
    t_dark = await _call_mcp_json(
        mcp,
        "ink",
        {
            "target_type": "topic",
            "target_id": "trash-verify-dark",
            "occurred_start": "2026-12-16T10:21:00+08:00",
            "segments": [{"content": "TRASH_DARK_ITEM_SECRET：暗区回收站测试条目。", "sensitivity": "dark"}],
        },
    )
    trash_drain_now = max(
        parse_iso("2026-12-16T10:22:00+08:00"),
        parse_iso(t_dark["created_at"]),
    ).isoformat(timespec="seconds")
    healthy_worker.drain(max_jobs=50, now=trash_drain_now)

    # Capture exact embeddings before soft_delete
    with service.db.read_conn() as conn:
        emb_before = conn.execute(
            """
            SELECT pe.part_id, pe.model_name, pe.dim, pe.vector
            FROM part_embeddings pe
            JOIN parts p ON p.id = pe.part_id
            WHERE p.entry_id = ?
            ORDER BY pe.part_id ASC
            """,
            (t_light["entry_id"],),
        ).fetchall()
        assert len(emb_before) >= 1
        emb_snapshot = [(r["part_id"], r["model_name"], int(r["dim"]), bytes(r["vector"])) for r in emb_before]

    # Soft-delete both light & dark entries
    del_now = "2026-12-16T11:00:00+08:00"
    current_now[0] = del_now
    del_light = await _call_mcp_json(
        mcp,
        "mend",
        {"action": "soft_delete", "entry_id": t_light["entry_id"], "reason": "test trash"},
    )
    await _call_mcp_json(
        mcp,
        "mend",
        {
            "action": "soft_delete",
            "entry_id": t_dark["entry_id"],
            "reason": "test dark trash",
            "include_dark": True,
        },
    )
    assert del_light["purge_after"].startswith("2027-01-15")  # +30d

    # wake(day) trash alert counts ONLY light (1), never dark (2)
    wake_trash_light = await _call_mcp_json(mcp, "wake", {"mode": "day"})
    assert list(wake_trash_light.keys()) == ["mode", "rendered_text", "truncated"]
    assert "回收站现有 1 条，最早 30 天后清理" in wake_trash_light["rendered_text"]
    wake_trash_light_full = service.wake(mode="day", now=del_now, lazy_seal=False)
    assert wake_trash_light_full["alerts"]["trash"]["count"] == 1
    assert wake_trash_light_full["alerts"]["trash"]["earliest_days_remaining"] == 30

    wake_trash_dark = await _call_mcp_json(mcp, "wake", {"mode": "night"})
    assert "回收站现有 2 条" in wake_trash_dark["rendered_text"]
    assert service.wake(mode="night", now=del_now, lazy_seal=False)["alerts"]["trash"]["count"] == 2

    # Soft-deleted entry is invisible in recall
    assert (await _call_mcp_json(mcp, "recall", {"query": "松针茶"}))["total"] == 0

    # Restore light entry -> searchable again AND embeddings untouched (zero recompute!)
    embed_calls_before_restore = len(embedder.calls)
    current_now[0] = "2026-12-16T11:05:00+08:00"
    await _call_mcp_json(
        mcp,
        "mend",
        {"action": "restore", "entry_id": t_light["entry_id"]},
    )
    assert len(embedder.calls) == embed_calls_before_restore
    assert (await _call_mcp_json(mcp, "recall", {"query": "松针茶"}))["total"] == 1

    with service.db.read_conn() as conn:
        emb_after = conn.execute(
            """
            SELECT pe.part_id, pe.model_name, pe.dim, pe.vector
            FROM part_embeddings pe
            JOIN parts p ON p.id = pe.part_id
            WHERE p.entry_id = ?
            ORDER BY pe.part_id ASC
            """,
            (t_light["entry_id"],),
        ).fetchall()
        emb_after_snapshot = [(r["part_id"], r["model_name"], int(r["dim"]), bytes(r["vector"])) for r in emb_after]
        assert emb_after_snapshot == emb_snapshot

    # MCP mend(action="purge") MUST be rejected (Pydantic Literal rejects 'purge')!
    with pytest.raises(ToolError, match=r"purge_not_allowed|literal_error|validation error"):
        await mcp.call_tool("mend", {"action": "purge", "entry_id": t_light["entry_id"]})

    # HTTP REST /api/v1/mend(action="purge") MUST also be rejected with 403!
    with TestClient(app) as client:
        r_http_purge = client.post(
            "/api/v1/mend",
            headers=headers,
            json={"action": "purge", "entry_id": t_light["entry_id"]},
        )
        assert r_http_purge.status_code == 403
        assert r_http_purge.json()["error"]["code"] == "purge_not_allowed"

    # CLI `rosemary purge` without --yes refuses (exit code 2)
    rc_no_yes = cli_main(["--db", str(db_path), "purge", "--entry-id", t_light["entry_id"]])
    assert rc_no_yes == 2
    capsys.readouterr()

    # CLI `rosemary purge --entry-id ... --yes` wipes entry/parts/fts/embeddings/revisions cleanly!
    part_ids_to_wipe = [pid for pid, _, _, _ in emb_snapshot]
    rc_yes = cli_main(["--db", str(db_path), "purge", "--entry-id", t_light["entry_id"], "--yes"])
    assert rc_yes == 0
    purge_out = json.loads(capsys.readouterr().out)
    assert purge_out["purged"] is True
    assert purge_out["entry_id"] == t_light["entry_id"]

    with service.db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM entries WHERE id = ?", (t_light["entry_id"],)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM parts WHERE entry_id = ?", (t_light["entry_id"],)).fetchone()[0] == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM entry_revisions WHERE entry_id = ?", (t_light["entry_id"],)).fetchone()[0]
            == 0
        )
        placeholders = ",".join("?" for _ in part_ids_to_wipe)
        assert (
            conn.execute(f"SELECT COUNT(*) FROM parts_fts WHERE part_id IN ({placeholders})", part_ids_to_wipe).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                f"SELECT COUNT(*) FROM part_embeddings WHERE part_id IN ({placeholders})", part_ids_to_wipe
            ).fetchone()[0]
            == 0
        )


# ---------------------------------------------------------------------------
# Scenario 4: 48h backup alert lifecycle, hot backup endpoint + log redaction,
#             and synthetic OB migration end-to-end
# ---------------------------------------------------------------------------


def test_scenario4_backup_lifecycle_redaction_and_ob_migration_e2e(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify 48h backup alert -> hot snapshot download -> log redaction -> alert clear + full OB migration E2E."""
    # ----- Part A: 48h Backup Alert Lifecycle + Hot Backup Endpoint + Log Redaction -----
    main_token = "e2e-s4-main-token-1111222233334444"
    backup_token = "e2e-s4-isolated-backup-token-0123456789abcdef0123456789"  # > 32 bytes
    snap_temp_dir = tmp_path / "backup_tmp"

    cfg_a = RosemaryConfig(
        db_path=tmp_path / "scenario4_backup.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[main_token],
        backup_monitor_enabled=True,
        backup_alert_hours=48,
        backup_endpoint_enabled=True,
        backup_token=backup_token,
    )
    svc_a = RosemaryService(cfg_a, tokenizer=ChineseTokenizer(isolated=True))
    logger, log_handler = _make_logger("test.phase6.s4.access")
    app_a = create_app(svc_a, access_logger=logger, backup_temp_dir=snap_temp_dir)
    main_headers = {"Authorization": f"Bearer {main_token}"}

    # Seed data and simulate last successful backup 75 hours (>48h, 3 days) ago
    svc_a.ink(
        "diary",
        [{"content": "热备份快照完整性校验样本内容。", "sensitivity": "light"}],
        occurred_start="2026-12-15T18:00:00+08:00",
    )
    real_now = datetime.now(get_zoneinfo("Asia/Shanghai"))
    stale_backup_ts = (real_now - timedelta(hours=75)).isoformat(timespec="seconds")
    svc_a.record_backup_success(now=stale_backup_ts)

    with TestClient(app_a) as client:
        # 1. Before snapshot: wake shows 48h overdue warning
        wake_overdue = client.post(
            "/api/v1/wake",
            headers=main_headers,
            json={"mode": "day"},
        ).json()
        assert wake_overdue["alerts"]["backup"]["overdue"] is True
        expected_warning = "⚠ 已连续 3 天未成功备份，请检查"
        assert wake_overdue["alerts"]["backup"]["warning"] == expected_warning
        assert expected_warning in wake_overdue["alerts"]["messages"]
        assert expected_warning in wake_overdue["dynamic_text"]

        # 2. Backup endpoint rejects main token & rejects query-param token
        r_wrong_tok = client.get(
            "/api/backup/v1/snapshot",
            headers={"Authorization": f"Bearer {main_token}"},
        )
        assert r_wrong_tok.status_code == 401

        r_query_tok = client.get(f"/api/backup/v1/snapshot?token={backup_token}")
        assert r_query_tok.status_code == 401

        # 3. Valid Bearer backup download -> verify Cache-Control, X-Backup-SHA256, PRAGMA integrity_check, temp cleanup
        r_snap = client.get(
            "/api/backup/v1/snapshot",
            headers={"Authorization": f"Bearer {backup_token}"},
        )
        assert r_snap.status_code == 200
        assert r_snap.headers.get("cache-control") == "no-store"
        header_sha = r_snap.headers.get("x-backup-sha256")
        assert header_sha
        snap_bytes = r_snap.content
        assert hashlib.sha256(snap_bytes).hexdigest() == header_sha

        downloaded_path = tmp_path / "downloaded_snapshot.db"
        downloaded_path.write_bytes(snap_bytes)
        assert verify_sqlite_integrity(downloaded_path) == "ok"

        snap_conn = sqlite3.connect(str(downloaded_path))
        try:
            assert snap_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            row_cnt = snap_conn.execute(
                "SELECT COUNT(*) FROM entries WHERE raw_segments_json LIKE '%热备份快照完整性校验样本%'"
            ).fetchone()[0]
            assert row_cnt == 1
        finally:
            snap_conn.close()

        # Temporary snapshot file deleted in finally / background cleanup
        assert not list(snap_temp_dir.glob("*"))

        # Access log strictly redacts both backup_token and main_token to ***
        joined_logs = "\n".join(log_handler.messages)
        assert "***" in joined_logs
        assert backup_token not in joined_logs
        assert main_token not in joined_logs

        # 4. Subsequent wake immediately clears the 48h warning!
        wake_cleared = client.post(
            "/api/v1/wake",
            headers=main_headers,
            json={"mode": "day"},
        ).json()
        assert wake_cleared["alerts"]["backup"]["overdue"] is False
        assert wake_cleared["alerts"]["backup"]["warning"] is None
        assert "未成功备份" not in wake_cleared["rendered_text"]

    # ----- Part B: Synthetic OB Migration End-to-End -----
    ob_now = "2026-12-16T12:00:00+08:00"
    long_topic_body = (
        "# 第一章 背景与目标\n"
        + ("这是一段超过八百字的专题长文，用于端到端验证迁移队列优先级与异步拆分保护机制。" * 18)
        + "\n\n# 第二章 实施细则\n"
        + ("第二章继续记录具体架构选型、索引方案与上线回滚演练步骤，确保搜索可命中。" * 18)
    )
    assert len(long_topic_body) > 800

    synthetic_ob = [
        # Pinned light profile
        {
            "id": "e2e_pin_profile",
            "kind": "pinned",
            "title": "个人简介",
            "content": "喜欢手冲咖啡与简洁本地工具。",
            "sensitivity": "light",
            "created_at": "2026-08-01T10:00:00+08:00",
        },
        # Pinned light code rules
        {
            "id": "e2e_pin_code",
            "kind": "pinned",
            "tags": ["code_rules"],
            "title": "写代码习惯",
            "content": "所有测试必须落在临时目录，保持仓库零残留。",
            "sensitivity": "light",
            "created_at": "2026-08-02T10:00:00+08:00",
        },
        # Pinned dark intimate
        {
            "id": "e2e_pin_dark",
            "kind": "pinned",
            "title": "私密底色",
            "content": "OB_E2E_DARK_BOOT_MARKER：私密偏好仅进暗区开机本。",
            "sensitivity": "dark",
            "created_at": "2026-08-03T10:00:00+08:00",
        },
        # Topic (>800 chars -> triggers async LLM split job in split_mode="llm"!)
        {
            "id": "e2e_topic_long",
            "kind": "project",
            "project": "Phoenix Migration",
            "title": "Phoenix 长架构文档",
            "content": long_topic_body,
            "sensitivity": "light",
            "created_at": "2026-11-25T15:00:00+08:00",
        },
        # Diary <= 35d (2026-12-10, 6 days ago -> gets summary job!)
        {
            "id": "e2e_diary_recent_light",
            "kind": "diary",
            "title": "近周咖啡记录",
            "content": "OB_RECENT_LIGHT_ANCHOR：十二月十日去独立书店买了新钢笔。",
            "sensitivity": "light",
            "keep_longer": True,
            "created_at": "2026-12-10T16:00:00+08:00",
        },
        # Diary > 35d (2026-09-15, ~92 days ago -> NO summary rows/jobs even after wake!)
        {
            "id": "e2e_diary_old_light",
            "kind": "diary",
            "title": "中秋前散步",
            "content": "OB_OLD_35D_ANCHOR：九月中旬在西湖断桥看了晚霞与桂花。",
            "sensitivity": "light",
            "created_at": "2026-09-15T18:00:00+08:00",
        },
        # Sealed bucket (even with light tag -> conservatively forced dark!)
        {
            "id": "e2e_sealed_bucket",
            "kind": "diary",
            "status": "sealed",
            "title": "封存旧忆",
            "content": "OB_SEALED_SECRET_E2E：封存桶必须保守落暗区。",
            "sensitivity": "light",
            "created_at": "2026-12-08T22:00:00+08:00",
        },
        # Superseded bucket -> marked parts.superseded_at on import
        {
            "id": "e2e_superseded_bucket",
            "kind": "diary",
            "status": "superseded",
            "title": "旧联系方式",
            "content": "OB_SUPERSEDED_E2E：曾经用过的旧办公室座机号码。",
            "sensitivity": "light",
            "created_at": "2026-07-05T11:00:00+08:00",
            "superseded_at": "2026-10-01T11:00:00+08:00",
        },
        # Ambiguous bucket (unknown kind + no timestamp -> conservatively forced dark!)
        {
            "id": "e2e_ambiguous_bucket",
            "kind": "unclassified_misc",
            "title": "分类模糊片段",
            "content": "OB_AMBIGUOUS_SECRET_E2E：模糊碎片保守默认落暗区。",
        },
    ]

    ob_json_path = tmp_path / "synthetic_ob.json"
    ob_json_path.write_text(json.dumps(synthetic_ob, ensure_ascii=False, indent=2), encoding="utf-8")

    mig_db_path = tmp_path / "scenario4_migrated.db"

    # 1. Dry-Run via CLI (must NOT create DB!)
    rc_dry = cli_main(
        [
            "--db",
            str(mig_db_path),
            "migrate-ob",
            "--source",
            str(ob_json_path),
            "--dry-run",
            "--split-mode",
            "llm",
            "--now",
            ob_now,
        ]
    )
    assert rc_dry == 0
    dry_report = json.loads(capsys.readouterr().out)
    assert not mig_db_path.exists()
    assert dry_report["dry_run"] is True
    assert dry_report["total_buckets"] == 9
    assert dry_report["sensitivity_counts"]["conservative_dark"] == 2  # sealed + ambiguous
    assert dry_report["estimated_derivation"]["estimated_llm_split_jobs"] == 1
    assert dry_report["estimated_derivation"]["older_than_35d_diary_days"] == 3  # 2026-09-15, 2026-07-05 & 1970-01-01 undated fallback

    # 2. Execute migration in split_mode="llm" with FakeEmbedProvider
    cfg_m = RosemaryConfig(
        db_path=mig_db_path,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        backup_monitor_enabled=False,
    )
    llm_m = RuleBasedLLMProvider()
    embed_m = _DeterministicEmbedProvider("e2e-embed-ob")
    svc_m = RosemaryService(
        cfg_m,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm_m,
        embed_provider=embed_m,
    )
    res_m1 = run_ob_migration(
        svc_m,
        ob_json_path,
        split_mode="llm",
        skip_superseded=False,
        embed_provider=embed_m,
        embed_batch_size=4,
        now=ob_now,
    )
    assert res_m1["imported"] == 9
    assert res_m1["deduplicated"] == 0
    assert res_m1["llm_derive_jobs_enqueued"] == 1
    assert res_m1["rule_direct_entries"] == 8
    assert res_m1["superseded_marked"] == 1
    assert res_m1["job_priority"] == 10
    assert res_m1["skip_conflict_check"] is True
    assert "2026-12-10" in res_m1["recent_35d_summary_days"]
    assert "2026-09-15" in res_m1["older_diary_days_no_summary"]

    # Verify queue protection BEFORE draining worker: ALL jobs have priority=10 & skip_conflict_check=True
    with svc_m.db.read_conn() as conn:
        pending_jobs = conn.execute("SELECT job_type, priority, payload_json FROM jobs").fetchall()
        assert len(pending_jobs) >= 2
        job_types = {j["job_type"] for j in pending_jobs}
        assert "derive_entry" in job_types
        assert "refresh_summary" in job_types
        for j in pending_jobs:
            assert int(j["priority"]) == 10
            payload = json.loads(j["payload_json"])
            assert payload.get("skip_conflict_check") is True

        # >35d diaries have ZERO summary rows
        old_summaries = conn.execute(
            "SELECT COUNT(*) FROM summaries WHERE period_key IN ('2026-09-15', '2026-07-05')"
        ).fetchone()[0]
        assert old_summaries == 0

    # 3. Idempotent re-run -> 0 imported, 9 deduplicated
    res_m2 = run_ob_migration(
        svc_m,
        ob_json_path,
        split_mode="llm",
        skip_superseded=False,
        embed_provider=embed_m,
        embed_batch_size=4,
        now=ob_now,
    )
    assert res_m2["imported"] == 0
    assert res_m2["deduplicated"] == 9

    # 4. Drain worker & verify wake(day / night / code), recall, and export_markdown
    worker_m = DerivationWorker(svc_m, llm_provider=llm_m, embed_provider=embed_m)
    drained_m = worker_m.drain(max_jobs=100, now=ob_now)
    assert len(drained_m) >= 2
    assert all(item["status"] == "done" for item in drained_m)

    wake_m_light = svc_m.wake(mode="day", now=ob_now, lazy_seal=True)
    assert "手冲咖啡" in wake_m_light["rendered_text"]
    assert "OB_RECENT_LIGHT_ANCHOR" in wake_m_light["rendered_text"]
    for dark_leak in ("OB_E2E_DARK_BOOT_MARKER", "OB_SEALED_SECRET_E2E", "OB_AMBIGUOUS_SECRET_E2E"):
        assert dark_leak not in wake_m_light["rendered_text"]
    # Sealed-only day 2026-12-08 must NOT leak date stamp into day mode!
    assert "2026-12-08" not in wake_m_light["rendered_text"]

    # Even AFTER wake(lazy_seal=True), >35d OB diaries & undated fallback STILL have ZERO summary rows!
    with svc_m.db.read_conn() as conn:
        old_summaries_after_wake = conn.execute(
            "SELECT COUNT(*) FROM summaries WHERE period_key IN ('2026-09-15', '2026-07-05', '1970-01-01')"
        ).fetchone()[0]
        assert old_summaries_after_wake == 0

    wake_m_dark = svc_m.wake(mode="night", now=ob_now, lazy_seal=True)
    assert "OB_E2E_DARK_BOOT_MARKER" in wake_m_dark["rendered_text"]
    assert "OB_SEALED_SECRET_E2E" in wake_m_dark["rendered_text"]
    # Undated ambiguous bucket does NOT pollute today's wake(night); it is stored under 1970-01-01 and recallable with include_dark=True.
    assert "OB_AMBIGUOUS_SECRET_E2E" not in wake_m_dark["rendered_text"]
    ambig_hit = svc_m.recall("OB_AMBIGUOUS_SECRET_E2E", include_dark=True)
    assert ambig_hit["total"] >= 1
    assert ambig_hit["results"][0]["diary_date"] == "1970-01-01"

    wake_m_code = svc_m.wake(mode="code", now=ob_now)
    assert "所有测试必须落在临时目录" in wake_m_code["rendered_text"]
    assert any(t["slug"] == "topic:phoenix-migration" for t in wake_m_code["topics"])
    assert "OB_E2E_DARK_BOOT_MARKER" not in wake_m_code["rendered_text"]

    # Recall checks: >35d old diary searchable, long >800 topic searchable, superseded filtered, dark isolated
    old_diary_hit = svc_m.recall("西湖断桥", include_dark=False)
    assert old_diary_hit["total"] >= 1
    assert any(h["diary_date"] == "2026-09-15" for h in old_diary_hit["results"])

    long_topic_hit = svc_m.recall("上线回滚演练步骤", include_dark=False)
    assert long_topic_hit["total"] >= 1
    assert any(h["doc_slug"] == "topic:phoenix-migration" for h in long_topic_hit["results"])

    assert svc_m.recall("OB_SUPERSEDED_E2E", include_superseded=False)["total"] == 0
    assert svc_m.recall("OB_SUPERSEDED_E2E", include_superseded=True)["total"] == 1

    assert svc_m.recall("OB_SEALED_SECRET_E2E", include_dark=False)["total"] == 0
    assert svc_m.recall("OB_SEALED_SECRET_E2E", include_dark=True)["total"] == 1
    assert svc_m.recall("OB_AMBIGUOUS_SECRET_E2E", include_dark=False)["total"] == 0
    assert svc_m.recall("OB_AMBIGUOUS_SECRET_E2E", include_dark=True)["total"] == 1

    # Export Markdown checks (light/ strictly isolated from dark/)
    exp_m_dir = tmp_path / "ob_export_md"
    exp_m_res = export_markdown(svc_m, exp_m_dir, include_dark=True)
    assert exp_m_res["light"]["total_files"] >= 4
    assert exp_m_res["dark"] is not None and exp_m_res["dark"]["total_files"] >= 3

    light_blob = "\n".join(p.read_text(encoding="utf-8") for p in (exp_m_dir / "light").rglob("*.md"))
    dark_blob = "\n".join(p.read_text(encoding="utf-8") for p in (exp_m_dir / "dark").rglob("*.md"))
    for dark_secret in ("OB_E2E_DARK_BOOT_MARKER", "OB_SEALED_SECRET_E2E", "OB_AMBIGUOUS_SECRET_E2E"):
        assert dark_secret not in light_blob
        assert dark_secret in dark_blob
    assert "OB_OLD_35D_ANCHOR" in light_blob
    assert "OB_RECENT_LIGHT_ANCHOR" in light_blob
