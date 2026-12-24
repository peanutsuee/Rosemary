"""Stage 2 v1.1 Retrieval & /recall-hook 5-Step Pipeline Tests:
- Cross-topic `cues` vector fusion (`part_cue_embeddings`) + max-pooling same-card dedup + model isolation
- `allow_resurface=0` active lookup via `recall` vs exclusion from `/recall-hook` (incl. date_hint) and `flashback`
- Uncalibrated Embedding model downgrade guard (rerank-only, zero standalone vector admission)
- `/recall-hook` 5-step pipeline:
  1. Zero-vector preference/taboo notes with strict light/dark isolation
  2. Short/coreferential query completion via `recent_turns` (LLM rewrite + safe concat fallback)
  3. Broad candidate retrieval + date_hint
  4. Companion LLM gate (pass / reject-all / timeout fallback / error fallback / dark no-external isolation)
  5. Per-item <=120 char truncation, anti-paraphrase notice, non-blocking `recall_logs` (incl. 0-recall) & 30d purge
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import RECALL_HOOK_NOTICE, create_app
from rosemary.providers import RuleBasedLLMProvider, pack_vector
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "v11_s2.db",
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


class _SemanticAxisEmbedder:
    """Deterministic 4-D topic-axis embedder for clean vector & cue-vector tests."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.calls: list[list[str]] = []

    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        if any(k in t for k in ("关西", "日本", "旅行", "kansai", "kyoto")):
            return [1.0, 0.0, 0.0, 0.0]
        if any(k in t for k in ("咖啡", "拿铁", "coffee", "latte")):
            return [0.0, 1.0, 0.0, 0.0]
        if any(k in t for k in ("钢琴", "音乐", "piano")):
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vec(t) for t in texts]


class _CueSplitLLM(RuleBasedLLMProvider):
    def __init__(self, cues_by_needle: dict[str, list[str]]) -> None:
        super().__init__()
        self.cues_by_needle = cues_by_needle

    def split_segment_with_cues(self, content: str, *, context_hint: str = "") -> list[dict[str, Any]]:
        for needle, cues in self.cues_by_needle.items():
            if needle in content:
                return [{"content": content.strip(), "cues": list(cues)}]
        return [{"content": content.strip(), "cues": []}]


class _FakeGateLLM:
    """Controllable test double for companion gate & short-query rewriter."""

    def __init__(
        self,
        *,
        select_fn: Any = None,
        rewrite_fn: Any = None,
        gate_exc: Exception | None = None,
        rewrite_exc: Exception | None = None,
    ) -> None:
        self.select_fn = select_fn
        self.rewrite_fn = rewrite_fn
        self.gate_exc = gate_exc
        self.rewrite_exc = rewrite_exc
        self.gate_calls: list[dict[str, Any]] = []
        self.rewrite_calls: list[dict[str, Any]] = []

    def gate_recall_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        limit: int = 2,
        recent_turns: list[str] | None = None,
        timeout: float = 6.0,
    ) -> list[str]:
        self.gate_calls.append(
            {
                "query": query,
                "candidate_ids": [c["part_id"] for c in candidates],
                "limit": limit,
                "recent_turns": recent_turns,
                "timeout": timeout,
            }
        )
        if self.gate_exc is not None:
            raise self.gate_exc
        if self.select_fn is not None:
            return list(self.select_fn(query, candidates, limit))
        return [c["part_id"] for c in candidates[:limit]]

    def rewrite_short_query(
        self,
        query: str,
        recent_turns: list[str],
        *,
        timeout: float = 4.0,
    ) -> str:
        self.rewrite_calls.append(
            {"query": query, "recent_turns": list(recent_turns), "timeout": timeout}
        )
        if self.rewrite_exc is not None:
            raise self.rewrite_exc
        if self.rewrite_fn is not None:
            return str(self.rewrite_fn(query, recent_turns))
        return query


# ---------------------------------------------------------------------------
# 1. Cross-topic cues vector recall, max-pooling same-card dedup & dark cleanup
# ---------------------------------------------------------------------------


def test_cues_vector_fusion_dedup_model_isolation_and_dark_cleanup(tmp_path: Path) -> None:
    embedder = _SemanticAxisEmbedder("bge-m3")  # calibrated at 0.45
    cue_llm = _CueSplitLLM(
        {
            "木质茶杯": ["日本旅行计划", "关西自由行"],  # cues sit on axis 0 (travel), content sits on axis 3 (other)
            "手冲滤纸": ["拿铁器具"],
        }
    )
    svc = _make_service(
        tmp_path,
        allow_external_dark_derivation=False,
        llm_provider=cue_llm,
        embed_provider=embedder,
    )

    e_cup = svc.ink(
        "diary",
        [{"content": "整理柜子时翻出一个旧木质茶杯", "sensitivity": "light"}],
        occurred_start="2026-11-10T10:00:00+08:00",
        server_received_at="2026-11-10T10:05:00+08:00",
        enqueue_summary=False,
    )
    e_coffee = svc.ink(
        "diary",
        [{"content": "下午买了一盒手冲滤纸准备试试新豆子", "sensitivity": "light"}],
        occurred_start="2026-11-11T10:00:00+08:00",
        server_received_at="2026-11-11T10:05:00+08:00",
        enqueue_summary=False,
    )
    worker = DerivationWorker(svc)
    worker.drain(now="2026-11-11T10:10:00+08:00")

    # Insert a false cue vector under a DIFFERENT model name on e_coffee -> must NOT match under bge-m3
    with svc.db.write_tx() as conn:
        coffee_pid = conn.execute(
            "SELECT id FROM parts WHERE entry_id = ?", (e_coffee["entry_id"],)
        ).fetchone()["id"]
        conn.execute(
            """
            INSERT INTO part_cue_embeddings (part_id, cue_index, model_name, dim, vector)
            VALUES (?, 9, 'other-model-x', 4, ?)
            """,
            (coffee_pid, pack_vector([1.0, 0.0, 0.0, 0.0])),
        )

    # Query "kansai" has ZERO lexical overlap with "木质茶杯" and ZERO content-vector overlap,
    # yet matches BOTH cues on axis 0 -> surfaces e_cup ONCE (deduplicated!) via cue_vector!
    res = svc.recall("kansai", mode="hybrid", limit=5)
    assert res["vector_calibrated"] is True
    assert res["total"] == 1
    hit = res["results"][0]
    assert hit["entry_id"] == e_cup["entry_id"]
    assert "cue_vector" in hit["matched_via"]
    assert "vector" in hit["matched_via"]
    assert hit["vector_similarity"] == pytest.approx(1.0)
    assert hit["cues"] == ["日本旅行计划", "关西自由行"]

    # set_sensitivity(light -> dark) with allow_external_dark_derivation=False cleans part & cue vectors
    svc.mend("set_sensitivity", entry_id=e_cup["entry_id"], sensitivity="dark", now="2026-11-12T10:00:00+08:00")
    with svc.db.read_conn() as conn:
        cup_pid = conn.execute("SELECT id FROM parts WHERE entry_id = ?", (e_cup["entry_id"],)).fetchone()["id"]
        assert conn.execute("SELECT COUNT(*) FROM part_cue_embeddings WHERE part_id = ?", (cup_pid,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM part_embeddings WHERE part_id = ?", (cup_pid,)).fetchone()[0] == 0


# ---------------------------------------------------------------------------
# 2. allow_resurface=0: recall allowed, flashback & /recall-hook (incl. date_hint) blocked
# ---------------------------------------------------------------------------


def test_allow_resurface_blocks_hook_date_hint_and_flashback_but_allows_recall(tmp_path: Path) -> None:
    token = "resurf-tok-123"
    svc = _make_service(tmp_path, auth_tokens=[token])

    e_muted = svc.ink(
        "diary",
        [{"content": "沉重旧事：那次医院陪护的深夜，不想被主动弹窗", "sensitivity": "light", "allow_resurface": False}],
        occurred_start="2026-11-15T22:00:00+08:00",
        server_received_at="2026-11-15T22:05:00+08:00",
        enqueue_summary=False,
    )
    e_ok = svc.ink(
        "diary",
        [{"content": "开心旧事：那天在海边放烟花喝汽水", "sensitivity": "light"}],
        occurred_start="2026-11-16T20:00:00+08:00",
        server_received_at="2026-11-16T20:05:00+08:00",
        enqueue_summary=False,
    )

    # 1. Explicit recall(hybrid & exact) CAN actively look up allow_resurface=0
    r_hybrid = svc.recall("医院陪护", mode="hybrid")
    assert r_hybrid["total"] == 1
    assert r_hybrid["results"][0]["entry_id"] == e_muted["entry_id"]
    assert r_hybrid["results"][0]["allow_resurface"] is False

    r_exact = svc.recall("医院陪护", mode="exact")
    assert r_exact["total"] == 1

    # 2. Flashback MUST NEVER sample allow_resurface=0 (even across many seeds)
    for seed in range(10):
        fb = svc.recall(mode="flashback", flashback_seed=seed, limit=5, now="2026-12-15T12:00:00+08:00")
        fb_eids = [h["entry_id"] for h in fb["results"]]
        assert e_muted["entry_id"] not in fb_eids
        assert fb_eids == [e_ok["entry_id"]]

    # 3. /recall-hook excludes allow_resurface=0 in BOTH main retrieval and explicit date_hint supplement!
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        resp_kw = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "医院陪护", "now": "2026-12-15T12:00:00+08:00"},
        )
        assert resp_kw.status_code == 200
        assert resp_kw.json()["results"] == []

        resp_date = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "2026-11-15 发生了什么", "now": "2026-12-15T12:00:00+08:00"},
        )
        assert resp_date.status_code == 200
        assert resp_date.json()["date_hint"] == "2026-11-15"
        assert resp_date.json()["results"] == []

        # Toggling allow_resurface=True via mend immediately restores surfacing!
        svc.mend("set_resurface", entry_id=e_muted["entry_id"], allow_resurface=True)
        resp_after = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "医院陪护", "now": "2026-12-15T12:00:00+08:00"},
        )
        assert resp_after.json()["total"] == 1
        assert resp_after.json()["results"][0]["entry_id"] == e_muted["entry_id"]


# ---------------------------------------------------------------------------
# 3. Uncalibrated Embedding Downgrade Guard (recall & /recall-hook unified)
# ---------------------------------------------------------------------------


def test_uncalibrated_embedding_model_reranks_only_and_never_admits_zero_lexical(tmp_path: Path) -> None:
    token = "uncal-tok-123"
    uncal_embed = _SemanticAxisEmbedder("my-uncalibrated-custom-model-v9")
    svc = _make_service(tmp_path, auth_tokens=[token], embed_provider=uncal_embed)

    e_semantic_only = svc.ink(
        "diary",
        [{"content": "下午买了一杯冰拿铁", "sensitivity": "light"}],
        occurred_start="2026-11-10T10:00:00+08:00",
        server_received_at="2026-11-10T10:05:00+08:00",
        enqueue_summary=False,
    )
    # Two lexically-matching entries for "周末": one aligns semantically with "latte" (axis 1), one does not (axis 3)
    e_lex_low = svc.ink(
        "diary",
        [{"content": "周末整理房间打扫卫生", "sensitivity": "light"}],
        occurred_start="2026-11-12T10:00:00+08:00",
        server_received_at="2026-11-12T10:05:00+08:00",
        enqueue_summary=False,
    )
    e_lex_high = svc.ink(
        "diary",
        [{"content": "周末在阳台手冲一杯拿铁", "sensitivity": "light"}],
        occurred_start="2026-11-11T10:00:00+08:00",
        server_received_at="2026-11-11T10:05:00+08:00",
        enqueue_summary=False,
    )
    DerivationWorker(svc).drain(now="2026-11-12T10:10:00+08:00")

    # A. Zero lexical overlap ("coffee") with uncalibrated model -> MUST NOT admit e_semantic_only!
    res_zero = svc.recall("coffee", mode="hybrid", limit=5)
    assert res_zero["vector_calibrated"] is False
    assert res_zero["vector_rerank_only"] is True
    assert res_zero["total"] == 0

    # Same protection on /recall-hook
    app = create_app(svc)
    with TestClient(app) as client:
        rh_zero = client.post(
            "/recall-hook",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "coffee", "now": "2026-12-15T12:00:00+08:00"},
        ).json()
        assert rh_zero["total"] == 0
        assert rh_zero["zero_reason"] == "below_floor"

    # B. Lexically matched candidates STILL get reranked by uncalibrated vectors!
    # Query "周末 计划 下午 coffee" (>=4 terms -> OR in FTS) matches "周末" on e_lex_low and e_lex_high
    # and "下午" is NOT in e_lex_* (only "周末" matches e_lex_low & e_lex_high); wait: avoid "下午" matching e_semantic_only!
    # Use a 4-term query where ONLY "周末" matches e_lex_low & e_lex_high, and "coffee" steers vector to axis 1 ("拿铁"):
    res_rerank = svc.recall("周末 顺便 问问 coffee", mode="hybrid", limit=5)
    assert res_rerank["vector_calibrated"] is False
    assert res_rerank["vector_rerank_only"] is True
    eids = [h["entry_id"] for h in res_rerank["results"]]
    assert e_semantic_only["entry_id"] not in eids
    assert eids == [e_lex_high["entry_id"], e_lex_low["entry_id"]]

    # C. Explicit min_vector_similarity marks the query calibrated and unlocks semantic-only admission
    res_explicit = svc.recall("coffee", mode="hybrid", limit=5, min_vector_similarity=0.50)
    assert res_explicit["vector_calibrated"] is True
    assert any(h["entry_id"] == e_semantic_only["entry_id"] for h in res_explicit["results"])


# ---------------------------------------------------------------------------
# 4. /recall-hook 5-Step Pipeline: Gate, Fallback, Short Rewrite, Truncation, Prefs & Logs
# ---------------------------------------------------------------------------


def test_recall_hook_gate_pass_reject_timeout_error_and_dark_no_external_boundary(tmp_path: Path) -> None:
    token = "gate-tok-123"
    gate = _FakeGateLLM(
        select_fn=lambda q, cands, lim: [c["part_id"] for c in cands if "目标卡片" in c["content"]][:lim]
    )
    svc = _make_service(
        tmp_path,
        auth_tokens=[token],
        allow_external_dark_derivation=False,
        gate_llm_provider=gate,
    )

    e_noise = svc.ink(
        "diary",
        [{"content": "撞词卡片：今天路过星辰咖啡店没进去", "sensitivity": "light"}],
        occurred_start="2026-11-10T10:00:00+08:00",
        enqueue_summary=False,
    )
    e_target = svc.ink(
        "diary",
        [{"content": "目标卡片：我们在星辰咖啡店定了下个月的旅行计划", "sensitivity": "light"}],
        occurred_start="2026-11-11T10:00:00+08:00",
        enqueue_summary=False,
    )
    e_dark = svc.ink(
        "diary",
        [{"content": "暗区卡片：午夜星辰咖啡店私密对话", "sensitivity": "dark"}],
        occurred_start="2026-11-12T23:00:00+08:00",
        enqueue_summary=False,
    )

    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}
    now_str = "2026-12-15T12:00:00+08:00"

    with TestClient(app) as client:
        # 1. Gate selects ONLY target card
        r_pass = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "星辰咖啡店", "limit": 2, "now": now_str},
        ).json()
        assert r_pass["gate_used"] is True
        assert r_pass["gate_status"] == "passed"
        assert r_pass["candidate_count"] == 2
        assert [h["entry_id"] for h in r_pass["results"]] == [e_target["entry_id"]]
        assert r_pass["zero_reason"] is None

        # 2. Gate rejects all -> returns [] with gate_status='filtered_all', zero_reason='gate_rejected'
        gate.select_fn = lambda q, cands, lim: []
        r_rej = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "星辰咖啡店", "limit": 2, "now": now_str},
        ).json()
        assert r_rej["gate_used"] is True
        assert r_rej["gate_status"] == "filtered_all"
        assert r_rej["zero_reason"] == "gate_rejected"
        assert r_rej["results"] == []
        assert r_rej["context_text"] == ""

        # 3. Gate timeout -> safe fallback returns top effective_limit candidates with timeout_fallback
        gate.select_fn = None
        gate.gate_exc = httpx.ReadTimeout("simulated 6s timeout")
        r_to = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "星辰咖啡店", "limit": 1, "now": now_str},
        ).json()
        assert r_to["gate_used"] is True
        assert r_to["gate_status"] == "timeout_fallback"
        assert len(r_to["results"]) == 1

        # 4. Gate generic error -> safe fallback with error_fallback
        gate.gate_exc = RuntimeError("upstream 502")
        r_err = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "星辰咖啡店", "limit": 2, "now": now_str},
        ).json()
        assert r_err["gate_used"] is True
        assert r_err["gate_status"] == "error_fallback"
        assert len(r_err["results"]) == 2
        assert {h["entry_id"] for h in r_err["results"]} == {e_noise["entry_id"], e_target["entry_id"]}

        # 5. mode="dark" when allow_external_dark_derivation=False -> NEVER invokes external gate LLM!
        gate.gate_exc = None
        calls_before = len(gate.gate_calls)
        r_dark = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "午夜星辰咖啡店私密对话", "mode": "dark", "limit": 2, "now": now_str},
        ).json()
        assert len(gate.gate_calls) == calls_before
        assert r_dark["gate_used"] is False
        assert r_dark["gate_status"] == "skipped"
        assert any(h["entry_id"] == e_dark["entry_id"] for h in r_dark["results"])

        # 6. Explicit use_gate=False skips gate even in light mode
        calls_before_skip = len(gate.gate_calls)
        r_skip = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "星辰咖啡店", "use_gate": False, "now": now_str},
        ).json()
        assert len(gate.gate_calls) == calls_before_skip
        assert r_skip["gate_used"] is False
        assert r_skip["gate_status"] == "skipped"


def test_recall_hook_short_rewrite_truncation_preferences_and_recall_logs_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "pipe-tok-123"
    gate = _FakeGateLLM(
        rewrite_fn=lambda q, turns: "京都宇治抹茶老店",
        select_fn=lambda q, cands, lim: [c["part_id"] for c in cands[:lim]],
    )
    svc = _make_service(tmp_path, auth_tokens=[token], gate_llm_provider=gate)

    # Seed long memory (>180 chars) to test <=120 char truncation
    long_body = (
        "京都宇治抹茶老店打卡回忆："
        + "我们在鸭川旁边的小巷子里找到那家手打抹茶铺子，木头窗台洒满阳光，" * 4
    )
    e_long = svc.ink(
        "diary",
        [{"content": long_body, "sensitivity": "light"}],
        occurred_start="2026-11-05T14:30:00+08:00",
        enqueue_summary=False,
    )

    # Seed light & dark preference notes
    svc.ink(
        "boot",
        [{"content": "- [忌口] 不吃香菜和折耳根 | 触发词: 香菜, 折耳根", "sensitivity": "light"}],
        target_id="boot:preferences",
    )
    svc.ink(
        "boot",
        [{"content": "- [暗区雷区] 深夜私密禁区提醒 | 触发词: 暗区暗号", "sensitivity": "dark"}],
        target_id="boot:intimate",
    )

    # Verify anti-paraphrase verification constraint in RECALL_HOOK_NOTICE
    assert "切勿凭此短片段转述或脑补细节" in RECALL_HOOK_NOTICE
    assert "leaf" in RECALL_HOOK_NOTICE

    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}
    now_str = "2026-12-15T12:00:00+08:00"

    with TestClient(app) as client:
        # 1. Short query + recent_turns -> LLM rewrites query, finds long memory, truncates <=120 chars
        r_rw = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "那家店叫啥来着？",
                "recent_turns": ["上次聊到去京都玩"],
                "now": now_str,
            },
        ).json()
        assert r_rw["effective_query"] == "京都宇治抹茶老店"
        assert r_rw["total"] == 1
        hit = r_rw["results"][0]
        assert hit["entry_id"] == e_long["entry_id"]
        assert len(hit["content"]) <= 120
        assert hit["content"].endswith("…")
        assert hit["occurred_start"] == "2026-11-05T14:30:00+08:00"
        assert hit["recorded_tz"] == "Asia/Shanghai"
        assert hit["diary_date"] == "2026-11-05"
        assert hit["created_at"]
        assert RECALL_HOOK_NOTICE in r_rw["context_text"]

        # Custom max_chars_per_item=50
        r_short_cap = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "京都宇治抹茶老店",
                "max_chars_per_item": 50,
                "now": now_str,
            },
        ).json()
        assert len(r_short_cap["results"][0]["content"]) <= 50

        # 2. Rewrite error smoothly falls back to recent_turns + query concatenation
        gate.rewrite_exc = TimeoutError("rewrite timed out")
        r_fb = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "后来怎么样了",
                "recent_turns": ["京都宇治抹茶老店"],
                "now": now_str,
            },
        ).json()
        assert "京都宇治抹茶老店" in r_fb["effective_query"]
        assert "后来怎么样了" in r_fb["effective_query"]
        assert r_fb["total"] == 1
        gate.rewrite_exc = None

        # 3. Preference hits in light vs dark mode (strict dark isolation)
        r_pref_light = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "今晚火锅要不要加香菜和暗区暗号", "mode": "light", "now": now_str},
        ).json()
        assert len(r_pref_light["preference_hits"]) == 1
        assert r_pref_light["preference_hits"][0]["category"] == "忌口"
        assert "【喜好/雷区提醒】" in r_pref_light["context_text"]
        assert "不吃香菜和折耳根" in r_pref_light["context_text"]
        assert "深夜私密禁区提醒" not in r_pref_light["context_text"]

        r_pref_dark = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "聊到暗区暗号", "mode": "dark", "now": now_str},
        ).json()
        assert len(r_pref_dark["preference_hits"]) == 1
        assert r_pref_dark["preference_hits"][0]["sensitivity"] == "dark"
        assert "深夜私密禁区提醒" in r_pref_dark["context_text"]

        # 4. 0-recall calls (empty_query & all_excluded) MUST still record recall_logs!
        r_empty = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "   ", "mode": "light", "now": now_str},
        ).json()
        assert r_empty["zero_reason"] == "empty_query"

        r_excl = client.post(
            "/recall-hook",
            headers=headers,
            json={
                "query": "京都宇治抹茶老店",
                "exclude_entry_ids": [e_long["entry_id"]],
                "mode": "light",
                "now": now_str,
            },
        ).json()
        assert r_excl["total"] == 0
        assert r_excl["zero_reason"] == "all_excluded"

        # 5. GET /api/v1/recall-logs enforces strict light/dark isolation
        logs_light = client.get("/api/v1/recall-logs", headers=headers).json()
        assert logs_light["total"] >= 5
        assert all(item["mode"] == "light" for item in logs_light["logs"])
        assert all("暗区暗号" not in item["query_preview"] or item["mode"] == "light" for item in logs_light["logs"])
        reasons = {item["zero_reason"] for item in logs_light["logs"]}
        assert "empty_query" in reasons
        assert "all_excluded" in reasons

        # Requesting mode=dark without include_dark=True MUST return 0 rows
        logs_dark_blocked = client.get(
            "/api/v1/recall-logs",
            params={"mode": "dark", "include_dark": "false"},
            headers=headers,
        ).json()
        assert logs_dark_blocked["total"] == 0
        assert logs_dark_blocked["logs"] == []

        # include_dark=True reveals dark recall log
        logs_dark_ok = client.get(
            "/api/v1/recall-logs",
            params={"mode": "dark", "include_dark": "true"},
            headers=headers,
        ).json()
        assert logs_dark_ok["total"] == 1
        assert logs_dark_ok["logs"][0]["pref_hits_count"] == 1

        # 6. Rolling 30-day recall_logs cleanup
        svc.record_recall_log(
            mode="light",
            query_preview="old log 40 days ago",
            gate_status="skipped",
            zero_reason="below_floor",
            now="2026-11-01T10:00:00+08:00",
        )
        gc_res = svc.purge_old_recall_logs(retention_days=30, now="2026-12-15T12:00:00+08:00")
        assert gc_res["purged_count"] == 1

        # 7. Logging failure MUST NEVER break /recall-hook HTTP response
        def _boom(*_args: Any, **_kwargs: Any) -> int:
            raise RuntimeError("disk full simulated")

        monkeypatch.setattr(svc, "record_recall_log", _boom)
        r_resilient = client.post(
            "/recall-hook",
            headers=headers,
            json={"query": "京都宇治抹茶老店", "now": now_str},
        )
        assert r_resilient.status_code == 200
        assert r_resilient.json()["total"] == 1
