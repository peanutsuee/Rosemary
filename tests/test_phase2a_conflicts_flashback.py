"""Phase 2A unit & E2E red-line tests: conflict detection, mend supersede/dismiss, superseded_at persistence, flashback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from rosemary.config import RosemaryConfig
from rosemary.errors import ConflictError, NotFoundError
from rosemary.http_app import create_app
from rosemary.mcp_server import MCP_TOOL_NAMES, create_mcp_server
from rosemary.providers import RuleBasedLLMProvider
import rosemary.retrieval as retrieval_mod
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer
from rosemary.worker import DerivationWorker


class _SpyConflictLLMProvider(RuleBasedLLMProvider):
    """Spy LLM recording all detect_conflict inputs while delegating to deterministic rules."""

    def __init__(self) -> None:
        super().__init__()
        self.conflict_calls: list[tuple[str, str]] = []

    def detect_conflict(
        self,
        new_text: str,
        existing_text: str,
        *,
        new_context: str = "",
        existing_context: str = "",
    ) -> dict[str, Any]:
        self.conflict_calls.append((new_text, existing_text))
        return super().detect_conflict(
            new_text,
            existing_text,
            new_context=new_context,
            existing_context=existing_context,
        )


def _make_service(
    tmp_path: Path,
    *,
    db_name: str = "phase2a.db",
    allow_external_dark_derivation: bool = True,
    wake_flashback_probability: float = 0.0,
    wake_include_conflicts: bool = False,
    llm_provider: Any = None,
    auth_tokens: list[str] | None = None,
) -> RosemaryService:
    cfg = RosemaryConfig(
        db_path=tmp_path / db_name,
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        allow_external_dark_derivation=allow_external_dark_derivation,
        wake_flashback_probability=wake_flashback_probability,
        wake_include_conflicts=wake_include_conflicts,
        auth_tokens=auth_tokens if auth_tokens is not None else ["phase2a-token-xyz"],
        backup_monitor_enabled=False,
    )
    return RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        llm_provider=llm_provider,
    )


# ---------------------------------------------------------------------------
# 1. Conflict detection via DerivationWorker + playful / skip / boot guards
# ---------------------------------------------------------------------------


def test_worker_conflict_detection_and_playful_skip_boot_guards(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="conflict_detect.db", wake_include_conflicts=True)
    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())

    # Seed existing factual preference
    e_old = svc.ink(
        "diary",
        [{"content": "我平时特别喜欢喝美式咖啡，每天早上都要来一杯", "sensitivity": "light"}],
        occurred_start="2026-12-01T09:00:00+08:00",
        server_received_at="2026-12-01T09:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    worker.drain(now="2026-12-01T09:05:00+08:00")

    # A. Playful joke contradicting coffee MUST NOT create a conflict!
    svc.ink(
        "diary",
        [{"content": "开玩笑说我决定戒了美式咖啡改喝岩浆", "sensitivity": "light", "playful": True}],
        occurred_start="2026-12-02T10:00:00+08:00",
        server_received_at="2026-12-02T10:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-02T10:05:00+08:00")
    assert svc.list_conflicts(include_dark=True)["total"] == 0

    # B. skip_conflict_check=True MUST NOT create a conflict!
    svc.ink(
        "diary",
        [{"content": "迁移历史里写过不再喝美式咖啡", "sensitivity": "light"}],
        occurred_start="2026-12-03T10:00:00+08:00",
        server_received_at="2026-12-03T10:00:00+08:00",
        skip_conflict_check=True,
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-03T10:05:00+08:00")
    assert svc.list_conflicts(include_dark=True)["total"] == 0

    # C. boot document MUST NOT trigger conflict detection!
    svc.ink(
        "boot",
        [{"content": "现在不再喝美式咖啡了", "sensitivity": "light"}],
        target_id="boot:profile",
        occurred_start="2026-12-04T10:00:00+08:00",
        server_received_at="2026-12-04T10:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-04T10:05:00+08:00")
    assert svc.list_conflicts(include_dark=True)["total"] == 0

    # D. Genuine factual reversal DOES detect a pending light conflict!
    e_new = svc.ink(
        "diary",
        [{"content": "最近胃不太舒服，已经戒了美式咖啡，不再喝咖啡了", "sensitivity": "light"}],
        occurred_start="2026-12-05T10:00:00+08:00",
        server_received_at="2026-12-05T10:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    drain_res = worker.drain(now="2026-12-05T10:05:00+08:00")
    assert any(r["outcome"].get("conflicts_detected", 0) >= 1 for r in drain_res)

    conflicts = svc.list_conflicts(include_dark=False, status="pending")
    assert conflicts["total"] >= 1
    hit = next(c for c in conflicts["conflicts"] if c["existing_entry_id"] == e_old and c["new_entry_id"] == e_new)
    assert hit["sensitivity"] == "light"
    assert hit["status"] == "pending"
    assert hit["evidence"]

    # Surfaced cleanly in wake(mode="day") dynamic section
    w_day = svc.wake(mode="day", now="2026-12-06T09:00:00+08:00", lazy_seal=False)
    assert w_day["alerts"]["conflict_count"] >= 1
    assert any(c["id"] == hit["id"] for c in w_day["pending_conflicts"])
    assert hit["id"] in w_day["dynamic_text"]
    assert hit["id"] not in w_day["static_text"]


# ---------------------------------------------------------------------------
# 2. Dark conflict sensitivity inheritance + ALLOW_EXTERNAL_DARK_DERIVATION=false
# ---------------------------------------------------------------------------


def test_dark_conflict_isolation_and_external_dark_derivation_guard(tmp_path: Path) -> None:
    spy_llm = _SpyConflictLLMProvider()
    svc = _make_service(
        tmp_path,
        db_name="dark_conflict.db",
        allow_external_dark_derivation=False,
        wake_include_conflicts=True,
        llm_provider=spy_llm,
    )
    worker = DerivationWorker(svc, llm_provider=spy_llm)

    # Light old entry + Dark new entry contradicting it -> pair_sensitivity MUST be 'dark'
    svc.ink(
        "diary",
        [{"content": "以前住在杭州西湖区老房子", "sensitivity": "light"}],
        occurred_start="2026-12-01T10:00:00+08:00",
        server_received_at="2026-12-01T10:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-01T10:05:00+08:00")
    spy_llm.conflict_calls.clear()

    dark_secret = "私密安排：已经搬到上海静安区公寓DARK_SECRET_MOVE"
    svc.ink(
        "diary",
        [{"content": dark_secret, "sensitivity": "dark"}],
        occurred_start="2026-12-05T22:00:00+08:00",
        server_received_at="2026-12-05T22:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-05T22:05:00+08:00")

    # External spy_llm MUST NEVER have received the dark text!
    assert all(dark_secret not in pair[0] and dark_secret not in pair[1] for pair in spy_llm.conflict_calls)

    # Conflict was still detected locally via RuleBasedLLMProvider and marked sensitivity='dark'!
    dark_conflicts = svc.list_conflicts(include_dark=True, status="pending")
    assert dark_conflicts["total"] == 1
    cf = dark_conflicts["conflicts"][0]
    assert cf["sensitivity"] == "dark"

    # ZERO existence leakage in light surfaces!
    assert svc.list_conflicts(include_dark=False, status="pending")["total"] == 0
    w_day = svc.wake(mode="day", now="2026-12-06T10:00:00+08:00", lazy_seal=False)
    w_code = svc.wake(mode="code", now="2026-12-06T10:00:00+08:00", lazy_seal=False)
    assert w_day["alerts"]["conflict_count"] == 0
    assert w_day["pending_conflicts"] == []
    assert cf["id"] not in w_day["rendered_text"]
    assert "DARK_SECRET_MOVE" not in w_day["rendered_text"]
    assert w_code["alerts"]["conflict_count"] == 0
    assert w_code["pending_conflicts"] == []

    # Visible in wake(mode="night")
    w_night = svc.wake(mode="night", now="2026-12-06T10:00:00+08:00", lazy_seal=False)
    assert w_night["alerts"]["conflict_count"] == 1
    assert [c["id"] for c in w_night["pending_conflicts"]] == [cf["id"]]


# ---------------------------------------------------------------------------
# 3. mend(supersede_part / dismiss_conflict) & superseded_at persistence (DESIGN.md L262)
# ---------------------------------------------------------------------------


def test_mend_supersede_part_dismiss_conflict_and_persistence_across_rebuilds(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, db_name="supersede_persist.db")
    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())

    e_old = svc.ink(
        "diary",
        [
            {"seg_id": "seg_1", "content": "日常写代码主力使用 VSCode 编辑器", "sensitivity": "light"},
            {"seg_id": "seg_2", "content": "下午去公园散步看了夕阳", "sensitivity": "light"},
        ],
        occurred_start="2026-12-01T10:00:00+08:00",
        server_received_at="2026-12-01T10:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    worker.drain(now="2026-12-01T10:05:00+08:00")

    e_new = svc.ink(
        "diary",
        [{"content": "现在写代码已经改用 Neovim 编辑器了，不再用 VSCode", "sensitivity": "light"}],
        occurred_start="2026-12-05T10:00:00+08:00",
        server_received_at="2026-12-05T10:00:00+08:00",
        enqueue_summary=False,
    )["entry_id"]
    worker.drain(now="2026-12-05T10:05:00+08:00")

    pending = svc.list_conflicts(include_dark=False, status="pending")["conflicts"]
    assert len(pending) == 1
    cf = pending[0]
    old_part_id = cf["existing_part_id"]
    new_part_id = cf["new_part_id"]

    # Resolve conflict via mend(action="supersede_part", conflict_id=...)
    sup_res = svc.mend(
        "supersede_part",
        conflict_id=cf["id"],
        reason="已切换为 Neovim",
        now="2026-12-06T10:00:00+08:00",
    )
    assert sup_res["part_id"] == old_part_id
    assert sup_res["superseded_by_part_id"] == new_part_id
    assert cf["id"] in sup_res["resolved_conflict_ids"]

    # Conflict cleared from pending & wake; old part excluded from default recall, visible with include_superseded=True
    assert svc.list_conflicts(include_dark=False, status="pending")["total"] == 0
    rec_default = svc.recall("VSCode", include_superseded=False)
    assert all(hit["entry_id"] != e_old for hit in rec_default["results"])
    rec_with_sup = svc.recall("VSCode", include_superseded=True)
    assert any(hit["entry_id"] == e_old for hit in rec_with_sup["results"])

    # RED-LINE (DESIGN.md line 262):
    # 1) Patching seg_2 of e_old rebuilds parts of e_old -> seg_1 MUST KEEP its superseded_at!
    svc.mend(
        "patch_entry",
        entry_id=e_old,
        expected_version=1,
        patches=[{"old_text": "看了夕阳", "new_text": "看了晚霞"}],
        now="2026-12-06T11:00:00+08:00",
    )
    with svc.db.read_conn() as conn:
        rebuilt_parts = {
            r["seg_id"]: r
            for r in conn.execute(
                "SELECT seg_id, superseded_at, superseded_by_part_id, supersede_reason FROM parts WHERE entry_id = ?",
                (e_old,),
            ).fetchall()
        }
        assert rebuilt_parts["seg_1"]["superseded_at"] == "2026-12-06T10:00:00+08:00"
        assert rebuilt_parts["seg_1"]["superseded_by_part_id"] == new_part_id
        assert rebuilt_parts["seg_1"]["supersede_reason"] == "已切换为 Neovim"
        assert rebuilt_parts["seg_2"]["superseded_at"] is None

    # 2) Draining DerivationWorker re-splits e_old -> seg_1 MUST STILL KEEP its superseded_at!
    worker.drain(now="2026-12-06T11:05:00+08:00")
    with svc.db.read_conn() as conn:
        derived_seg1 = conn.execute(
            "SELECT superseded_at, superseded_by_part_id, supersede_reason FROM parts WHERE entry_id = ? AND seg_id = 'seg_1'",
            (e_old,),
        ).fetchall()
        assert len(derived_seg1) >= 1
        assert all(r["superseded_at"] == "2026-12-06T10:00:00+08:00" for r in derived_seg1)
        assert all(r["superseded_by_part_id"] == new_part_id for r in derived_seg1)
    assert all(hit["entry_id"] != e_old for hit in svc.recall("VSCode", include_superseded=False)["results"])

    # Dismiss conflict flow + double-dismiss ConflictError
    svc.ink(
        "diary",
        [{"content": "我平时喜欢吃抹茶蛋糕", "sensitivity": "light"}],
        occurred_start="2026-12-01T12:00:00+08:00",
        server_received_at="2026-12-01T12:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-01T12:05:00+08:00")
    svc.ink(
        "diary",
        [{"content": "今天临时不吃抹茶蛋糕，想换水果", "sensitivity": "light"}],
        occurred_start="2026-12-07T12:00:00+08:00",
        server_received_at="2026-12-07T12:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-07T12:05:00+08:00")

    pending2 = svc.list_conflicts(include_dark=False, status="pending")["conflicts"]
    assert len(pending2) == 1
    cf2_id = pending2[0]["id"]

    dis = svc.mend("dismiss_conflict", conflict_id=cf2_id, reason="只是当天换口味")
    assert dis["status"] == "dismissed"
    assert svc.list_conflicts(include_dark=False, status="pending")["total"] == 0
    assert svc.wake(mode="day", now="2026-12-08T10:00:00+08:00", lazy_seal=False)["pending_conflicts"] == []

    with pytest.raises(ConflictError) as exc_double:
        svc.mend("dismiss_conflict", conflict_id=cf2_id)
    assert exc_double.value.code == "conflict_already_resolved"

    with pytest.raises(NotFoundError):
        svc.mend("dismiss_conflict", conflict_id="cfl_missing")


# ---------------------------------------------------------------------------
# 4. recall(mode="flashback") & optional wake dynamic flashback
# ---------------------------------------------------------------------------


def test_recall_flashback_and_wake_dynamic_flashback(tmp_path: Path) -> None:
    svc = _make_service(
        tmp_path,
        db_name="flashback.db",
        wake_flashback_probability=1.0,
    )

    # Seed boot doc, old light entries (normal + keep_longer), old dark entry, old superseded entry, recent entry
    svc.ink(
        "boot",
        [{"content": "开机底色绝对不能进走神闪回BOOT_NEVER_FLASHBACK", "sensitivity": "light"}],
        target_id="boot:profile",
        occurred_start="2026-11-01T09:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    e_old_1 = svc.ink(
        "diary",
        [{"content": "十一月在京都看红叶的珍贵回忆OLD_LIGHT_KEY", "sensitivity": "light", "keep_longer": True}],
        occurred_start="2026-11-10T18:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    e_old_2 = svc.ink(
        "diary",
        [{"content": "十一月买了一把很好用的机械键盘OLD_LIGHT_NORMAL", "sensitivity": "light"}],
        occurred_start="2026-11-12T15:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    e_old_dark = svc.ink(
        "diary",
        [{"content": "十一月暗区私密旧回忆OLD_DARK_NEVER_LIGHT", "sensitivity": "dark"}],
        occurred_start="2026-11-11T23:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    e_old_sup = svc.ink(
        "diary",
        [{"content": "旧的已沉底回忆OLD_SUPERSEDED_HIDDEN", "sensitivity": "light"}],
        occurred_start="2026-11-13T10:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )
    svc.mend("supersede_part", part_id=e_old_sup["part_ids"][0], reason="过期")

    e_recent = svc.ink(
        "diary",
        [{"content": "昨天刚喝过热可可RECENT_SKIPPED_WHEN_OLDER_EXISTS", "sensitivity": "light"}],
        occurred_start="2026-12-15T10:00:00+08:00",
        enqueue_summary=False,
        enqueue_derive=False,
    )

    now_str = "2026-12-16T10:00:00+08:00"

    # A. Deterministic flashback_seed + strict light isolation + boot/superseded/recent exclusion
    fb1 = svc.recall(mode="flashback", include_dark=False, limit=2, flashback_seed=7, now=now_str)
    fb2 = svc.recall(mode="flashback", include_dark=False, limit=2, flashback_seed=7, now=now_str)
    assert fb1["results"] == fb2["results"]
    assert fb1["total"] == 2
    returned_eids = {r["entry_id"] for r in fb1["results"]}
    assert returned_eids == {e_old_1["entry_id"], e_old_2["entry_id"]}
    assert e_old_dark["entry_id"] not in returned_eids
    assert e_old_sup["entry_id"] not in returned_eids
    assert e_recent["entry_id"] not in returned_eids
    for hit in fb1["results"]:
        assert hit["doc_type"] != "boot"
        assert hit["matched_via"] == ["flashback"]
        assert hit["occurred_start"] and hit["recorded_tz"] and hit["diary_date"] and hit["created_at"]

    # include_dark=True allows dark old memories into the flashback pool
    fb_dark = svc.recall(mode="flashback", include_dark=True, limit=5, flashback_seed=7, now=now_str)
    assert e_old_dark["entry_id"] in {r["entry_id"] for r in fb_dark["results"]}
    assert all(r["doc_type"] != "boot" for r in fb_dark["results"])

    # B. wake dynamic flashback: strictly in dynamic_text (after ---动态区---), light-only in day, hidden in code!
    w_day = svc.wake(mode="day", now=now_str, lazy_seal=False, flashback_seed=123)
    assert w_day["flashback"] is not None
    assert w_day["flashback"]["sensitivity"] == "light"
    assert w_day["flashback"]["doc_type"] != "boot"
    assert "[走神闪回]" in w_day["dynamic_text"]
    assert "[走神闪回]" not in w_day["static_text"]
    assert "OLD_DARK_NEVER_LIGHT" not in w_day["rendered_text"]

    # wake(mode="code") NEVER triggers flashback!
    w_code = svc.wake(mode="code", now=now_str, lazy_seal=False, flashback_seed=123)
    assert w_code["flashback"] is None
    assert "[走神闪回]" not in w_code["rendered_text"]


# ---------------------------------------------------------------------------
# 5. MCP (still strictly 8 tools, never purge) & REST E2E
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase2a_mcp_8_tools_and_rest_api_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "phase2a-e2e-token-777"
    svc = _make_service(tmp_path, db_name="phase2a_e2e.db", auth_tokens=[token])
    worker = DerivationWorker(svc, llm_provider=RuleBasedLLMProvider())
    mcp = create_mcp_server(svc)
    app = create_app(svc)
    headers = {"Authorization": f"Bearer {token}"}

    # Strictly 8 MCP tools (ZERO new tools added in Phase 2A; purge still forbidden)
    tools = await mcp.list_tools()
    names = [t.name for t in tools]
    assert set(names) == set(MCP_TOOL_NAMES)
    assert len(names) == 8
    assert "purge" not in names

    with pytest.raises(ToolError, match=r"purge_not_allowed|literal_error|validation error"):
        await mcp.call_tool("mend", {"action": "purge", "entry_id": "ent_x"})

    # Seed conflict for MCP + REST E2E
    svc.ink(
        "diary",
        [{"content": "我平时习惯用 Firefox 浏览器开发", "sensitivity": "light"}],
        occurred_start="2026-11-10T10:00:00+08:00",
        server_received_at="2026-11-10T10:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-11-10T10:05:00+08:00")
    svc.ink(
        "diary",
        [{"content": "现在开发已经改用 Chrome 浏览器了，不再用 Firefox", "sensitivity": "light"}],
        occurred_start="2026-12-10T10:00:00+08:00",
        server_received_at="2026-12-10T10:00:00+08:00",
        enqueue_summary=False,
    )
    worker.drain(now="2026-12-10T10:05:00+08:00")

    with TestClient(app) as client:
        # GET /api/v1/conflicts requires auth
        assert client.get("/api/v1/conflicts").status_code == 401
        r_list = client.get("/api/v1/conflicts", headers=headers)
        assert r_list.status_code == 200
        cf = r_list.json()["conflicts"][0]

        clock = ["2026-12-16T10:00:00+08:00"]
        orig_resolve_now = svc._resolve_now
        monkeypatch.setattr(
            svc,
            "_resolve_now",
            lambda now=None: orig_resolve_now(clock[0] if now in (None, "") else now),
        )
        monkeypatch.setattr(retrieval_mod, "now_iso", lambda *_a, **_kw: clock[0])

        # Resolve via MCP mend(action="supersede_part")
        mcp_sup = await mcp.call_tool(
            "mend",
            {
                "action": "supersede_part",
                "conflict_id": cf["id"],
                "reason": "MCP确认已切换浏览器",
            },
        )
        assert not mcp_sup.is_error
        sup_data = json.loads(mcp_sup.content[0].text)
        assert sup_data["part_id"] == cf["existing_part_id"]
        assert cf["id"] in sup_data["resolved_conflict_ids"]

        # Verify resolved via REST GET /api/v1/conflicts?status=pending
        assert client.get("/api/v1/conflicts?status=pending", headers=headers).json()["total"] == 0
        assert client.get("/api/v1/conflicts?status=superseded", headers=headers).json()["total"] == 1

        # REST POST /api/v1/recall mode="flashback" (advance clock > 7 days after 2026-12-10)
        clock[0] = "2026-12-20T10:00:00+08:00"
        r_fb = client.post(
            "/api/v1/recall",
            json={
                "mode": "flashback",
                "limit": 2,
                "flashback_seed": 9,
            },
            headers=headers,
        )
        assert r_fb.status_code == 200
        fb_json = r_fb.json()
        assert fb_json["mode"] == "flashback"
        assert fb_json["total"] >= 1
        assert all(hit["part_id"] != cf["existing_part_id"] for hit in fb_json["results"])

        # MCP recall(mode="flashback")
        mcp_fb = await mcp.call_tool(
            "recall",
            {"mode": "flashback", "limit": 2, "flashback_seed": 9},
        )
        assert not mcp_fb.is_error
        assert json.loads(mcp_fb.content[0].text)["results"] == fb_json["results"]
