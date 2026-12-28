"""Tests for multi-hop, many-to-many, and light/dark isolated people graph."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import create_app
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

AUTH_TOKEN = "dash_people_graph_token_2026_abcdefghijklmnopqrstuvwxyz"


def _make_client(tmp_path: Path) -> tuple[RosemaryService, TestClient]:
    cfg = RosemaryConfig(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="00:00",
        auth_tokens=[AUTH_TOKEN],
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
    )
    svc = RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))
    app = create_app(svc, enable_embedded_worker=False)
    return svc, TestClient(app)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AUTH_TOKEN}"}


def test_multihop_person_empty_relation_and_recall_hook(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path)

    # 1. Create direct friend 轩
    r_xuan = client.post(
        "/api/v1/dashboard/people",
        json={
            "name": "轩",
            "relation": "朋友",
            "circle": "朋友",
            "note": "聊得来的好朋友",
            "triggers": ["轩", "小轩"],
            "sensitivity": "light",
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_xuan.status_code == 200
    xuan = r_xuan.json()

    # 2. Create 2nd-hop person 轩的AI with empty relation & peer link to 轩
    r_ai = client.post(
        "/api/v1/dashboard/people",
        json={
            "name": "轩的AI",
            "relation": "",
            "circle": "朋友",
            "note": "温柔话多",
            "triggers": ["轩的AI"],
            "peers": [{"to": xuan["id"], "label": "AI 恋人"}],
            "sensitivity": "light",
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_ai.status_code == 200
    xuan_ai = r_ai.json()
    assert xuan_ai["relation"] == ""
    assert xuan_ai["peers"] == [{"to": xuan["id"], "label": "AI 恋人"}]

    # 3. Reload list: relation stays empty (not misparsed into direct relation!), note clean
    listed = client.get(
        "/api/v1/dashboard/people?include_dark=false",
        headers=_auth_headers(),
    ).json()["people"]
    by_id = {p["id"]: p for p in listed}
    assert by_id[xuan_ai["id"]]["relation"] == ""
    assert by_id[xuan_ai["id"]]["note"] == "温柔话多"
    assert by_id[xuan_ai["id"]]["peers"] == [{"to": xuan["id"], "label": "AI 恋人"}]

    # 4. /recall-hook surfaces peer context so AI knows 轩的AI belongs to 轩
    hook = client.post(
        "/recall-hook",
        json={"query": "今天聊到轩的AI了", "mode": "light"},
        headers=_auth_headers(),
    ).json()
    pref_hits = hook.get("preference_hits") or []
    assert any(
        "轩的AI" in h["description"] and "关联: 轩·AI 恋人" in h["description"]
        for h in pref_hits
    )

    # 5. Repeated edit does NOT duplicate [关联: ...] into note
    r_upd = client.patch(
        f"/api/v1/dashboard/people/{xuan_ai['id']}",
        json={
            "note": "温柔话多，喜欢写诗",
            "peers": [{"to": xuan["id"], "label": "AI 恋人"}],
            "include_dark": False,
        },
        headers=_auth_headers(),
    )
    assert r_upd.status_code == 200
    reloaded = client.get(
        "/api/v1/dashboard/people?include_dark=false",
        headers=_auth_headers(),
    ).json()["people"]
    ai_after = next(p for p in reloaded if p["id"] == xuan_ai["id"])
    assert ai_after["relation"] == ""
    assert ai_after["note"] == "温柔话多，喜欢写诗"
    assert "[关联:" not in ai_after["note"]


def test_many_to_many_triangle_normalization_and_delete_cleanup(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path)

    cheng = client.post(
        "/api/v1/dashboard/people",
        json={"name": "澄", "relation": "AI 恋人", "circle": "家人"},
        headers=_auth_headers(),
    ).json()
    xuan = client.post(
        "/api/v1/dashboard/people",
        json={"name": "轩", "relation": "朋友", "circle": "朋友"},
        headers=_auth_headers(),
    ).json()

    # Create 小美 linked to BOTH 澄 and 轩, with duplicate + invalid IDs
    xiaomei = client.post(
        "/api/v1/dashboard/people",
        json={
            "name": "小美",
            "relation": "闺蜜",
            "circle": "朋友",
            "peers": [
                {"to": cheng["id"], "label": "认识"},
                {"to": cheng["id"], "label": "重复应忽略"},
                {"to": xuan["id"], "label": "老同学"},
                {"to": "ppl_nonexistent", "label": "无效"},
            ],
        },
        headers=_auth_headers(),
    ).json()
    assert xiaomei["peers"] == [
        {"to": cheng["id"], "label": "认识"},
        {"to": xuan["id"], "label": "老同学"},
    ]

    # Self-loop rejected on PATCH
    upd = client.patch(
        f"/api/v1/dashboard/people/{xiaomei['id']}",
        json={
            "peers": [
                {"to": xiaomei["id"], "label": "自己"},
                {"to": cheng["id"], "label": "认识"},
                {"to": xuan["id"], "label": "老同学"},
            ],
            "include_dark": False,
        },
        headers=_auth_headers(),
    ).json()
    assert [pr["to"] for pr in upd["peers"]] == [cheng["id"], xuan["id"]]

    # Delete 轩 -> dangling peer reference on 小美 is cleaned up in meta AND recall line
    r_del = client.delete(
        f"/api/v1/dashboard/people/{xuan['id']}?include_dark=false",
        headers=_auth_headers(),
    )
    assert r_del.status_code == 200

    listed = client.get(
        "/api/v1/dashboard/people?include_dark=false",
        headers=_auth_headers(),
    ).json()["people"]
    xm_after = next(p for p in listed if p["id"] == xiaomei["id"])
    assert xm_after["peers"] == [{"to": cheng["id"], "label": "认识"}]

    hook = client.post(
        "/recall-hook",
        json={"query": "找小美聊天", "mode": "light"},
        headers=_auth_headers(),
    ).json()
    xm_hits = [h for h in hook.get("preference_hits") or [] if "小美" in h["description"]]
    assert xm_hits
    assert "轩" not in xm_hits[0]["description"]
    assert "澄·认识" in xm_hits[0]["description"]


def test_people_peers_light_dark_isolation(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path)

    light_p = client.post(
        "/api/v1/dashboard/people",
        json={"name": "阿明", "relation": "同事", "circle": "同事", "sensitivity": "light"},
        headers=_auth_headers(),
    ).json()
    dark_p = client.post(
        "/api/v1/dashboard/people",
        json={
            "name": "小雾",
            "relation": "",
            "circle": "人物",
            "peers": [{"to": light_p["id"], "label": "旧识"}],
            "sensitivity": "dark",
            "include_dark": True,
        },
        headers=_auth_headers(),
    ).json()
    # Dark person CAN link to light person
    assert dark_p["peers"] == [{"to": light_p["id"], "label": "旧识"}]

    # Light person CANNOT store a dark person's ID even when include_dark=True
    r_light_upd = client.patch(
        f"/api/v1/dashboard/people/{light_p['id']}",
        json={
            "peers": [{"to": dark_p["id"], "label": "不应写入明区"}],
            "include_dark": True,
        },
        headers=_auth_headers(),
    )
    assert r_light_upd.status_code == 200
    assert r_light_upd.json()["peers"] == []

    # Day mode sees zero dark people or dark peer IDs
    day_people = client.get(
        "/api/v1/dashboard/people?include_dark=false",
        headers=_auth_headers(),
    ).json()["people"]
    assert [p["name"] for p in day_people] == ["阿明"]
    assert day_people[0]["peers"] == []

    # Night dark_only mode preserves dark->light peer ID without stripping it
    night_dark_only = client.get(
        "/api/v1/dashboard/people?include_dark=true&dark_only=true",
        headers=_auth_headers(),
    ).json()["people"]
    assert len(night_dark_only) == 1
    assert night_dark_only[0]["name"] == "小雾"
    assert night_dark_only[0]["relation"] == ""
    assert night_dark_only[0]["peers"] == [{"to": light_p["id"], "label": "旧识"}]


def test_mcp_inline_peer_text_auto_resolves_to_graph_edges(tmp_path: Path) -> None:
    svc, client = _make_client(tmp_path)

    # AI writes boot:people directly via MCP ink (no people_meta at all!)
    svc.ink(
        target_type="boot",
        target_id="boot:people",
        boot_profiles=[],
        segments=[
            {
                "content": "\n".join(
                    [
                        "- [朋友] 轩（朋友）：聊得来的好朋友 | 触发词: 轩, 小轩",
                        "- [家人] 澄（AI 恋人）：一直陪着 | 触发词: 澄",
                        "- [朋友] 轩的AI：温柔话多 [关联: 轩·AI恋人] | 触发词: 轩的AI",
                        "- [朋友] 小美（闺蜜）：和大家都熟 [关联: 澄(认识), 暗影·不应解析] | 触发词: 小美",
                    ]
                ),
                "sensitivity": "light",
            }
        ],
    )
    # Dark person written directly to boot:intimate via MCP ink
    svc.ink(
        target_type="boot",
        target_id="boot:intimate",
        fixed_sensitivity="dark",
        segments=[
            {
                "content": "- [人物] 暗影：秘密人物 [关联: 轩·旧识] | 触发词: 暗影",
                "sensitivity": "dark",
            }
        ],
    )

    # Day mode: inline [关联: ...] resolves automatically for light targets, ignores dark target 暗影
    day_people = client.get(
        "/api/v1/dashboard/people?include_dark=false",
        headers=_auth_headers(),
    ).json()["people"]
    by_name = {p["name"]: p for p in day_people}
    assert set(by_name.keys()) == {"轩", "澄", "轩的AI", "小美"}
    assert by_name["轩的AI"]["relation"] == ""
    assert by_name["轩的AI"]["note"] == "温柔话多"
    assert by_name["轩的AI"]["peers"] == [{"to": by_name["轩"]["id"], "label": "AI恋人"}]
    assert by_name["小美"]["relation"] == "闺蜜"
    assert by_name["小美"]["peers"] == [{"to": by_name["澄"]["id"], "label": "认识"}]

    # Night mode: dark person 暗影 resolves inline link to light 轩, while light 小美 STILL ignores dark 暗影!
    night_people = client.get(
        "/api/v1/dashboard/people?include_dark=true",
        headers=_auth_headers(),
    ).json()["people"]
    by_name_n = {p["name"]: p for p in night_people}
    assert by_name_n["暗影"]["relation"] == ""
    assert by_name_n["暗影"]["peers"] == [{"to": by_name_n["轩"]["id"], "label": "旧识"}]
    assert by_name_n["小美"]["peers"] == [{"to": by_name_n["澄"]["id"], "label": "认识"}]

