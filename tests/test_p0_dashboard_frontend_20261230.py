"""Frontend contract, JS syntax/logic, and endpoint tests for P0 Dashboard fixes (2026-12-30)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rosemary.config import RosemaryConfig
from rosemary.http_app import create_app
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer

DASHBOARD_HTML = Path(__file__).resolve().parents[1] / "src" / "rosemary" / "static" / "dashboard.html"
AUTH_TOKEN = "dash_frontend_p0_token_2026_abcdefghijklmnopqrstuvwxyz"


def _extract_scripts(html: str) -> list[str]:
    return re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S | re.I)


def _extract_js_function(script: str, name: str) -> str:
    """Extract a top-level JS function declaration by balanced braces."""
    m = re.search(rf"function\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", script)
    assert m is not None, f"Function {name} not found in dashboard.html"
    start = m.start()
    idx = m.end() - 1
    depth = 0
    in_str: str | None = None
    escaped = False
    while idx < len(script):
        ch = script[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return script[start : idx + 1]
        idx += 1
    raise AssertionError(f"Unbalanced braces while extracting {name}")


def _make_client(tmp_path: Path, **config_overrides) -> tuple[RosemaryService, TestClient]:
    params = dict(
        db_path=tmp_path / "rosemary.db",
        user_tz="Asia/Shanghai",
        day_cutoff="04:00",
        auth_tokens=[AUTH_TOKEN],
        backup_monitor_enabled=False,
        embedded_worker_enabled=False,
    )
    params.update(config_overrides)
    cfg = RosemaryConfig(**params)
    svc = RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True))
    app = create_app(svc, enable_embedded_worker=False)
    return svc, TestClient(app)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AUTH_TOKEN}"}


def test_dashboard_html_js_syntax_valid() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    scripts = _extract_scripts(html)
    assert len(scripts) >= 1
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node executable not available in PATH")

    for idx, script in enumerate(scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(script)
            tmp_js = Path(tf.name)
        try:
            res = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True)
            assert res.returncode == 0, f"Script #{idx} syntax error:\n{res.stderr}"
        finally:
            tmp_js.unlink(missing_ok=True)


def test_bucket_search_navigation_and_race_guard_contract() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")

    # Unified navigateToBucket used by global search and star chronicle (fetchOnly avoids flicker)
    assert "window.navigateToBucket = async docId =>" in html
    assert "await navigateToBucket(targetId)" in html
    assert "navigateToBucket(docId);" in html
    assert "async function loadBuckets(force = false, opts = {})" in html
    assert "await loadBuckets(false, { fetchOnly: true });" in html
    assert "await loadBuckets(true, { fetchOnly: true });" in html

    # switchTab supports skipLoad to avoid firing stale loadBuckets before setting selectedBucketId
    assert "function switchTab(tab, keepReturn = false, skipLoad = false)" in html
    assert "if (!skipLoad) loadCurrentTab(false);" in html

    # renderBucketsPagesSync must NOT clear selectedBucketId while cache.buckets is still null
    render_fn = _extract_js_function(html, "renderBucketsPagesSync")
    assert "const bucketsLoaded = cache.buckets !== null;" in render_fn
    assert "if (bucketsLoaded)" in render_fn

    # loadBucketDetail must guard against stale out-of-order responses
    detail_fn = _extract_js_function(html, "loadBucketDetail")
    assert "bucketDetailSeq" in detail_fn
    assert "state.selectedBucketId !== docId" in detail_fn


def test_p0_1_part_patch_syncs_entry_version() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    sync_fn = _extract_js_function(html, "syncPartPatchResult")
    assert 'typeof updated.entry_version === "number"' in sync_fn
    assert "entry.version = updated.entry_version" in sync_fn

    # 5 diary part patchers + 1 bucket part patcher = 6 call sites
    assert html.count("syncPartPatchResult(") >= 6

    node_bin = shutil.which("node")
    if node_bin:
        js = f"""
        {sync_fn}
        const entry = {{ version: 2 }};
        const part = {{ part_id: "p1", keep_longer: false }};
        syncPartPatchResult(entry, part, {{ keep_longer: true, entry_version: 3 }});
        console.log(JSON.stringify({{ version: entry.version, keep_longer: part.keep_longer }}));
        """
        res = subprocess.run([node_bin, "-e", js], capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        assert out == {"version": 3, "keep_longer": True}


def test_p0_2_brush_mode_uses_raw_segments_and_segment_slices() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    script = _extract_scripts(html)[0]

    # enterBrushMode reads entry.raw_segments rather than joining entry.parts
    m_enter = re.search(r"window\.enterBrushMode\s*=\s*\(dateStr,\s*entryId\)\s*=>\s*\{(.*?)\n\};", script, flags=re.S)
    assert m_enter is not None
    enter_body = m_enter.group(1)
    assert "entry.raw_segments" in enter_body
    assert "entry.parts" not in enter_body

    # applyBrushSlices submits segment_slices payload
    m_apply = re.search(r"window\.applyBrushSlices\s*=\s*async\s*\(dateStr,\s*entryId\)\s*=>\s*\{(.*?)\n\};", script, flags=re.S)
    assert m_apply is not None
    apply_body = m_apply.group(1)
    assert "segment_slices: segmentSlices" in apply_body
    assert "buildBrushSegmentSlices(" in apply_body

    node_bin = shutil.which("node")
    if node_bin:
        fn_src = _extract_js_function(script, "buildBrushSegmentSlices")
        js = f"""
        {fn_src}
        const segs = [
          {{ seg_id: "seg_1", content: "第一句。第二句。第三句。", sensitivity: "light" }},
          {{ seg_id: "seg_2", content: "暗区原文不涂选", sensitivity: "dark" }},
        ];
        const ranges = {{ seg_1: [{{ start: 4, end: 8 }}] }};
        console.log(JSON.stringify(buildBrushSegmentSlices(segs, ranges)));
        """
        res = subprocess.run([node_bin, "-e", js], capture_output=True, text=True, check=True)
        slices = json.loads(res.stdout)
        assert slices == [
            {"seg_id": "seg_1", "text": "第一句。"},
            {"seg_id": "seg_1", "text": "第二句。"},
            {"seg_id": "seg_1", "text": "第三句。"},
        ]


def test_p0_3_day_and_bucket_edit_preserve_segments_and_validate_nonempty() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    script = _extract_scripts(html)[0]

    # Day edit renders multi-box whenever visSegs.length > 1 (not only distinctSens.size > 1)
    assert "const multiSegMode = visSegs.length > 1;" in script
    assert "distinctSens.size > 1" not in script

    # saveDayEdit preserves ...base for both multi and single segment and rejects empty segments
    m_day_save = re.search(r"window\.saveDayEdit\s*=\s*async\s*\(dateStr,\s*entryId\)\s*=>\s*\{(.*?)\n\};", script, flags=re.S)
    assert m_day_save is not None
    day_save_body = m_day_save.group(1)
    assert day_save_body.count("...base") >= 2
    assert "段内容不能为空" in day_save_body

    # Bucket Plan A: metadata-only saveBucketEdit + per-entry startBucketEntryEdit / saveBucketEntryEdit
    assert "window.startBucketEntryEdit = async (docId, entryId) =>" in script
    assert "window.saveBucketEntryEdit = async (docId, entryId) =>" in script
    assert "window.undoBucketEntry = async (docId, entryId) =>" in script
    m_undo_bk = re.search(
        r"window\.undoBucketEntry\s*=\s*async\s*\(docId,\s*entryId\)\s*=>\s*\{(.*?)\n\};",
        script,
        flags=re.S,
    )
    assert m_undo_bk is not None
    assert "state.bucketEditingEntryId = null;" in m_undo_bk.group(1)
    assert "state.bucketEditingEntrySegments = null;" in m_undo_bk.group(1)

    m_bk_entry_save = re.search(
        r"window\.saveBucketEntryEdit\s*=\s*async\s*\(docId,\s*entryId\)\s*=>\s*\{(.*?)\n\};",
        script,
        flags=re.S,
    )
    assert m_bk_entry_save is not None
    bk_entry_body = m_bk_entry_save.group(1)
    assert bk_entry_body.count("...base") >= 2
    assert "正文内容不能为空" in bk_entry_body


def test_p0_4_dark_to_light_clears_drawer_before_async_fetch() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    script = _extract_scripts(html)[0]

    reset_fn = _extract_js_function(script, "resetDataCaches")
    for field in (
        "state.wakePreviewText",
        "state.trashDrawerDetail",
        "state.trashRestoreOpen",
        "state.returnContext",
        "state.selectedWeekContext",
    ):
        assert field in reset_fn

    refresh_fn = _extract_js_function(script, "refreshAfterModeOrScope")
    pos_close = refresh_fn.find("closeDrawer(true)")
    pos_await = refresh_fn.find("await Promise.allSettled")
    assert pos_close != -1 and pos_await != -1 and pos_close < pos_await
    assert 'drawerHeader.innerHTML = ""' in refresh_fn
    assert 'drawerBody.innerHTML = ""' in refresh_fn
    assert 'state.wakePreviewMode = "day"' in refresh_fn
    assert "state.anchorDraft.dark = false" in refresh_fn
    assert "state.remindDraft.dark = false" in refresh_fn


def test_p0_6_quick_reminder_no_hardcoded_09_00() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    script = _extract_scripts(html)[0]
    m_rem = re.search(r"window\.addQuickReminder\s*=\s*async\s*\(\)\s*=>\s*\{(.*?)\n\};", script, flags=re.S)
    assert m_rem is not None
    rem_body = m_rem.group(1)
    assert "T09:00:00" not in rem_body
    assert "if (dueDate) body.due_at = dueDate;" in rem_body


def test_dashboard_endpoint_and_remind_date_only_integration(tmp_path: Path) -> None:
    _, client = _make_client(tmp_path, day_cutoff="04:00")

    r_html = client.get("/dashboard")
    assert r_html.status_code == 200
    assert "navigateToBucket" in r_html.text
    assert "segment_slices" in r_html.text
    assert "saveBucketEntryEdit" in r_html.text

    r_rem = client.post(
        "/api/v1/remind",
        headers=_auth_headers(),
        json={
            "action": "upsert",
            "title": "前端纯日期提醒验证",
            "due_at": "2026-12-31",
            "lead_days": 0,
            "sensitivity": "light",
            "include_dark": False,
        },
    )
    assert r_rem.status_code == 200, r_rem.text
    data = r_rem.json()
    reminder = data.get("reminder") or data
    due_at = str(reminder.get("due_at") or "")
    assert due_at.startswith("2026-12-31"), f"Unexpected normalized due_at: {due_at!r}"
    assert "T04:00:00" in due_at, f"Expected due_at aligned to day_cutoff 04:00, got: {due_at!r}"
