from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

DASHBOARD_HTML = Path(__file__).resolve().parents[1] / "src" / "rosemary" / "static" / "dashboard.html"


def _read_dashboard() -> str:
    assert DASHBOARD_HTML.exists(), f"missing {DASHBOARD_HTML}"
    return DASHBOARD_HTML.read_text(encoding="utf-8")


def _extract_inline_scripts(html: str) -> list[str]:
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert scripts, "dashboard.html should contain at least one inline <script> block"
    return scripts


def _require_node() -> str:
    node = shutil.which("node")
    assert node, "node executable is required for frontend syntax and runtime verification"
    return node


def test_dashboard_inline_scripts_pass_node_check(tmp_path: Path) -> None:
    node = _require_node()
    scripts = _extract_inline_scripts(_read_dashboard())
    for idx, script in enumerate(scripts):
        js_file = tmp_path / f"dashboard_script_{idx}.js"
        js_file.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [node, "--check", str(js_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed on script #{idx}:\n{proc.stderr}"


def test_p1_5_compute_safe_diary_occurred_start_runtime_boundaries(tmp_path: Path) -> None:
    node = _require_node()
    html = _read_dashboard()
    fn_match = re.search(
        r"(function computeSafeDiaryOccurredStart\(dateStr, dayCutoff\) \{.*?\n\})",
        html,
        flags=re.S,
    )
    assert fn_match, "computeSafeDiaryOccurredStart function not found in dashboard.html"
    fn_src = fn_match.group(1)

    runner = f"""
const pad2 = n => String(n).padStart(2, "0");
{fn_src}

const cases = [
  {{ date: "2026-12-30", cutoff: "00:00" }},
  {{ date: "2026-12-30", cutoff: "04:00" }},
  {{ date: "2026-12-30", cutoff: "21:00" }},
  {{ date: "2026-12-30", cutoff: "22:00" }},
  {{ date: "2026-12-30", cutoff: "22:30" }},
  {{ date: "2026-12-30", cutoff: "23:55" }},
  {{ date: "2026-12-30", cutoff: "23:59" }},
  {{ date: "2026-12-30", cutoff: null }},
  {{ date: "2026-12-30", cutoff: "invalid" }},
];
const out = cases.map(c => ({{
  date: c.date,
  cutoff: c.cutoff,
  result: computeSafeDiaryOccurredStart(c.date, c.cutoff),
}}));
console.log(JSON.stringify(out));
"""
    js_file = tmp_path / "test_anchor.js"
    js_file.write_text(runner, encoding="utf-8")
    proc = subprocess.run(
        [node, str(js_file)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node runtime test failed:\n{proc.stderr}"
    results = json.loads(proc.stdout)

    expected = {
        "00:00": "2026-12-30T12:00:00",
        "04:00": "2026-12-30T12:00:00",
        "21:00": "2026-12-30T22:00:00",
        "22:00": "2026-12-30T23:00:00",
        "22:30": "2026-12-30T22:31:00",
        "23:55": "2026-12-30T23:56:00",
        "23:59": "2026-12-30T23:59:00",
        None: "2026-12-30T12:00:00",
        "invalid": "2026-12-30T12:00:00",
    }
    for row in results:
        cutoff = row["cutoff"]
        res = row["result"]
        assert res == expected[cutoff], f"cutoff={cutoff}: got {res}, expected {expected[cutoff]}"
        assert res.startswith("2026-12-30T")
        hh, mm, ss = [int(x) for x in res.split("T")[1].split(":")]
        assert 0 <= hh <= 23 and 0 <= mm <= 59 and ss == 0
        if isinstance(cutoff, str) and re.fullmatch(r"\d{2}:\d{2}", cutoff):
            ch, cm = [int(x) for x in cutoff.split(":")]
            assert hh * 60 + mm >= ch * 60 + cm, f"{res} fell before cutoff {cutoff}"

    assert "occurred_start: computeSafeDiaryOccurredStart(dateStr, cache.meta?.day_cutoff)" in html
    assert "T21:00:00" not in html


def test_p1_4_trash_dark_upgrade_confirmation_contract() -> None:
    html = _read_dashboard()
    m = re.search(r"window\.submitTrashTransfer\s*=\s*async\s+destination\s*=>\s*\{.*?\n\};", html, flags=re.S)
    assert m, "submitTrashTransfer not found"
    fn = m.group(0)
    assert "/api/v1/dashboard/trash/transfer" in fn
    assert "e.status === 403" in fn
    assert "dark_topic_upgrade_confirmation_required" in fn
    assert "window.confirm(" in fn
    assert "confirm_upgrade_dark: true" in fn


def test_p1_6_wake_preview_uses_dedicated_endpoint() -> None:
    html = _read_dashboard()
    assert '"/api/v1/dashboard/wake-preview"' in html
    assert 'apiFetch("/api/v1/wake"' not in html


def test_p1_8_day_bucket_link_symmetry_contract() -> None:
    html = _read_dashboard()
    assert "const activeMountEntry = state.activePartId" in html
    assert 'const mountEntryId = activeMountEntry ? activeMountEntry.entry_id : "";' in html

    m = re.search(r"window\.linkDayBucket\s*=\s*async\s*\(dateStr,\s*entryId,\s*topicDocId\)\s*=>\s*\{.*?\n\};", html, flags=re.S)
    assert m, "linkDayBucket not found"
    fn = m.group(0)
    assert "const isSingleTarget = Boolean(entryId);" in fn
    assert "for (const targetEntryId of targets)" in fn
    assert "!(e.linked_buckets || []).some(lb => lb.doc_id === topicDocId)" in fn
    assert "/api/v1/dashboard/links" in fn


def test_part3_4_recall_stats_cards_contract() -> None:
    html = _read_dashboard()
    assert "recallStats: null," in html
    assert "cache.recallStats = null;" in html
    assert "cache.recallStats = data?.stats" in html
    assert "top_zero_hit_queries" in html
    assert "top_surfaced_parts" in html
    assert "recall-stats-grid" in html
    assert "fillSimQueryFromStat" in html
    assert "quickToggleResurfaceFromRecall" in html
    assert "cache.recallStats.top_surfaced_parts.forEach" in html
