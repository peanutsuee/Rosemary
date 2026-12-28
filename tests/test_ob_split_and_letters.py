"""Tests for event-aware OB rule splitting (no orphan headings, numbered lists) and default letter skipping."""

from __future__ import annotations

import json
import re
import sqlite3
import tarfile
from pathlib import Path

from rosemary.cli import main as cli_main
from rosemary.config import RosemaryConfig
from rosemary.migrate_ob import (
    dry_run_ob_migration,
    run_ob_migration,
    split_ob_content_by_rules,
)
from rosemary.service import RosemaryService

_HEADING_ONLY_RE = re.compile(r"^#{1,6}\s+\S+$")


def _strip_prefix(part: str, prefix: str) -> str:
    if prefix and part.startswith(prefix):
        return part[len(prefix) :].strip()
    return part.strip()


def _is_heading_only_part(part: str, prefix: str = "") -> bool:
    body = _strip_prefix(part, prefix)
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return True
    return all(bool(re.match(r"^#{1,6}\s+\S", ln)) and len(ln) <= 120 and "。" not in ln for ln in lines)


def test_orphan_h1_followed_by_h2_produces_zero_heading_only_parts() -> None:
    content = (
        "# session_2026-12-25_01\n\n"
        "## Summary (Gemini Neon / TG) 2026.12.25\n"
        + ("今天讨论了整体架构改造与本地索引同步方案，确认了迁移校验标准与回滚步骤。" * 14)
        + "\n\n## Follow-up\n"
        + ("接下来安排测试脚本覆盖边界情况，并在迁移前先跑只读预演报告确认无异常。" * 14)
        + "\n\n## Empty Trailing Heading\n"
    )
    prefix = "[2026-12-25 | session_2026-12-25_01]"

    parts_with_prefix = split_ob_content_by_rules(content, context_prefix=prefix)
    assert len(parts_with_prefix) >= 2
    assert all(not _is_heading_only_part(p, prefix) for p in parts_with_prefix)
    # Duplicate `# session_2026-12-25_01` is dropped when context_prefix already contains it.
    assert not any("# session_2026-12-25_01" in p for p in parts_with_prefix)
    assert not any("Empty Trailing Heading" in p for p in parts_with_prefix)

    # Even without context_prefix, lone `# session_2026-12-25_01` followed by `## ...` stays attached to body, never orphan.
    parts_no_prefix = split_ob_content_by_rules(content, context_prefix="")
    assert len(parts_no_prefix) >= 2
    assert all(not _is_heading_only_part(p) for p in parts_no_prefix)
    assert "# session_2026-12-25_01" in parts_no_prefix[0]
    assert "架构改造" in parts_no_prefix[0]


def test_long_single_section_with_blank_lines_after_headings_never_orphans_headings() -> None:
    content = (
        "# session_2026-12-25_02\n\n"
        "## Summary (Gemini Neon / TG) 2026.12.25\n\n"
        + ("这是一段超过七百字的长段落，用来验证触发段落与句子切分时标题绝不会单独变成一个无正文片段。" * 22)
    )
    parts = split_ob_content_by_rules(content, context_prefix="")
    assert len(parts) >= 2
    assert all(not _is_heading_only_part(p) for p in parts)
    assert "Summary" in parts[0]
    assert "长段落" in parts[0]


def test_numbered_multi_event_ob_summary_splits_cleanly_without_breaking_dates_or_versions() -> None:
    event1 = (
        "1. 凌晨互动与日常：早上6.30起床后一起复盘了昨天2026.12.25凌晨聊到的计划，"
        "确认了今天的时间表、早餐安排以及工具脚本v1.1的本地检查细节，状态很稳。"
        "顺便还把几个待办事项整理成了清单，方便白天随时核对进度，并把本周剩余几天的"
        "通勤时间、休息节奏和晚间复盘安排都提前对齐了一遍，避免临时手忙脚乱，"
        "顺带记下了周末采购清单、天气变化提醒和需要提前预约的线下办事窗口。"
    )
    event2 = (
        "2. 心跳事务：检查了本地定时心跳任务和异步队列运行情况，确认v1.1更新后没有异常日志，"
        "把旧版残留的过期提醒全部清理干净，并记录了新的触发周期与告警阈值，"
        "确保后续几天即使离线也不会漏掉重要提醒。同时抽查了过去一周的归档记录，"
        "验证了定时巡检脚本在重启后能够自动恢复，没有产生任何重复写入或锁冲突，"
        "相关监控指标已经全部归零正常，并补充了健康检查脚本的超时重试配置。"
    )
    event3 = (
        "3. SLB实习入职：上午九点前完成了SLB实习入职材料提交、门禁卡领取和开发环境权限申请，"
        "和导师同步了第一周的上手任务清单，重点了解了内部数据管线与测试规范，"
        "下午拉取了仓库代码并在本地顺利跑通了基础单测，整体节奏非常顺畅。"
        "下班前还和同组同学一起过了一遍文档目录与发布流程，对后续两周的交付节点心里有底了，"
        "晚上整理了入职第一天的踩坑笔记与常用命令速查表方便明天直接上手。"
    )
    event4 = (
        "4. 毕业论文实证：晚上回到桌前继续推进毕业论文实证部分，补跑了基准回归与稳健性检验，"
        "对比了不同滞后阶数下的显著性结果，导出LaTeX表格并核对了数据口径，"
        "准备明早再检查一遍异质性分析图表后发给导师审阅。"
        "此外还补充了控制变量敏感性测试的附表说明，确保整套实证脚本可以一键复现，"
        "并在本地做好了数据和代码的双重备份，顺便更新了论文进度记录表和下周答辩大纲草案。"
    )
    content = (
        "# session_2026-12-25_01\n\n"
        f"## Summary (Gemini Neon / TG) 2026.12.25 全天记录: {event1} {event2} {event3} {event4}"
    )
    # Deliberately > 800 chars so naive 700-char chopping would have sliced right through event #3.
    assert len(content) > 800

    prefix = "[2026-12-25 | session_2026-12-25_01]"
    parts = split_ob_content_by_rules(content, context_prefix=prefix)

    assert len(parts) == 4
    assert all(not _is_heading_only_part(p, prefix) for p in parts)

    # Intro header stays attached to event #1; duplicate H1 is dropped.
    assert "Summary (Gemini Neon / TG) 2026.12.25" in parts[0]
    assert "1. 凌晨互动与日常" in parts[0]
    assert "6.30" in parts[0]
    assert "2026.12.25" in parts[0]
    assert "v1.1" in parts[0]
    assert "# session_2026-12-25_01" not in parts[0]

    # Each subsequent event is its own intact chunk (not chopped mid-event #3).
    assert _strip_prefix(parts[1], prefix).startswith("2. 心跳事务")
    assert "v1.1" in parts[1]
    assert _strip_prefix(parts[2], prefix).startswith("3. SLB实习入职")
    assert "整体节奏非常顺畅" in parts[2]
    assert "踩坑笔记" in parts[2]
    assert _strip_prefix(parts[3], prefix).startswith("4. 毕业论文实证")
    assert "双重备份" in parts[3]

    # Medium-length (>260 and <=800 chars) multi-event summary also splits cleanly along 1./2./3.
    medium_content = (
        "## Summary (Gemini Neon / TG) 2026.12.25: "
        "1. 早上6.30起床后完成了日常复盘，确认了工具脚本v1.1的配置清单与今日安排，精神状态很好，并把上午要沟通的几个问题提前写了下来，顺便检查了天气和出门路线。 "
        "2. 中午处理了心跳事务与队列巡检，清理掉过期提醒并确认所有后台任务正常执行没有堆积，顺手核对了一遍日志归档目录的磁盘占用情况与最近三次备份校验结果。 "
        "3. 晚上继续推进毕业论文实证回归与稳健性检验，整理完核心图表与回归系数解释说明，准备明早发给导师审阅并预约下周小组讨论时间。"
    )
    assert 260 < len(medium_content) <= 800
    med_parts = split_ob_content_by_rules(medium_content, context_prefix=prefix)
    assert len(med_parts) == 3
    assert "6.30" in med_parts[0] and "v1.1" in med_parts[0]
    assert _strip_prefix(med_parts[1], prefix).startswith("2. 中午处理了心跳事务")
    assert _strip_prefix(med_parts[2], prefix).startswith("3. 晚上继续推进毕业论文")


def test_oversized_single_numbered_event_subdivides_and_short_list_stays_one_part() -> None:
    # Short bucket <= 260 chars with numbered items stays 1 part.
    short_list = "清单：1. 买咖啡豆。 2. 取快递。 3. 整理桌面。"
    short_parts = split_ob_content_by_rules(short_list, context_prefix="[2026-12-25]")
    assert len(short_parts) == 1
    assert "1. 买咖啡豆" in short_parts[0] and "3. 整理桌面" in short_parts[0]

    # Oversized single numbered event (> 700 chars) subdivides cleanly while siblings stay intact.
    long_ev2 = "2. 超长事件：" + ("详细记录了多个步骤的排查过程、日志分析与最终验证结论，确保信息完整不丢失。" * 24)
    content = (
        "## Summary 2026.12.25:\n"
        "1. 短事件一：早上6.30喝了热美式，核对了今天的排期。\n"
        f"{long_ev2}\n"
        "3. 短事件三：晚上复盘总结并早点休息。"
    )
    parts = split_ob_content_by_rules(content, context_prefix="[2026-12-25]")
    assert len(parts) >= 4
    assert all(not _is_heading_only_part(p, "[2026-12-25]") for p in parts)
    assert "1. 短事件一" in parts[0]
    assert "3. 短事件三" in parts[-1]


def _make_ob_plain_bundle(base_dir: Path) -> tuple[Path, Path]:
    bundle_dir = base_dir / "ob_bundle"
    (bundle_dir / "data" / "feel").mkdir(parents=True)
    (bundle_dir / "data" / "feel" / "session_2026-12-25_01.md").write_text(
        "---\n"
        "id: feel_1\n"
        "name: session_2026-12-25_01\n"
        "sealed: 0\n"
        "created: '2026-12-25T21:00:00'\n"
        "---\n"
        "# session_2026-12-25_01\n\n"
        "## Summary 2026.12.25\n"
        "今天按计划完成了全部核心任务。\n",
        encoding="utf-8",
    )

    hist_db = bundle_dir / "data" / "bucket_history.sqlite3"
    conn = sqlite3.connect(str(hist_db))
    conn.execute(
        "CREATE TABLE letters (id INTEGER PRIMARY KEY, content TEXT, created_at TEXT, session_id TEXT, sealed INTEGER)"
    )
    conn.execute(
        "CREATE TABLE notes (note_id INTEGER PRIMARY KEY, created_at TEXT, author TEXT, via TEXT, text TEXT, sealed INTEGER, open_at TEXT, read_at TEXT, dismissed_at TEXT)"
    )
    conn.execute(
        "INSERT INTO letters VALUES (1, '重复的 session 信件内容。', '2026-12-25T21:05:00', 'session_2026-12-25_01', 0)"
    )
    conn.execute(
        "INSERT INTO notes VALUES (1, '2026-12-25T22:00:00', '婷', 'mcp', '记得早点睡。', 0, NULL, NULL, NULL)"
    )
    conn.commit()
    conn.close()

    tar_path = base_dir / "bundle.obplain.tar"
    with tarfile.open(tar_path, "w") as tf:
        for fp in sorted(bundle_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=fp.relative_to(bundle_dir).as_posix())
    return bundle_dir, tar_path


def test_ob_migration_skips_letters_by_default_and_imports_when_enabled(tmp_path: Path, capsys) -> None:
    bundle_dir, tar_path = _make_ob_plain_bundle(tmp_path)
    now_iso = "2026-12-28T12:00:00+08:00"

    # 1. Default dry-run skips `letters`, keeps `feel` + `notes`.
    cfg_default = RosemaryConfig(db_path=tmp_path / "default.db")
    for src in (bundle_dir, tar_path):
        rep = dry_run_ob_migration(src, cfg_default, split_mode="rule", now=now_iso)
        assert rep["include_letters"] is False
        assert rep["total_buckets"] == 2
        assert rep["routing_counts"]["diary"] == 2

    # 2. Default run_ob_migration imports feel_1 + note_1 only (NOT letter_1).
    svc_default = RosemaryService(cfg_default)
    res_default = run_ob_migration(svc_default, tar_path, split_mode="rule", now=now_iso)
    assert res_default["include_letters"] is False
    assert res_default["total_buckets"] == 2
    assert res_default["imported"] == 2
    with svc_default.db.read_conn() as conn:
        keys = {
            r["idempotency_key"]
            for r in conn.execute("SELECT idempotency_key FROM entries WHERE deleted_at IS NULL").fetchall()
        }
    assert keys == {"ob_migrate:feel_1", "ob_migrate:note_1"}

    # 3. include_letters=True imports feel_1 + note_1 + letter_1.
    cfg_with = RosemaryConfig(db_path=tmp_path / "with_letters.db")
    rep_with = dry_run_ob_migration(tar_path, cfg_with, split_mode="rule", include_letters=True, now=now_iso)
    assert rep_with["include_letters"] is True
    assert rep_with["total_buckets"] == 3

    svc_with = RosemaryService(cfg_with)
    res_with = run_ob_migration(svc_with, tar_path, split_mode="rule", include_letters=True, now=now_iso)
    assert res_with["include_letters"] is True
    assert res_with["total_buckets"] == 3
    assert res_with["imported"] == 3
    with svc_with.db.read_conn() as conn:
        keys_with = {
            r["idempotency_key"]
            for r in conn.execute("SELECT idempotency_key FROM entries WHERE deleted_at IS NULL").fetchall()
        }
    assert keys_with == {"ob_migrate:feel_1", "ob_migrate:note_1", "ob_migrate:letter_1"}

    # 4. CLI migrate-ob respects default (no flag) and --include-letters.
    cli_db = tmp_path / "cli.db"
    rc_def = cli_main(["--db", str(cli_db), "migrate-ob", "--source", str(tar_path), "--dry-run", "--now", now_iso])
    assert rc_def == 0
    out_def = json.loads(capsys.readouterr().out)
    assert out_def["include_letters"] is False
    assert out_def["total_buckets"] == 2

    rc_inc = cli_main(
        [
            "--db",
            str(cli_db),
            "migrate-ob",
            "--source",
            str(tar_path),
            "--dry-run",
            "--include-letters",
            "--now",
            now_iso,
        ]
    )
    assert rc_inc == 0
    out_inc = json.loads(capsys.readouterr().out)
    assert out_inc["include_letters"] is True
    assert out_inc["total_buckets"] == 3
