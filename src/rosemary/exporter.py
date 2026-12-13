"""Light/dark separated Markdown exporter for Rosemary."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rosemary.service import RosemaryService

_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_SUBDIR_BY_DOC_TYPE: dict[str, str] = {
    "boot": "boot",
    "topic": "topics",
    "diary": "diary",
}


def _escape_windows_reserved_stem(stem: str) -> str:
    """Safely escape Windows reserved device names (including dotted stems like 'CON.notes')."""
    base = stem.split(".", 1)[0].strip().upper()
    if base in _WINDOWS_RESERVED_NAMES:
        return f"_{stem}"
    return stem


def _safe_filename(slug: str, doc_type: str, doc_id: str) -> str:
    """Derive a cross-platform safe Markdown filename stem from a document slug."""
    prefix = f"{doc_type}:"
    raw = slug[len(prefix) :] if slug.startswith(prefix) else slug
    cleaned = _UNSAFE_FILENAME_RE.sub("_", raw.strip()).strip(" ._")
    if not cleaned:
        cleaned = _UNSAFE_FILENAME_RE.sub("_", doc_id).strip(" ._") or "document"
    cleaned = _escape_windows_reserved_stem(cleaned)
    return f"{cleaned}.md"


def _render_document_markdown(
    doc: sqlite3.Row,
    entries_with_segments: list[tuple[sqlite3.Row, list[dict[str, Any]]]],
    *,
    partition: str,
) -> str:
    """Render a document and its partition-filtered entries as clean UTF-8 Markdown."""
    lines: list[str] = [
        f"# {doc['title']}",
        "",
        f"- **Slug**: `{doc['slug']}`",
        f"- **Type**: `{doc['doc_type']}`",
        f"- **Partition**: `{partition}`",
    ]
    if doc["diary_date"]:
        lines.append(f"- **Diary Date**: `{doc['diary_date']}`")
    if doc["doc_type"] == "topic":
        lines.append(f"- **Category**: `{doc['category'] or 'code'}`")
        lines.append(f"- **Fixed Sensitivity**: `{doc['fixed_sensitivity'] or 'light'}`")
        lines.append(f"- **Status**: `{doc['status']}`")
        if doc["summary_hint"]:
            lines.append(f"- **Summary Hint**: {doc['summary_hint']}")
    if doc["doc_type"] == "boot" and doc["fixed_sensitivity"]:
        lines.append(f"- **Fixed Sensitivity**: `{doc['fixed_sensitivity']}`")
    if doc["deleted_at"]:
        lines.append(f"- **Deleted At**: `{doc['deleted_at']}`")

    for entry, segments in entries_with_segments:
        occurred_display = f"{entry['occurred_start']} ({entry['recorded_tz']})"
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Entry #{entry['seq']} — {occurred_display}",
                "",
                f"- **Occurred**: `{entry['occurred_start']}` (`{entry['recorded_tz']}`)",
            ]
        )
        if entry["occurred_end"]:
            lines.append(f"- **Occurred End**: `{entry['occurred_end']}`")
        lines.append(f"- **Archived (created_at)**: `{entry['created_at']}`")
        meta_bits = [
            f"**Entry ID**: `{entry['id']}`",
            f"**Author**: `{entry['author']}`",
            f"**Version**: `v{entry['version']}`",
        ]
        if entry["window_id"]:
            meta_bits.append(f"**Window**: `{entry['window_id']}`")
        if entry["deleted_at"]:
            meta_bits.append(f"**Deleted At**: `{entry['deleted_at']}`")
        lines.append("- " + " | ".join(meta_bits))
        lines.append("")

        for seg in segments:
            flags: list[str] = []
            if seg.get("verbatim"):
                flags.append("verbatim")
            if seg.get("playful"):
                flags.append("playful")
            if seg.get("keep_longer"):
                flags.append("keep_longer")
            flag_suffix = f" `[{', '.join(flags)}]`" if flags else ""
            if len(segments) > 1 or flags:
                lines.append(f"### Segment `{seg.get('seg_id', 'seg')}` ({seg.get('sensitivity', partition)}){flag_suffix}")
                lines.append("")
            lines.append(str(seg.get("content", "")).rstrip())
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_partition(
    root_dir: Path,
    docs: list[sqlite3.Row],
    entries_by_doc: dict[str, list[sqlite3.Row]],
    *,
    partition: str,
) -> dict[str, Any]:
    """Write either the 'light' or 'dark' export directory tree with strict isolation."""
    boot_dir = root_dir / "boot"
    topics_dir = root_dir / "topics"
    diary_dir = root_dir / "diary"
    boot_dir.mkdir(parents=True, exist_ok=True)
    topics_dir.mkdir(parents=True, exist_ok=True)
    diary_dir.mkdir(parents=True, exist_ok=True)

    bucket_files: dict[str, list[str]] = {
        "boot": [],
        "topic": [],
        "diary": [],
    }
    used_names: dict[str, set[str]] = {
        "boot": set(),
        "topic": set(),
        "diary": set(),
    }
    written_paths: set[Path] = set()
    total_entries = 0
    total_segments = 0

    for doc in docs:
        doc_type = doc["doc_type"]
        if doc_type not in _SUBDIR_BY_DOC_TYPE:
            continue

        # Strict fixed_sensitivity isolation:
        # - light/ partition NEVER exports any document with fixed_sensitivity='dark' (neither dark boot nor dark topic).
        # - dark/ partition skips light boot documents; dark topics export all their non-empty segments into dark/topics/.
        if partition == "light" and doc["fixed_sensitivity"] == "dark":
            continue
        if doc_type == "boot" and doc["fixed_sensitivity"] != partition:
            continue

        is_dark_topic_in_dark_partition = (
            partition == "dark" and doc_type == "topic" and doc["fixed_sensitivity"] == "dark"
        )

        doc_entries = entries_by_doc.get(doc["id"], [])
        filtered_entries: list[tuple[sqlite3.Row, list[dict[str, Any]]]] = []
        for entry in doc_entries:
            try:
                raw_segments = json.loads(entry["raw_segments_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            matching = [
                seg
                for seg in raw_segments
                if isinstance(seg, dict)
                and (is_dark_topic_in_dark_partition or seg.get("sensitivity") == partition)
                and isinstance(seg.get("content"), str)
                and seg["content"].strip()
            ]
            if matching:
                filtered_entries.append((entry, matching))
                total_entries += 1
                total_segments += len(matching)

        # Never emit dark-only diary/topic files into light/ (or empty files in dark/).
        if not filtered_entries:
            continue

        filename = _safe_filename(doc["slug"] or doc["id"], doc_type, doc["id"])
        if filename.lower() in used_names[doc_type]:
            stem = Path(filename).stem
            suffix_idx = 2
            while f"{stem}_{suffix_idx}.md".lower() in used_names[doc_type]:
                suffix_idx += 1
            filename = f"{stem}_{suffix_idx}.md"
        used_names[doc_type].add(filename.lower())

        subdir = root_dir / _SUBDIR_BY_DOC_TYPE[doc_type]
        target_path = subdir / filename
        markdown_text = _render_document_markdown(doc, filtered_entries, partition=partition)
        target_path.write_text(markdown_text, encoding="utf-8", newline="\n")
        written_paths.add(target_path.resolve())
        bucket_files[doc_type].append(str(target_path))

    # Clean stale obsolete .md files left behind from previous exports (e.g., light->dark or soft-deleted docs).
    removed_stale_files: list[str] = []
    for subdir in (boot_dir, topics_dir, diary_dir):
        for existing in sorted(subdir.iterdir(), key=lambda p: p.name.lower()):
            if existing.is_file() and existing.suffix.lower() == ".md":
                if existing.resolve() not in written_paths:
                    existing.unlink()
                    removed_stale_files.append(str(existing))

    return {
        "root": str(root_dir),
        "boot_files": bucket_files["boot"],
        "topic_files": bucket_files["topic"],
        "diary_files": bucket_files["diary"],
        "removed_stale_files": removed_stale_files,
        "total_files": len(bucket_files["boot"]) + len(bucket_files["topic"]) + len(bucket_files["diary"]),
        "total_entries": total_entries,
        "total_segments": total_segments,
    }


def export_markdown(
    service: RosemaryService,
    output_dir: str | Path,
    *,
    include_dark: bool = False,
    include_archived: bool = True,
    include_deleted: bool = False,
) -> dict[str, Any]:
    """Export Rosemary documents to light/dark separated Markdown directories.

    - Always writes strictly light content into `<output_dir>/light/{boot,topics,diary}/`.
    - Only when `include_dark=True` writes strictly dark content into `<output_dir>/dark/{boot,topics,diary}/`.
    - Presents `occurred_start` + `recorded_tz` prominently as primary timestamp, with `created_at` secondary.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    doc_clauses: list[str] = []
    if not include_deleted:
        doc_clauses.append("deleted_at IS NULL")
    if not include_archived:
        doc_clauses.append("(doc_type != 'topic' OR status = 'active')")
    doc_where = f"WHERE {' AND '.join(doc_clauses)}" if doc_clauses else ""

    entry_where = "" if include_deleted else "WHERE deleted_at IS NULL"

    with service.db.read_conn() as conn:
        docs = conn.execute(
            f"""
            SELECT *
            FROM documents
            {doc_where}
            ORDER BY
                CASE doc_type WHEN 'boot' THEN 0 WHEN 'topic' THEN 1 ELSE 2 END ASC,
                diary_date ASC,
                slug ASC
            """
        ).fetchall()

        entry_rows = conn.execute(
            f"""
            SELECT *
            FROM entries
            {entry_where}
            ORDER BY doc_id ASC, seq ASC, id ASC
            """
        ).fetchall()

    entries_by_doc: dict[str, list[sqlite3.Row]] = {}
    for row in entry_rows:
        entries_by_doc.setdefault(row["doc_id"], []).append(row)

    light_summary = _write_partition(
        out_root / "light",
        docs,
        entries_by_doc,
        partition="light",
    )

    dark_summary: dict[str, Any] | None = None
    if include_dark:
        dark_summary = _write_partition(
            out_root / "dark",
            docs,
            entries_by_doc,
            partition="dark",
        )

    return {
        "output_dir": str(out_root),
        "include_dark": include_dark,
        "include_archived": include_archived,
        "include_deleted": include_deleted,
        "light": light_summary,
        "dark": dark_summary,
    }
