"""OB (Ombre-Brain) 700+ bucket migration tool with Dry-Run, conservative dark defaults, and low-cost derivation."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import tarfile
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from rosemary.config import RosemaryConfig
from rosemary.errors import ValidationError
from rosemary.providers import EmbeddingProvider, pack_vector, rule_split_segment
from rosemary.sensitivity import SensitivityScanner
from rosemary.time_utils import compute_diary_date, get_zoneinfo, iso_week_key, parse_iso, to_user_tz

if TYPE_CHECKING:
    from rosemary.service import RosemaryService

OB_SHORT_THRESHOLD = 800
OB_SUMMARY_WINDOW_DAYS = 35
OB_MIGRATION_JOB_PRIORITY = 10
OB_RULE_SPLIT_CHUNK_CHARS = 700
OB_NUMBERED_EVENT_SPLIT_MIN_CHARS = 260
OB_UNDATED_FALLBACK_DATE = "1970-01-01"

_VALID_SPLIT_MODES = frozenset({"rule", "llm"})
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNIX_LONG_DIGIT_RE = re.compile(r"^\d{9,}(?:\.\d+)?$")
_UNIX_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+\S")
_H1_LINE_RE = re.compile(r"^#\s+(.+)$")
_NUMBERED_EVENT_RE = re.compile(
    r"(?:^|(?<=[。！？!?；;：\n:）)》」”\"』】\]])|(?<=[A-Za-z\u4e00-\u9fff]\.))\s*(\d{1,2})\.\s+(?=[*_`~【\[（(《「“\"']*[\u4e00-\u9fffA-Za-z])",
    re.MULTILINE,
)
_SLUG_CLEAN_RE = re.compile(r"[^\w\u4e00-\u9fff-]+")

_PINNED_KINDS = frozenset({"pinned", "boot", "core", "profile", "rules", "code_rules", "intimate"})
_TOPIC_KINDS = frozenset({"topic", "project", "subject", "专题", "项目"})
_DIARY_KINDS = frozenset({"diary", "session", "daily", "journal", "chat", "log", "日常"})

_DARK_SENS_VALUES = frozenset({"dark", "intimate", "nsfw", "private", "secret", "restricted", "sealed"})
_LIGHT_SENS_VALUES = frozenset({"light", "public", "safe", "normal"})

_SUSPECTED_SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "nsfw",
    "intimate",
    "erotic",
    "kink",
    "fetish",
    "secret",
    "private",
    "sex",
    "r18",
    "亲密",
    "私密",
    "秘密",
    "敏感",
    "隐私",
    "情欲",
    "色色",
    "调教",
    "床事",
    "性爱",
    "做爱",
    "禁区",
)
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _compile_suspected_keyword_pattern(keyword: str) -> re.Pattern[str]:
    escaped = re.escape(keyword)
    prefix = r"(?<![A-Za-z0-9])" if _ASCII_ALNUM_RE.match(keyword[0]) else ""
    suffix = r"(?![A-Za-z0-9])" if _ASCII_ALNUM_RE.match(keyword[-1]) else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


_SUSPECTED_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, _compile_suspected_keyword_pattern(kw)) for kw in _SUSPECTED_SENSITIVE_KEYWORDS
)


def _find_suspected_sensitive_keywords(
    *,
    title: str,
    tags: list[str],
    scanner: SensitivityScanner,
) -> list[str]:
    """Scan title and tags for privacy/intimate/secret keywords or explicit wordlist terms."""
    metadata_parts = [p for p in (title, *tags) if p and p.strip()]
    if not metadata_parts:
        return []
    haystack = "\n".join(metadata_parts)
    matched: list[str] = []
    seen: set[str] = set()
    for kw, pattern in _SUSPECTED_SENSITIVE_PATTERNS:
        if pattern.search(haystack) is not None:
            key = kw.casefold()
            if key not in seen:
                seen.add(key)
                matched.append(kw)
    for term in scanner.scan(haystack):
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            matched.append(term)
    return matched

_CODE_BOOT_KEYWORDS = ("code_rules", "code", "coding", "dev", "engineering", "写代码", "代码规矩", "工程")
_RULES_BOOT_KEYWORDS = ("rules", "rule", "habit", "guideline", "规矩", "习惯", "相处", "规则", "协议", "底线")

_TOPIC_IDEA_VALUES = frozenset({"idea", "ideas", "inspiration", "brainstorm", "灵感", "想法"})
_TOPIC_PERSONAL_VALUES = frozenset({"personal", "private", "life", "intimate", "nsfw", "私人", "个人", "私密"})
_TOPIC_CODE_VALUES = frozenset({"code", "coding", "dev", "engineering", "tech", "software", "代码", "工程", "开发"})
_TOPIC_GENERIC_KIND_VALUES = frozenset({"topic", "project", "subject", "专题", "项目"})


def _new_part_id() -> str:
    return f"prt_{uuid.uuid4().hex[:16]}"


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def _is_explicit_false(value: Any) -> bool:
    if isinstance(value, bool):
        return value is False
    if isinstance(value, (int, float)):
        return value == 0
    if isinstance(value, str):
        return value.strip().lower() in {"0", "false", "no", "n", "off"}
    return False


def _parse_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(t).strip() for t in parsed if str(t).strip()]
            except json.JSONDecodeError:
                pass
        return [piece.strip() for piece in re.split(r"[,;，；\s]+", stripped) if piece.strip()]
    return [str(raw).strip()] if str(raw).strip() else []


def _slugify(value: str, fallback: str) -> str:
    cleaned = value.strip()
    if cleaned.startswith("topic:"):
        cleaned = cleaned[len("topic:") :].strip()
    cleaned = cleaned.lower().replace(" ", "-").replace("_", "-")
    cleaned = _SLUG_CLEAN_RE.sub("-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or fallback


def _epoch_to_iso(ts_val: float, *, user_tz: str) -> str | None:
    if not math.isfinite(ts_val):
        return None
    # Normalize microseconds (>= 1e14) or milliseconds (>= 1e11) into Unix seconds.
    if abs(ts_val) >= 1e14:
        ts_val = ts_val / 1_000_000.0
    elif abs(ts_val) >= 1e11:
        ts_val = ts_val / 1_000.0
    try:
        dt = datetime.fromtimestamp(ts_val, tz=get_zoneinfo(user_tz))
        return dt.isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return None


def _parse_ob_timestamp(raw_ts: Any, *, user_tz: str) -> str | None:
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, datetime):
        return parse_iso(raw_ts, default_tz=user_tz).isoformat(timespec="seconds")
    if isinstance(raw_ts, date):
        return parse_iso(f"{raw_ts.isoformat()}T12:00:00", default_tz=user_tz).isoformat(timespec="seconds")
    if isinstance(raw_ts, (int, float)):
        return _epoch_to_iso(float(raw_ts), user_tz=user_tz)
    if not isinstance(raw_ts, str):
        return None
    cleaned = raw_ts.strip()
    if not cleaned:
        return None
    if _DATE_ONLY_RE.match(cleaned):
        # Anchor date-only strings at 12:00 local time so non-zero day_cutoff never shifts the date.
        cleaned = f"{cleaned}T12:00:00"
    elif _UNIX_LONG_DIGIT_RE.match(cleaned):
        return _epoch_to_iso(float(cleaned), user_tz=user_tz)
    try:
        return parse_iso(cleaned, default_tz=user_tz).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        if _UNIX_NUMERIC_RE.match(cleaned):
            return _epoch_to_iso(float(cleaned), user_tz=user_tz)
        return None


def _is_sqlite_file(path: Path) -> bool:
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        return True
    try:
        with open(path, "rb") as fh:
            header = fh.read(16)
        return header == b"SQLite format 3\x00"
    except OSError:
        return False


_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
_OB_PLAIN_LAYERS = ("permanent", "dynamic", "feel", "archive")
_OB_CODE_DOMAINS = frozenset({"编程", "数字", "ai", "code", "coding", "dev", "engineering", "tech", "开发", "工程", "技术"})
_OB_IDEA_DOMAINS = frozenset({"兴趣", "创作", "灵感", "想法", "idea", "ideas"})


def _unquote_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text or text in {"null", "Null", "NULL", "~", "None"}:
        return None
    if (len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}):
        inner = text[1:-1]
        if text[0] == "'":
            return inner.replace("''", "'")
        return inner.replace('\\"', '"').replace("\\n", "\n")
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_unquote_yaml_scalar(part) for part in inner.split(",") if part.strip()]
    if re.fullmatch(r"-?\d+", text):
        try:
            return int(text)
        except ValueError:
            return text
    if re.fullmatch(r"-?\d+\.\d+", text):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def _parse_ob_markdown_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML-style frontmatter in OB plain markdown files without external PyYAML."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text.strip()

    fm_block = match.group(1)
    body = raw_text[match.end() :].strip()
    meta: dict[str, Any] = {}
    current_list_key: str | None = None

    for line in fm_block.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stripped = line.lstrip()
        # Capture both column-0 (`- item`) and indented (`  - item`) YAML list items.
        if current_list_key is not None and stripped.startswith("- "):
            item_raw = stripped[2:].strip()
            if isinstance(meta.get(current_list_key), list):
                meta[current_list_key].append(_unquote_yaml_scalar(item_raw))
            continue
        if not line[0].isspace():
            current_list_key = None
            if ":" not in line:
                continue
            key_raw, val_raw = line.split(":", 1)
            key = key_raw.strip()
            val_str = val_raw.strip()
            if not key:
                continue
            if val_str == "":
                meta[key] = []
                current_list_key = key
            else:
                meta[key] = _unquote_yaml_scalar(val_str)
            continue

    # Normalize empty list placeholders whose children were nested mappings, not scalar lists.
    for key, val in list(meta.items()):
        if val == []:
            meta[key] = []
    return meta, body


def _detect_ob_plain_data_dir(root: Path) -> Path | None:
    candidates = [root / "data", root]
    for cand in candidates:
        if cand.is_dir() and any((cand / layer).is_dir() for layer in _OB_PLAIN_LAYERS):
            return cand
    return None


def _resolve_ob_plain_topic_category(domains: list[str], subdir: str) -> str:
    tokens = {d.strip().lower() for d in domains if d.strip()}
    if subdir.strip():
        tokens.add(subdir.strip().lower())
    if tokens & _OB_CODE_DOMAINS:
        return "code"
    if tokens & _OB_IDEA_DOMAINS:
        return "idea"
    return "personal"


def _load_ob_plain_dir(root: Path, *, include_letters: bool = False) -> list[dict[str, Any]]:
    """Load buckets + notes (and optionally letters) from an extracted `ob-backup-plain-v1` directory."""
    data_dir = _detect_ob_plain_data_dir(root)
    if data_dir is None:
        raise ValidationError(
            f"Directory {root} does not look like an OB plain backup (expected permanent/dynamic/feel/archive).",
            code="invalid_ob_dir",
        )

    records: list[dict[str, Any]] = []
    for layer in _OB_PLAIN_LAYERS:
        layer_dir = data_dir / layer
        if not layer_dir.is_dir():
            continue
        for md_path in sorted(layer_dir.rglob("*.md")):
            raw_text = md_path.read_text(encoding="utf-8-sig", errors="replace")
            fm, body = _parse_ob_markdown_frontmatter(raw_text)
            rel_parent = md_path.parent.relative_to(layer_dir)
            subdir = "" if str(rel_parent) == "." else rel_parent.as_posix()

            raw_id = fm.get("id")
            if raw_id is not None and str(raw_id).strip():
                ob_id = str(raw_id).strip()
            else:
                stem = md_path.stem
                ob_id = stem.rsplit("_", 1)[-1] if "_" in stem else stem

            raw_name = fm.get("name") or fm.get("title")
            if isinstance(raw_name, str) and raw_name.strip():
                title = raw_name.strip()
            else:
                stem = md_path.stem
                suffix = f"_{ob_id}"
                title = stem[: -len(suffix)] if stem.endswith(suffix) and len(stem) > len(suffix) else stem

            domains = _parse_tags(fm.get("domain"))
            tags = _parse_tags(fm.get("tags"))
            tags.append(f"ob_layer:{layer}")
            if subdir:
                tags.append(f"ob_subdir:{subdir}")
            for dom in domains:
                if dom not in tags:
                    tags.append(dom)

            # Prefer full ISO timestamp in `created` over date-only `created_at`.
            occurred_ts = fm.get("created") or fm.get("created_at") or fm.get("updated_at")
            is_pinned = layer == "permanent" and _is_truthy(fm.get("pinned"))
            is_sealed = _is_truthy(fm.get("sealed"))

            if is_pinned:
                kind = "pinned"
                topic_category = None
            elif layer in {"permanent", "dynamic"}:
                kind = "topic"
                topic_category = _resolve_ob_plain_topic_category(domains, subdir)
            else:
                kind = "diary"
                topic_category = None

            item: dict[str, Any] = {
                "id": ob_id,
                "title": title,
                "name": title,
                "content": body,
                "kind": kind,
                "pinned": is_pinned,
                "sealed": is_sealed,
                # Legacy OB buckets without explicit `sealed` default to light and still pass wordlist guard.
                "sensitivity": "dark" if is_sealed else "light",
                "occurred_start": occurred_ts,
                "created_at": fm.get("created_at") or fm.get("created"),
                "updated_at": fm.get("updated_at"),
                "tags": tags,
                "superseded_at": fm.get("superseded_at"),
                "superseded_by": fm.get("superseded_by"),
                "deleted_at": fm.get("deleted_at"),
                "is_deleted": fm.get("is_deleted") or fm.get("deleted"),
                "status": fm.get("status"),
                "ob_source_layer": layer,
                "ob_source_relpath": md_path.relative_to(data_dir).as_posix(),
            }
            if topic_category is not None:
                item["topic_category"] = topic_category
            records.append(item)

    # Also import `letters` and `notes` from bucket_history.sqlite3 when present.
    history_db = data_dir / "bucket_history.sqlite3"
    if history_db.is_file() and _is_sqlite_file(history_db):
        conn = sqlite3.connect(f"file:{history_db}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON")
            table_names = {
                str(r["name"]).lower()
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
            if include_letters and "letters" in table_names:
                for row in conn.execute(
                    "SELECT id, content, created_at, session_id, sealed FROM letters ORDER BY id ASC"
                ).fetchall():
                    body = str(row["content"] or "").strip()
                    if not body:
                        continue
                    is_sealed = _is_truthy(row["sealed"])
                    session_id = str(row["session_id"] or "").strip()
                    title = f"OB信件 #{row['id']}" + (f" ({session_id})" if session_id else "")
                    records.append(
                        {
                            "id": f"letter_{row['id']}",
                            "title": title,
                            "content": body,
                            "kind": "diary",
                            "sealed": is_sealed,
                            "sensitivity": "dark" if is_sealed else "light",
                            "occurred_start": row["created_at"],
                            "created_at": row["created_at"],
                            "tags": ["ob_letter", "ob_layer:letters"],
                            "ob_source_layer": "letters",
                        }
                    )
            if "notes" in table_names:
                for row in conn.execute(
                    "SELECT note_id, created_at, author, via, text, sealed, open_at, read_at, dismissed_at "
                    "FROM notes ORDER BY note_id ASC"
                ).fetchall():
                    body = str(row["text"] or "").strip()
                    if not body:
                        continue
                    is_sealed = _is_truthy(row["sealed"])
                    raw_author = str(row["author"] or "").strip()
                    author = "user_quote" if raw_author and raw_author.lower() not in {"assistant", "ai", "system"} else "mixed"
                    records.append(
                        {
                            "id": f"note_{row['note_id']}",
                            "title": f"OB纸条 #{row['note_id']}" + (f" ({raw_author})" if raw_author else ""),
                            "content": body,
                            "kind": "diary",
                            "sealed": is_sealed,
                            "sensitivity": "dark" if is_sealed else "light",
                            "occurred_start": row["created_at"],
                            "created_at": row["created_at"],
                            "author": author,
                            "tags": ["ob_note", "ob_layer:notes"],
                            "ob_source_layer": "notes",
                        }
                    )
        finally:
            conn.close()

    return records


def _is_relevant_ob_tar_member(member_name: str) -> bool:
    norm = member_name.replace("\\", "/").lstrip("./")
    if norm == "manifest.json":
        return True
    if norm.endswith("bucket_history.sqlite3"):
        return True
    if norm.endswith(".md"):
        parts = norm.split("/")
        return any(layer in parts for layer in _OB_PLAIN_LAYERS)
    return False


def _load_ob_plain_tar(tar_path: Path, *, include_letters: bool = False) -> list[dict[str, Any]]:
    """Safely extract only markdown buckets & bucket_history.sqlite3 from an OB `.obplain.tar` archive."""
    with tempfile.TemporaryDirectory(prefix="rosemary_obplain_") as tmpdir:
        tmp_root = Path(tmpdir).resolve()
        with tarfile.open(tar_path, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if not _is_relevant_ob_tar_member(member.name):
                    continue
                rel = Path(member.name.replace("\\", "/").lstrip("/"))
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValidationError(
                        f"Unsafe tar member path rejected: {member.name!r}",
                        code="unsafe_tar_member",
                    )
                dest = (tmp_root / rel).resolve()
                try:
                    dest.relative_to(tmp_root)
                except ValueError as exc:
                    raise ValidationError(
                        f"Unsafe tar member path rejected: {member.name!r}",
                        code="unsafe_tar_member",
                    ) from exc
                dest.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with extracted, open(dest, "wb") as out_fh:
                    while True:
                        chunk = extracted.read(65536)
                        if not chunk:
                            break
                        out_fh.write(chunk)
        return _load_ob_plain_dir(tmp_root, include_letters=include_letters)


def load_ob_buckets(source_path: str | Path, *, include_letters: bool = False) -> list[dict[str, Any]]:
    """Load OB buckets from JSON/JSONL, SQLite (`memories`/`buckets`), or `ob-backup-plain-v1` tar/dir."""
    path = Path(source_path)
    if not path.exists():
        raise ValidationError(f"OB migration source path not found: {path}", code="source_not_found")

    if path.is_dir():
        return _load_ob_plain_dir(path, include_letters=include_letters)

    if not path.is_file():
        raise ValidationError(f"OB migration source file not found: {path}", code="source_not_found")

    if (
        path.name.lower().endswith((".obplain.tar", ".tar", ".tar.gz", ".tgz"))
        or tarfile.is_tarfile(path)
    ):
        return _load_ob_plain_tar(path, include_letters=include_letters)

    if _is_sqlite_file(path):
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON")
            table_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            tables_by_lower = {str(r["name"]).lower(): str(r["name"]) for r in table_rows}
            table_name = tables_by_lower.get("memories") or tables_by_lower.get("buckets")
            if not table_name:
                raise ValidationError(
                    f"SQLite source {path} has neither 'memories' nor 'buckets' table.",
                    code="ob_table_not_found",
                )
            rows = conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
            records: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                for json_col in ("tags", "meta", "metadata", "meta_json"):
                    val = item.get(json_col)
                    if isinstance(val, str) and val.strip().startswith(("[", "{")):
                        try:
                            item[json_col] = json.loads(val)
                        except json.JSONDecodeError:
                            pass
                records.append(item)
            return records
        finally:
            conn.close()

    raw_text = path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return []

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        items: list[dict[str, Any]] = []
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"Invalid JSONL at line {lineno} in {path}: {exc}",
                    code="invalid_ob_jsonl",
                ) from exc
            if not isinstance(parsed, dict):
                raise ValidationError(
                    f"Expected JSON object at line {lineno} in {path}, got {type(parsed).__name__}",
                    code="invalid_ob_jsonl",
                )
            items.append(parsed)
        return items

    try:
        parsed_root = json.loads(raw_text)
    except json.JSONDecodeError:
        # Fallback: try JSONL even if extension is .json / .txt
        items = []
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"Failed to parse OB source {path} as JSON or JSONL (line {lineno}): {exc}",
                    code="invalid_ob_json",
                ) from exc
            if not isinstance(obj, dict):
                raise ValidationError(
                    f"Expected JSON object at line {lineno} in {path}",
                    code="invalid_ob_json",
                )
            items.append(obj)
        return items

    if isinstance(parsed_root, list):
        if not all(isinstance(item, dict) for item in parsed_root):
            raise ValidationError("Every item in OB JSON array must be an object.", code="invalid_ob_json")
        return list(parsed_root)

    if isinstance(parsed_root, dict):
        for key in ("buckets", "memories", "items", "data"):
            val = parsed_root.get(key)
            if isinstance(val, list):
                if not all(isinstance(item, dict) for item in val):
                    raise ValidationError(
                        f"Every item in OB JSON '{key}' list must be an object.",
                        code="invalid_ob_json",
                    )
                return list(val)

    raise ValidationError(
        f"Unsupported OB JSON structure in {path}; expected array or object with 'buckets'/'memories'.",
        code="invalid_ob_json",
    )


def _find_numbered_event_starts(text: str) -> list[int]:
    """Return character offsets of sequential numbered event items (1., 2., 3., ...)."""
    starts: list[int] = []
    expected = 1
    for m in _NUMBERED_EVENT_RE.finditer(text):
        num = int(m.group(1))
        if num == expected:
            starts.append(m.start(1))
            expected += 1
    return starts


def _is_pure_heading_line(line: str) -> bool:
    """Return True if a line is a standalone Markdown heading with no inline prose/event body."""
    s = line.strip()
    if not _HEADING_LINE_RE.match(s):
        return False
    if len(s) > 120:
        return False
    if any(ch in s for ch in ("。", "！", "？")):
        return False
    if len(_find_numbered_event_starts(s)) >= 2:
        return False
    return True


def _has_body_lines(lines: Iterable[str]) -> bool:
    """Return True if at least one non-blank line contains body text (not a pure Markdown heading)."""
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if not _is_pure_heading_line(s):
            return True
    return False


def _strip_redundant_leading_h1(text: str, context_prefix: str) -> str:
    """Drop a standalone leading `# <heading>` when it duplicates `context_prefix` and body text follows."""
    if not context_prefix.strip():
        return text
    lines = text.splitlines()
    if len(lines) < 2:
        return text
    first = lines[0].strip()
    m = _H1_LINE_RE.match(first)
    if not m or not _is_pure_heading_line(first):
        return text
    h1_title = m.group(1).strip()
    if not h1_title:
        return text
    rest = "\n".join(lines[1:]).strip()
    if not rest or not _has_body_lines(rest.splitlines()):
        return text
    if h1_title.casefold() in context_prefix.casefold():
        return rest
    return text


def _group_markdown_sections(text: str) -> list[str]:
    """Group lines by Markdown headings without ever emitting a heading-only section."""
    sections: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        if _HEADING_LINE_RE.match(line.strip()) and buf and _has_body_lines(buf):
            joined = "\n".join(buf).strip()
            if joined:
                sections.append(joined)
            buf = [line]
        else:
            buf.append(line)
    if buf:
        joined = "\n".join(buf).strip()
        if joined and (_has_body_lines(buf) or not sections):
            sections.append(joined)
    return sections


def _split_numbered_events(section: str) -> list[str] | None:
    """Split a section >260 chars with >=2 sequential numbered items (1., 2., ...) into clean event chunks."""
    if len(section) <= OB_NUMBERED_EVENT_SPLIT_MIN_CHARS:
        return None
    starts = _find_numbered_event_starts(section)
    if len(starts) < 2:
        return None

    first_start = starts[0]
    raw_intro = section[:first_start]
    intro = raw_intro.strip()

    items: list[str] = []
    for idx, pos in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(section)
        piece = section[pos:end].strip()
        if piece:
            items.append(piece)

    if len(items) < 2:
        return None

    if intro:
        if len(intro) <= 220 or not _has_body_lines(intro.splitlines()):
            trailing_ws = raw_intro[len(raw_intro.rstrip()) :]
            sep = "\n" if "\n" in trailing_ws else (" " if trailing_ws else "")
            items[0] = f"{intro}{sep}{items[0]}"
        else:
            items.insert(0, intro)

    return items


def _merge_orphan_heading_chunks(chunks: list[str]) -> list[str]:
    """Attach any heading-only chunk to the following body chunk so no orphan heading part is emitted."""
    merged: list[str] = []
    pending_headings: list[str] = []
    for chunk in chunks:
        cleaned = chunk.strip()
        if not cleaned:
            continue
        if not _has_body_lines(cleaned.splitlines()):
            pending_headings.append(cleaned)
            continue
        if pending_headings:
            merged.append("\n".join([*pending_headings, cleaned]))
            pending_headings.clear()
        else:
            merged.append(cleaned)
    if pending_headings and not merged:
        merged.append("\n".join(pending_headings))
    return merged


def split_ob_content_by_rules(
    content: str,
    *,
    context_prefix: str = "",
    max_chars: int = OB_RULE_SPLIT_CHUNK_CHARS,
) -> list[str]:
    """Zero-LLM splitter for OB buckets using Markdown headings, numbered event lists, paragraphs, and sentences."""
    stripped = content.strip()
    if not stripped:
        return []

    prefix = f"{context_prefix.strip()} " if context_prefix.strip() else ""
    cleaned = _strip_redundant_leading_h1(stripped, context_prefix)

    # Short buckets stay 1 part unless they contain a multi-event numbered list (>260 chars).
    if len(cleaned) <= OB_SHORT_THRESHOLD:
        if len(cleaned) > OB_NUMBERED_EVENT_SPLIT_MIN_CHARS:
            sections = _group_markdown_sections(cleaned)
            event_pieces: list[str] = []
            did_split_events = False
            for sec in sections:
                numbered = _split_numbered_events(sec)
                if numbered is not None:
                    did_split_events = True
                    for item in numbered:
                        if len(item) <= max_chars:
                            event_pieces.append(item)
                        else:
                            event_pieces.extend(rule_split_segment(item, max_chars=max_chars) or [item])
                else:
                    event_pieces.append(sec)
            if did_split_events:
                merged = _merge_orphan_heading_chunks(event_pieces)
                return [f"{prefix}{piece}".strip() for piece in merged if piece.strip()]
        return [f"{prefix}{cleaned}".strip()]

    # First group by Markdown headings so each section retains its heading context without orphan headings.
    sections = _group_markdown_sections(cleaned)

    pieces: list[str] = []
    for sec in sections:
        numbered = _split_numbered_events(sec)
        if numbered is not None:
            for item in numbered:
                if len(item) <= max_chars:
                    pieces.append(item)
                else:
                    pieces.extend(rule_split_segment(item, max_chars=max_chars) or [item])
            continue
        if len(sec) <= max_chars:
            pieces.append(sec)
        else:
            sub_chunks = rule_split_segment(sec, max_chars=max_chars)
            pieces.extend(sub_chunks or [sec])

    merged = _merge_orphan_heading_chunks(pieces)
    return [f"{prefix}{piece}".strip() for piece in merged if piece.strip()]


@dataclass
class PlannedBucket:
    """Normalized routing and derivation plan for a single OB bucket."""

    ob_id: str
    idempotency_key: str
    action: str  # 'import' | 'skip'
    skip_reason: str | None = None
    target_type: str = "diary"  # 'boot' | 'topic' | 'diary'
    target_slug: str = ""
    topic_category: str | None = None
    title: str = ""
    content: str = ""
    char_count: int = 0
    sensitivity: str = "dark"
    conservative_dark: bool = False
    conservative_dark_reasons: list[str] = field(default_factory=list)
    suspected_sensitive_keywords: list[str] = field(default_factory=list)
    superseded: bool = False
    superseded_at: str | None = None
    occurred_start: str = ""
    diary_date: str | None = None
    missing_timestamp: bool = False
    ambiguous_classification: bool = False
    raw_kind: str = ""
    raw_status: str = ""
    tags: list[str] = field(default_factory=list)
    author: str = "mixed"
    verbatim: bool = False
    playful: bool = False
    keep_longer: bool = False
    derivation_strategy: str = "rule_direct"  # 'rule_direct' | 'rule_split' | 'llm_split'
    estimated_parts: int = 1
    in_recent_35d: bool = False
    ob_source_layer: str | None = None
    ob_source_relpath: str | None = None
    disambiguated_from_ob_id: str | None = None
    provenance_meta: dict[str, Any] = field(default_factory=dict)


_OB_LAYER_PRIORITY: dict[str, int] = {
    "permanent": 0,
    "dynamic": 1,
    "feel": 2,
    "letters": 3,
    "notes": 3,
    "archive": 4,
}


def _disambiguate_duplicate_ob_ids(plans: list[PlannedBucket]) -> None:
    """Resolve duplicate `ob_id` entries within a single OB migration batch deterministically.

    - Unique `ob_id` entries keep `ob_migrate:<ob_id>` untouched.
    - Exact duplicate content under the same `ob_id` is marked `skip` (`duplicate_in_source`).
    - Different content sharing the same `ob_id` (e.g. active layer vs `archive/` snapshot):
      the highest-priority layer (permanent > dynamic > feel > other > archive) keeps
      `ob_migrate:<ob_id>`, and remaining distinct variants receive deterministic keys
      `ob_migrate:<ob_id>:<8-hex>` based on relpath/layer/content hash so retries stay idempotent.
    """
    import_indices_by_ob_id: dict[str, list[int]] = {}
    used_keys: set[str] = set()
    for idx, plan in enumerate(plans):
        if plan.action != "import":
            continue
        import_indices_by_ob_id.setdefault(plan.ob_id, []).append(idx)
        used_keys.add(plan.idempotency_key)

    for ob_id, indices in import_indices_by_ob_id.items():
        if len(indices) <= 1:
            continue

        # Order so active layers win the primary bare key over `archive/` snapshots.
        ordered_indices = sorted(
            indices,
            key=lambda i: (
                _OB_LAYER_PRIORITY.get((plans[i].ob_source_layer or "").strip().lower(), 3),
                i,
            ),
        )
        seen_content_hashes: set[str] = set()
        primary_kept = False

        for i in ordered_indices:
            plan = plans[i]
            content_hash = hashlib.sha256(plan.content.encode("utf-8")).hexdigest()
            if content_hash in seen_content_hashes:
                plan.action = "skip"
                plan.skip_reason = "duplicate_in_source"
                continue

            seen_content_hashes.add(content_hash)
            if not primary_kept:
                primary_kept = True
                continue

            seed = f"{plan.ob_source_relpath or ''}\x00{plan.ob_source_layer or ''}\x00{content_hash}"
            suffix = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
            candidate = f"ob_migrate:{ob_id}:{suffix}"
            seq_no = 2
            while candidate in used_keys:
                candidate = f"ob_migrate:{ob_id}:{suffix}_{seq_no}"
                seq_no += 1
            used_keys.add(candidate)
            plan.idempotency_key = candidate
            plan.disambiguated_from_ob_id = ob_id
            plan.provenance_meta["idempotency_key"] = candidate
            plan.provenance_meta["duplicate_ob_id_disambiguated"] = True


def _extract_first(bucket: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        val = bucket.get(key)
        if val is not None and val != "":
            return val
    return None


def _plan_buckets(
    raw_buckets: list[dict[str, Any]],
    *,
    config: RosemaryConfig,
    scanner: SensitivityScanner,
    split_mode: str,
    skip_superseded: bool,
    now_str: str,
    exclude_ids: Iterable[str] | None = None,
    force_dark_ids: Iterable[str] | None = None,
    force_light_ids: Iterable[str] | None = None,
) -> tuple[list[PlannedBucket], str, str]:
    if split_mode not in _VALID_SPLIT_MODES:
        raise ValidationError(
            f"Invalid split_mode {split_mode!r}; expected 'rule' or 'llm'.",
            code="invalid_split_mode",
        )

    exclude_set = {str(x).strip() for x in (exclude_ids or ()) if str(x).strip()}
    force_dark_set = {str(x).strip() for x in (force_dark_ids or ()) if str(x).strip()}
    force_light_set = {str(x).strip() for x in (force_light_ids or ()) if str(x).strip()}
    today_str = compute_diary_date(now_str, config.user_tz, config.day_cutoff)
    summary_cutoff_str = (date.fromisoformat(today_str) - timedelta(days=OB_SUMMARY_WINDOW_DAYS)).isoformat()
    undated_fallback_ts = parse_iso(
        f"{OB_UNDATED_FALLBACK_DATE}T12:00:00",
        default_tz=config.user_tz,
    ).isoformat(timespec="seconds")

    plans: list[PlannedBucket] = []
    for idx, raw in enumerate(raw_buckets):
        raw_id = _extract_first(raw, ("id", "ob_id", "bucket_id", "memory_id"))
        if raw_id is not None:
            ob_id = str(raw_id).strip()
        else:
            digest = hashlib.sha256(
                json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:12]
            ob_id = f"row_{idx + 1}_{digest}"

        idempotency_key = f"ob_migrate:{ob_id}"
        raw_content = _extract_first(raw, ("content", "text", "body", "summary"))
        content = str(raw_content).strip() if raw_content is not None else ""
        raw_title = _extract_first(raw, ("title", "name", "subject"))
        title = str(raw_title).strip() if raw_title is not None else ""
        tags = _parse_tags(raw.get("tags"))
        tags_lower = {t.lower() for t in tags}

        raw_kind_val = _extract_first(raw, ("kind", "type", "category", "bucket_type", "doc_type"))
        raw_kind = str(raw_kind_val).strip().lower() if raw_kind_val is not None else ""
        raw_status_val = _extract_first(raw, ("status", "state"))
        raw_status = str(raw_status_val).strip().lower() if raw_status_val is not None else ""

        if ob_id in exclude_set:
            plans.append(
                PlannedBucket(
                    ob_id=ob_id,
                    idempotency_key=idempotency_key,
                    action="skip",
                    skip_reason="excluded",
                    title=title,
                    content=content,
                    char_count=len(content),
                    raw_kind=raw_kind,
                    raw_status=raw_status,
                    tags=tags,
                )
            )
            continue

        # Filter out soft-deleted OB buckets so deleted history is never resurrected.
        raw_deleted_at = raw.get("deleted_at")
        has_deleted_at = raw_deleted_at is not None and str(raw_deleted_at).strip() != ""
        is_deleted = (
            has_deleted_at
            or _is_truthy(raw.get("is_deleted"))
            or _is_truthy(raw.get("deleted"))
            or raw_status in {"deleted", "soft_deleted", "trashed"}
        )
        if is_deleted:
            plans.append(
                PlannedBucket(
                    ob_id=ob_id,
                    idempotency_key=idempotency_key,
                    action="skip",
                    skip_reason="deleted",
                    title=title,
                    content=content,
                    char_count=len(content),
                    raw_kind=raw_kind,
                    raw_status=raw_status,
                    tags=tags,
                )
            )
            continue

        if not content:
            plans.append(
                PlannedBucket(
                    ob_id=ob_id,
                    idempotency_key=idempotency_key,
                    action="skip",
                    skip_reason="empty_content",
                    title=title,
                    raw_kind=raw_kind,
                    raw_status=raw_status,
                    tags=tags,
                )
            )
            continue

        is_superseded = (
            raw_status == "superseded"
            or _is_truthy(raw.get("superseded"))
            or _is_truthy(raw.get("is_superseded"))
            or bool(raw.get("superseded_at"))
            or bool(raw.get("superseded_by"))
            or "superseded" in tags_lower
        )
        superseded_at_raw = _parse_ob_timestamp(raw.get("superseded_at"), user_tz=config.user_tz)

        if is_superseded and skip_superseded:
            plans.append(
                PlannedBucket(
                    ob_id=ob_id,
                    idempotency_key=idempotency_key,
                    action="skip",
                    skip_reason="superseded",
                    title=title,
                    content=content,
                    char_count=len(content),
                    superseded=True,
                    superseded_at=superseded_at_raw,
                    raw_kind=raw_kind,
                    raw_status=raw_status,
                    tags=tags,
                )
            )
            continue

        # Timestamp extraction: undated legacy buckets NEVER fall into today's diary or recent-35d summaries.
        raw_ts = _extract_first(
            raw,
            ("occurred_start", "occurred_at", "event_time", "created_at", "created", "timestamp", "date", "updated_at"),
        )
        parsed_ts = _parse_ob_timestamp(raw_ts, user_tz=config.user_tz)
        missing_ts = parsed_ts is None
        occurred_start = parsed_ts if parsed_ts is not None else undated_fallback_ts

        # Classification: pinned -> boot, topic/project -> topic, diary/session -> diary, else ambiguous
        is_pinned = (
            _is_truthy(raw.get("pinned"))
            or _is_truthy(raw.get("is_pinned"))
            or raw_kind in _PINNED_KINDS
            or (not _is_explicit_false(raw.get("pinned")) and "pinned" in tags_lower)
        )
        explicit_topic_ref = _extract_first(raw, ("topic", "project"))
        is_topic = (
            raw_kind in _TOPIC_KINDS
            or bool(explicit_topic_ref)
            or bool(tags_lower & {"topic", "project"})
        )
        is_diary = (
            raw_kind in _DIARY_KINDS
            or bool(tags_lower & {"diary", "session", "daily"})
        )

        ambiguous = False
        if is_pinned:
            target_type = "boot"
        elif is_topic:
            target_type = "topic"
        elif is_diary:
            target_type = "diary"
        else:
            target_type = "diary"
            ambiguous = True

        # Sensitivity determination (conservatively defaults to dark!)
        raw_sens_val = _extract_first(raw, ("sensitivity", "tier", "visibility"))
        raw_sens = str(raw_sens_val).strip().lower() if raw_sens_val is not None else ""
        is_sealed = (
            raw_status == "sealed"
            or _is_truthy(raw.get("sealed"))
            or _is_truthy(raw.get("is_sealed"))
            or raw_sens == "sealed"
            or "sealed" in tags_lower
        )

        conservative_dark = False
        conservative_reasons: list[str] = []

        if is_sealed:
            sensitivity = "dark"
            conservative_dark = True
            conservative_reasons.append("sealed")
        elif (
            raw_sens in _DARK_SENS_VALUES
            or _is_truthy(raw.get("is_dark"))
            or raw_kind == "intimate"
            or bool(tags_lower & _DARK_SENS_VALUES)
        ):
            sensitivity = "dark"
        elif ambiguous:
            sensitivity = "dark"
            conservative_dark = True
            conservative_reasons.append("ambiguous_classification")
        elif (
            raw_sens in _LIGHT_SENS_VALUES
            or _is_explicit_false(raw.get("is_dark"))
            or _is_explicit_false(raw.get("sealed"))
            or _is_explicit_false(raw.get("is_sealed"))
            or "light" in tags_lower
        ):
            matched_terms = scanner.scan(content)
            if matched_terms:
                sensitivity = "dark"
                conservative_dark = True
                conservative_reasons.append("explicit_wordlist_match")
            else:
                sensitivity = "light"
        else:
            # Missing or unrecognized sensitivity -> conservatively default to dark!
            sensitivity = "dark"
            conservative_dark = True
            conservative_reasons.append("unknown_sensitivity")

        if ambiguous and "ambiguous_classification" not in conservative_reasons:
            conservative_dark = True
            conservative_reasons.append("ambiguous_classification")

        user_sensitivity_override: str | None = None
        if ob_id in force_dark_set:
            sensitivity = "dark"
            conservative_dark = False
            conservative_reasons = []
            user_sensitivity_override = "dark"
        elif ob_id in force_light_set:
            matched_terms = scanner.scan(content)
            if matched_terms:
                sensitivity = "dark"
                conservative_dark = True
                conservative_reasons = ["explicit_wordlist_match"]
            else:
                sensitivity = "light"
                conservative_dark = False
                conservative_reasons = []
                user_sensitivity_override = "light"

        suspected_sensitive_keywords: list[str] = []
        if sensitivity == "light" and not is_sealed:
            suspected_sensitive_keywords = _find_suspected_sensitive_keywords(
                title=title,
                tags=tags,
                scanner=scanner,
            )

        # Target slug, topic category & diary date
        diary_date: str | None = None
        topic_category: str | None = None
        if target_type == "boot":
            target_slug = _resolve_boot_slug(raw, raw_kind=raw_kind, title=title, tags_lower=tags_lower, sensitivity=sensitivity)
        elif target_type == "topic":
            raw_slug = _extract_first(raw, ("slug", "topic", "project", "title", "name"))
            slug_name = _slugify(str(raw_slug) if raw_slug else "", fallback=f"ob-{ob_id}")
            target_slug = f"topic:{slug_name}"
            topic_category = _resolve_topic_category(raw, tags_lower=tags_lower)
        else:
            diary_date = (
                OB_UNDATED_FALLBACK_DATE
                if missing_ts
                else compute_diary_date(occurred_start, config.user_tz, config.day_cutoff)
            )
            target_slug = f"diary:{diary_date}"

        # Derivation workload estimate
        char_count = len(content)
        context_prefix = _build_context_prefix(
            target_slug=target_slug,
            diary_date=diary_date,
            title=title,
        )
        if char_count <= OB_SHORT_THRESHOLD:
            derivation_strategy = "rule_direct"
            estimated_parts = max(
                1,
                len(split_ob_content_by_rules(content, context_prefix=context_prefix)),
            )
        elif split_mode == "rule":
            derivation_strategy = "rule_split"
            estimated_parts = max(
                1,
                len(split_ob_content_by_rules(content, context_prefix=context_prefix)),
            )
        else:
            derivation_strategy = "llm_split"
            estimated_parts = max(2, math.ceil(char_count / 450))

        in_recent_35d = bool(
            target_type == "diary"
            and not missing_ts
            and diary_date is not None
            and diary_date >= summary_cutoff_str
        )

        raw_author = str(raw.get("author") or "mixed").strip()
        author = raw_author if raw_author in {"user_quote", "assistant", "human_edit", "mixed"} else "mixed"

        raw_source_layer = raw.get("ob_source_layer")
        ob_source_layer = str(raw_source_layer).strip() if isinstance(raw_source_layer, str) and raw_source_layer.strip() else None
        raw_source_relpath = raw.get("ob_source_relpath")
        ob_source_relpath = str(raw_source_relpath).strip() if isinstance(raw_source_relpath, str) and raw_source_relpath.strip() else None

        provenance_meta: dict[str, Any] = {
            "source": "ob_migrate",
            "ob_id": ob_id,
            "idempotency_key": idempotency_key,
            "ob_kind": raw_kind or None,
            "ob_status": raw_status or None,
            "ob_tags": tags,
            "ob_title": title or None,
            "topic_category": topic_category,
            "ob_created_at": raw_ts if isinstance(raw_ts, str) else (str(raw_ts) if raw_ts is not None else None),
            "missing_timestamp": missing_ts,
            "superseded": is_superseded,
            "conservative_dark": conservative_dark,
            "conservative_dark_reasons": conservative_reasons,
        }
        if ob_source_layer is not None:
            provenance_meta["ob_source_layer"] = ob_source_layer
        if ob_source_relpath is not None:
            provenance_meta["ob_source_relpath"] = ob_source_relpath
        if user_sensitivity_override is not None:
            provenance_meta["user_sensitivity_override"] = user_sensitivity_override

        plans.append(
            PlannedBucket(
                ob_id=ob_id,
                idempotency_key=idempotency_key,
                action="import",
                target_type=target_type,
                target_slug=target_slug,
                topic_category=topic_category,
                title=title,
                content=content,
                char_count=char_count,
                sensitivity=sensitivity,
                conservative_dark=conservative_dark,
                conservative_dark_reasons=conservative_reasons,
                suspected_sensitive_keywords=suspected_sensitive_keywords,
                superseded=is_superseded,
                superseded_at=superseded_at_raw,
                occurred_start=occurred_start,
                diary_date=diary_date,
                missing_timestamp=missing_ts,
                ambiguous_classification=ambiguous,
                raw_kind=raw_kind,
                raw_status=raw_status,
                tags=tags,
                author=author,
                verbatim=_is_truthy(raw.get("verbatim")),
                playful=_is_truthy(raw.get("playful")),
                keep_longer=_is_truthy(raw.get("keep_longer")),
                derivation_strategy=derivation_strategy,
                estimated_parts=estimated_parts,
                in_recent_35d=in_recent_35d,
                ob_source_layer=ob_source_layer,
                ob_source_relpath=ob_source_relpath,
                provenance_meta=provenance_meta,
            )
        )

    _disambiguate_duplicate_ob_ids(plans)
    return plans, today_str, summary_cutoff_str


def _resolve_boot_slug(
    raw: dict[str, Any],
    *,
    raw_kind: str,
    title: str,
    tags_lower: set[str],
    sensitivity: str,
) -> str:
    if sensitivity == "dark":
        return "boot:intimate"

    explicit = _extract_first(raw, ("boot_section", "boot_slug", "slug"))
    if isinstance(explicit, str) and explicit.strip():
        cleaned = explicit.strip().lower()
        if cleaned in {"boot:code_rules", "code_rules"}:
            return "boot:code_rules"
        if cleaned in {"boot:rules", "rules"}:
            return "boot:rules"
        if cleaned in {"boot:profile", "profile"}:
            return "boot:profile"
        if cleaned in {"boot:intimate", "intimate"}:
            return "boot:rules"  # Light pinned item cannot write to dark boot:intimate

    haystack = f"{raw_kind} {title.lower()} {' '.join(sorted(tags_lower))}"
    if any(kw in haystack for kw in _CODE_BOOT_KEYWORDS):
        return "boot:code_rules"
    if any(kw in haystack for kw in _RULES_BOOT_KEYWORDS):
        return "boot:rules"
    return "boot:profile"


def _resolve_topic_category(raw: dict[str, Any], *, tags_lower: set[str]) -> str:
    """Extract lightweight topic category ('code' default, recognizing 'idea' / 'personal')."""
    explicit = _extract_first(raw, ("topic_category", "sub_category", "subcategory", "category"))
    if isinstance(explicit, str) and explicit.strip():
        val = explicit.strip().lower()
        if val in _TOPIC_IDEA_VALUES:
            return "idea"
        if val in _TOPIC_PERSONAL_VALUES:
            return "personal"
        if val in _TOPIC_CODE_VALUES:
            return "code"
        if val not in _TOPIC_GENERIC_KIND_VALUES:
            return val

    if tags_lower & _TOPIC_IDEA_VALUES:
        return "idea"
    if tags_lower & _TOPIC_PERSONAL_VALUES:
        return "personal"
    if tags_lower & _TOPIC_CODE_VALUES:
        return "code"
    return "code"


def _build_context_prefix(*, target_slug: str, diary_date: str | None, title: str) -> str:
    anchor = diary_date or target_slug
    if title and title != anchor:
        return f"[{anchor} | {title}]"
    return f"[{anchor}]"


def _resolve_as_of(config: RosemaryConfig, now: str | datetime | None) -> str:
    if now is None or now == "":
        return to_user_tz(datetime.now().astimezone(), config.user_tz).isoformat(timespec="seconds")
    return to_user_tz(now, config.user_tz).isoformat(timespec="seconds")


def _is_ob_plain_source(source_path: str | Path) -> bool:
    path = Path(source_path)
    if path.is_dir():
        return _detect_ob_plain_data_dir(path) is not None
    if path.is_file():
        return path.name.lower().endswith((".obplain.tar", ".tar", ".tar.gz", ".tgz")) or tarfile.is_tarfile(path)
    return False


def dry_run_ob_migration(
    source_path: str | Path,
    config: RosemaryConfig,
    *,
    split_mode: str = "rule",
    skip_superseded: bool = False,
    archive_topics: bool | None = None,
    include_letters: bool = False,
    exclude_ids: Iterable[str] | None = None,
    force_dark_ids: Iterable[str] | None = None,
    force_light_ids: Iterable[str] | None = None,
    now: str | datetime | None = None,
) -> dict[str, Any]:
    """Generate a structured Dry-Run report for OB migration without touching any database."""
    effective_archive_topics = _is_ob_plain_source(source_path) if archive_topics is None else bool(archive_topics)
    raw_buckets = load_ob_buckets(source_path, include_letters=include_letters)
    now_str = _resolve_as_of(config, now)
    scanner = SensitivityScanner(wordlist_path=config.sensitive_wordlist_path)

    plans, today_str, summary_cutoff_str = _plan_buckets(
        raw_buckets,
        config=config,
        scanner=scanner,
        split_mode=split_mode,
        skip_superseded=skip_superseded,
        now_str=now_str,
        exclude_ids=exclude_ids,
        force_dark_ids=force_dark_ids,
        force_light_ids=force_light_ids,
    )

    routing_counts = {
        "boot": 0,
        "topic": 0,
        "diary": 0,
        "superseded": 0,
        "skipped": 0,
    }
    sensitivity_counts = {
        "light": 0,
        "dark": 0,
        "conservative_dark": 0,
    }
    light_samples: list[dict[str, Any]] = []
    dark_samples: list[dict[str, Any]] = []
    conservative_review_samples: list[dict[str, Any]] = []
    suspected_sensitive_review: list[dict[str, Any]] = []

    missing_timestamps: list[dict[str, Any]] = []
    oversized_buckets: list[dict[str, Any]] = []
    ambiguous_items: list[dict[str, Any]] = []
    empty_content: list[dict[str, Any]] = []
    deleted_skipped: list[dict[str, Any]] = []
    excluded_skipped: list[dict[str, Any]] = []
    duplicate_ob_ids_skipped: list[dict[str, Any]] = []
    duplicate_ob_ids_disambiguated: list[dict[str, Any]] = []

    boot_merge_plan: dict[str, list[str]] = {}
    boot_intimate_conservative_ids: list[str] = []
    conservative_dark_reason_counts: dict[str, int] = {}
    recent_35d_days: set[str] = set()
    recent_35d_weeks: set[str] = set()
    older_diary_days: set[str] = set()

    short_rule_direct_count = 0
    long_bucket_count = 0
    estimated_llm_split_jobs = 0
    estimated_embedding_parts = 0

    for plan in plans:
        if plan.action == "skip":
            routing_counts["skipped"] += 1
            if plan.skip_reason == "empty_content":
                empty_content.append({"ob_id": plan.ob_id})
            elif plan.skip_reason == "deleted":
                deleted_skipped.append({"ob_id": plan.ob_id, "raw_status": plan.raw_status})
            elif plan.skip_reason == "excluded":
                excluded_skipped.append({"ob_id": plan.ob_id, "title": plan.title})
            elif plan.skip_reason == "duplicate_in_source":
                duplicate_ob_ids_skipped.append(
                    {
                        "ob_id": plan.ob_id,
                        "title": plan.title,
                        "ob_source_relpath": plan.ob_source_relpath,
                    }
                )
            continue

        if plan.disambiguated_from_ob_id is not None:
            duplicate_ob_ids_disambiguated.append(
                {
                    "ob_id": plan.ob_id,
                    "idempotency_key": plan.idempotency_key,
                    "title": plan.title,
                    "ob_source_relpath": plan.ob_source_relpath,
                    "target_slug": plan.target_slug,
                }
            )

        routing_counts[plan.target_type] += 1
        if plan.superseded:
            routing_counts["superseded"] += 1

        sensitivity_counts[plan.sensitivity] += 1
        if plan.conservative_dark:
            sensitivity_counts["conservative_dark"] += 1
            for reason_code in plan.conservative_dark_reasons:
                conservative_dark_reason_counts[reason_code] = (
                    conservative_dark_reason_counts.get(reason_code, 0) + 1
                )

        sample = {
            "ob_id": plan.ob_id,
            "target_slug": plan.target_slug,
            "title": plan.title,
            "sensitivity": plan.sensitivity,
            "preview": plan.content[:120],
        }
        if plan.sensitivity == "light" and len(light_samples) < 5:
            light_samples.append(sample)
        elif plan.sensitivity == "dark" and len(dark_samples) < 5:
            dark_samples.append(sample)

        if plan.conservative_dark and len(conservative_review_samples) < 10:
            conservative_review_samples.append(
                {
                    **sample,
                    "reasons": list(plan.conservative_dark_reasons),
                }
            )

        if plan.suspected_sensitive_keywords:
            suspected_sensitive_review.append(
                {
                    "ob_id": plan.ob_id,
                    "title": plan.title,
                    "tags": list(plan.tags),
                    "matched_keywords": list(plan.suspected_sensitive_keywords),
                    "target_type": plan.target_type,
                    "target_id": plan.target_slug,
                    "sensitivity": plan.sensitivity,
                }
            )

        if plan.missing_timestamp:
            missing_timestamps.append(
                {
                    "ob_id": plan.ob_id,
                    "title": plan.title,
                    "target_slug": plan.target_slug,
                    "fallback_diary_date": OB_UNDATED_FALLBACK_DATE if plan.target_type == "diary" else None,
                }
            )
        if plan.char_count > OB_SHORT_THRESHOLD:
            oversized_buckets.append(
                {
                    "ob_id": plan.ob_id,
                    "title": plan.title,
                    "char_count": plan.char_count,
                    "target_slug": plan.target_slug,
                }
            )
        if plan.ambiguous_classification:
            ambiguous_items.append(
                {
                    "ob_id": plan.ob_id,
                    "raw_kind": plan.raw_kind,
                    "assigned_sensitivity": plan.sensitivity,
                    "target_slug": plan.target_slug,
                }
            )

        if plan.target_type == "boot":
            boot_merge_plan.setdefault(plan.target_slug, []).append(plan.ob_id)
            if plan.target_slug == "boot:intimate" and plan.conservative_dark:
                boot_intimate_conservative_ids.append(plan.ob_id)

        if plan.char_count <= OB_SHORT_THRESHOLD:
            short_rule_direct_count += 1
        else:
            long_bucket_count += 1
            if split_mode == "llm":
                estimated_llm_split_jobs += 1

        estimated_embedding_parts += plan.estimated_parts

        if plan.target_type == "diary" and plan.diary_date:
            if plan.in_recent_35d:
                recent_35d_days.add(plan.diary_date)
                recent_35d_weeks.add(iso_week_key(plan.diary_date))
            else:
                older_diary_days.add(plan.diary_date)

    estimated_batches = math.ceil(estimated_embedding_parts / 32) if estimated_embedding_parts > 0 else 0
    boot_intimate_warning = (
        f"有 {len(boot_intimate_conservative_ids)} 条未显式标明/暗的 pinned 桶被保守路由进 boot:intimate，请务必人工核对 boot_merge_plan"
        if boot_intimate_conservative_ids
        else None
    )
    conservative_dark_warning = (
        f"有 {sensitivity_counts['conservative_dark']} 条桶被保守标暗（conservative_dark），正式导入前请人工抽检"
        if sensitivity_counts["conservative_dark"] > 0
        else None
    )
    suspected_sensitive_warning = (
        f"有 {len(suspected_sensitive_review)} 条未封存明区桶的标题或标签命中疑似敏感关键词，正式导入前请人工复核 suspected_sensitive_review"
        if suspected_sensitive_review
        else None
    )
    review_warnings = [
        w
        for w in (boot_intimate_warning, conservative_dark_warning, suspected_sensitive_warning)
        if w
    ]

    return {
        "dry_run": True,
        "source_path": str(Path(source_path)),
        "total_buckets": len(raw_buckets),
        "split_mode": split_mode,
        "skip_superseded": skip_superseded,
        "archive_topics": effective_archive_topics,
        "include_letters": bool(include_letters),
        "as_of": now_str,
        "current_business_date": today_str,
        "summary_cutoff_date": summary_cutoff_str,
        "undated_fallback_date": OB_UNDATED_FALLBACK_DATE,
        "routing_counts": routing_counts,
        "sensitivity_counts": sensitivity_counts,
        "samples": {
            "light": light_samples,
            "dark": dark_samples,
            "conservative_dark_review": conservative_review_samples,
        },
        "suspected_sensitive_review": suspected_sensitive_review,
        "anomalies": {
            "missing_timestamps": missing_timestamps,
            "oversized_buckets": oversized_buckets,
            "ambiguous_classification": ambiguous_items,
            "empty_content": empty_content,
            "soft_deleted_skipped": deleted_skipped,
            "excluded_by_user": excluded_skipped,
            "duplicate_ob_ids_skipped": duplicate_ob_ids_skipped,
            "duplicate_ob_ids_disambiguated": duplicate_ob_ids_disambiguated,
        },
        "boot_merge_plan": boot_merge_plan,
        "manual_review_highlights": {
            "requires_review": bool(
                boot_merge_plan
                or sensitivity_counts["conservative_dark"] > 0
                or missing_timestamps
                or suspected_sensitive_review
            ),
            "warnings": review_warnings,
            "boot_merge_plan": {
                "total_boot_items": routing_counts["boot"],
                "by_target_slug": boot_merge_plan,
                "boot_intimate_count": len(boot_merge_plan.get("boot:intimate", [])),
                "boot_intimate_conservative_dark_ids": boot_intimate_conservative_ids,
                "warning": boot_intimate_warning,
            },
            "conservative_dark": {
                "count": sensitivity_counts["conservative_dark"],
                "by_reason": conservative_dark_reason_counts,
                "sample_ob_ids": [s["ob_id"] for s in conservative_review_samples],
                "warning": conservative_dark_warning,
            },
            "suspected_sensitive_review": {
                "count": len(suspected_sensitive_review),
                "ob_ids": [item["ob_id"] for item in suspected_sensitive_review],
                "items": suspected_sensitive_review,
                "warning": suspected_sensitive_warning,
            },
            "missing_timestamps": {
                "count": len(missing_timestamps),
                "fallback_diary_date": OB_UNDATED_FALLBACK_DATE,
                "skipped_recent_35d_summary": True,
            },
        },
        "estimated_derivation": {
            "short_rule_direct_count": short_rule_direct_count,
            "long_bucket_count": long_bucket_count,
            "estimated_llm_split_jobs": estimated_llm_split_jobs,
            "recent_35d_summary_days": len(recent_35d_days),
            "recent_35d_summary_weeks": len(recent_35d_weeks),
            "older_than_35d_diary_days": len(older_diary_days),
            "estimated_embedding_parts": estimated_embedding_parts,
            "estimated_embedding_batches": estimated_batches,
        },
    }


def _replace_with_rule_parts(
    service: RosemaryService,
    *,
    entry_id: str,
    doc_id: str,
    segments: list[dict[str, Any]],
    context_prefix: str,
    superseded_at: str | None,
    now_str: str,
) -> list[tuple[str, str]]:
    """Replace immediate fallback parts with rule_split parts and mark entry derivation_status='ready'."""
    parts_created: list[tuple[str, str]] = []

    with service.db.write_tx() as conn:
        date_row = conn.execute(
            """
            SELECT d.diary_date, e.occurred_start
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE e.id = ?
            """,
            (entry_id,),
        ).fetchone()
        fts_diary_date = date_row["diary_date"] if date_row is not None else None
        fts_occurred_start = date_row["occurred_start"] if date_row is not None else None

        old_part_ids = [
            row["id"]
            for row in conn.execute("SELECT id FROM parts WHERE entry_id = ?", (entry_id,)).fetchall()
        ]
        if old_part_ids:
            placeholders = ",".join("?" for _ in old_part_ids)
            conn.execute(f"DELETE FROM parts_fts WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(f"DELETE FROM part_cue_embeddings WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute(f"DELETE FROM part_embeddings WHERE part_id IN ({placeholders})", old_part_ids)
            conn.execute("DELETE FROM parts WHERE entry_id = ?", (entry_id,))

        part_index = 0
        for seg in segments:
            is_verbatim = bool(seg.get("verbatim", False))
            if is_verbatim:
                pieces = [str(seg["content"]).strip()]
                source = "verbatim_bypass"
            else:
                pieces = split_ob_content_by_rules(
                    str(seg["content"]),
                    context_prefix=context_prefix,
                )
                source = "rule_split"

            for piece in pieces:
                part_id = _new_part_id()
                conn.execute(
                    """
                    INSERT INTO parts (
                        id, entry_id, doc_id, seg_id, part_index, source, content,
                        sensitivity, is_verbatim, is_playful, keep_longer,
                        superseded_at, superseded_by_part_id, supersede_reason,
                        deleted_at, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?)
                    """,
                    (
                        part_id,
                        entry_id,
                        doc_id,
                        seg["seg_id"],
                        part_index,
                        source,
                        piece,
                        seg["sensitivity"],
                        int(is_verbatim),
                        int(bool(seg.get("playful", False))),
                        int(bool(seg.get("keep_longer", False))),
                        superseded_at,
                        "ob_migrated_superseded" if superseded_at else None,
                        now_str,
                    ),
                )
                tokens = service.build_part_fts_tokens(
                    piece,
                    diary_date=fts_diary_date,
                    occurred_start=fts_occurred_start,
                )
                conn.execute(
                    "INSERT INTO parts_fts (part_id, tokens) VALUES (?, ?)",
                    (part_id, tokens),
                )
                parts_created.append((part_id, piece))
                part_index += 1

        conn.execute(
            """
            UPDATE entries
            SET derivation_status = 'ready',
                derivation_error = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (now_str, entry_id),
        )
        conn.execute("DELETE FROM jobs WHERE dedup_key = ?", (f"derive_entry:{entry_id}",))

    return parts_created


def _mark_entry_parts_superseded(
    service: RosemaryService,
    *,
    entry_id: str,
    superseded_at: str,
) -> None:
    with service.db.write_tx() as conn:
        conn.execute(
            """
            UPDATE parts
            SET superseded_at = ?,
                supersede_reason = 'ob_migrated_superseded'
            WHERE entry_id = ? AND deleted_at IS NULL
            """,
            (superseded_at, entry_id),
        )


def _format_boot_item_block(plan: PlannedBucket) -> str:
    if plan.title:
        return f"### {plan.title}\n{plan.content}"
    return plan.content


def _migrate_boot_group(
    service: RosemaryService,
    *,
    boot_slug: str,
    items: list[PlannedBucket],
    split_mode: str,
    now_str: str,
    parts_to_embed: list[tuple[str, str]],
) -> dict[str, int]:
    """Import or idempotently merge multiple pinned OB buckets targeting the same boot document."""
    ordered = sorted(items, key=lambda item: (item.occurred_start, item.ob_id))
    sensitivity = "dark" if boot_slug == "boot:intimate" else "light"

    with service.db.read_conn() as conn:
        existing_entry = conn.execute(
            """
            SELECT e.*
            FROM entries e
            JOIN documents d ON d.id = e.doc_id
            WHERE d.slug = ? AND e.deleted_at IS NULL
            ORDER BY e.seq ASC
            LIMIT 1
            """,
            (boot_slug,),
        ).fetchone()

    already_migrated_ids: set[str] = set()
    existing_meta: dict[str, Any] = {}
    if existing_entry is not None:
        raw_existing_idem = str(existing_entry["idempotency_key"] or "")
        if raw_existing_idem.startswith("ob_migrate:"):
            idem_tail = raw_existing_idem.removeprefix("ob_migrate:")
            already_migrated_ids.add(idem_tail)
            boot_prefix = f"boot:{boot_slug}:"
            if idem_tail.startswith(boot_prefix):
                already_migrated_ids.add(idem_tail.removeprefix(boot_prefix))
        if existing_entry["meta_json"]:
            try:
                loaded_meta = json.loads(existing_entry["meta_json"])
                if isinstance(loaded_meta, dict):
                    existing_meta = loaded_meta
                    if loaded_meta.get("ob_id"):
                        already_migrated_ids.add(str(loaded_meta["ob_id"]))
                    for oid in loaded_meta.get("ob_ids") or []:
                        already_migrated_ids.add(str(oid))
                    for ikey in loaded_meta.get("idempotency_keys") or []:
                        if isinstance(ikey, str) and ikey.startswith("ob_migrate:"):
                            already_migrated_ids.add(ikey.removeprefix("ob_migrate:"))
            except json.JSONDecodeError:
                existing_meta = {}

    def _boot_item_token(item: PlannedBucket) -> str:
        return item.idempotency_key.removeprefix("ob_migrate:") if item.idempotency_key.startswith("ob_migrate:") else item.ob_id

    new_items = [item for item in ordered if _boot_item_token(item) not in already_migrated_ids]
    dedup_count = len(ordered) - len(new_items)
    if not new_items:
        return {"imported": 0, "deduplicated": dedup_count, "llm_jobs": 0, "rule_direct": 0, "superseded": 0}

    merged_blocks = [_format_boot_item_block(item) for item in new_items]
    merged_text = "\n\n".join(merged_blocks)
    new_item_tokens = [_boot_item_token(item) for item in new_items]
    all_ob_ids = list(dict.fromkeys([*(existing_meta.get("ob_ids") or []), *new_item_tokens]))
    all_idem_keys = list(
        dict.fromkeys(
            [
                *(existing_meta.get("idempotency_keys") or []),
                *[item.idempotency_key for item in new_items],
            ]
        )
    )
    new_meta: dict[str, Any] = {
        **existing_meta,
        "source": "ob_migrate",
        "ob_id": all_ob_ids[0],
        "ob_ids": all_ob_ids,
        "idempotency_keys": all_idem_keys,
        "ob_items": [
            *(existing_meta.get("ob_items") or []),
            *[item.provenance_meta for item in new_items],
        ],
    }

    use_llm_split = split_mode == "llm" and len(merged_text) > OB_SHORT_THRESHOLD
    superseded_all = all(item.superseded for item in new_items)
    superseded_ts = (new_items[0].superseded_at or now_str) if superseded_all else None

    if existing_entry is None:
        primary_idem_key = f"ob_migrate:boot:{boot_slug}:{new_item_tokens[0]}"
        segment = {
            "seg_id": "seg_1",
            "content": merged_text,
            "sensitivity": sensitivity,
            "verbatim": any(item.verbatim for item in new_items),
            "playful": False,
            "keep_longer": any(item.keep_longer for item in new_items),
        }
        ink_res = service.ink(
            target_type="boot",
            target_id=boot_slug,
            segments=[segment],
            idempotency_key=primary_idem_key,
            allow_duplicate=True,
            occurred_start=new_items[0].occurred_start,
            author=new_items[0].author,
            meta=new_meta,
            fixed_sensitivity=sensitivity,
            job_priority=OB_MIGRATION_JOB_PRIORITY,
            skip_conflict_check=True,
            server_received_at=now_str,
            enqueue_summary=False,
            enqueue_derive=use_llm_split,
        )
        entry_id = ink_res["entry_id"]
        doc_id = ink_res["doc_id"]
        final_segments = [segment]
    else:
        entry_id = existing_entry["id"]
        doc_id = existing_entry["doc_id"]
        existing_segments = json.loads(existing_entry["raw_segments_json"])
        if existing_segments:
            combined_content = f"{existing_segments[0]['content'].rstrip()}\n\n{merged_text}"
            updated_segments = list(existing_segments)
            updated_segments[0] = {
                **updated_segments[0],
                "content": combined_content,
            }
        else:
            updated_segments = [
                {
                    "seg_id": "seg_1",
                    "content": merged_text,
                    "sensitivity": sensitivity,
                    "verbatim": False,
                    "playful": False,
                    "keep_longer": False,
                }
            ]

        mend_res = service.mend(
            action="edit_entry",
            entry_id=entry_id,
            expected_version=int(existing_entry["version"]),
            segments=updated_segments,
            reason="ob_migrate_merge_boot",
            include_dark=(sensitivity == "dark"),
            now=now_str,
        )
        final_segments = updated_segments
        # Update provenance meta_json and enforce migration queue protection (priority=10, skip_conflict_check=True).
        with service.db.write_tx() as conn:
            conn.execute(
                "UPDATE entries SET meta_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(new_meta, ensure_ascii=False), now_str, entry_id),
            )
            if use_llm_split:
                conn.execute(
                    """
                    UPDATE jobs
                    SET priority = ?,
                        payload_json = ?,
                        updated_at = ?
                    WHERE dedup_key = ?
                    """,
                    (
                        OB_MIGRATION_JOB_PRIORITY,
                        json.dumps(
                            {
                                "entry_id": entry_id,
                                "expected_version": int(mend_res["version"]),
                                "skip_conflict_check": True,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        now_str,
                        f"derive_entry:{entry_id}",
                    ),
                )

    if not use_llm_split:
        created = _replace_with_rule_parts(
            service,
            entry_id=entry_id,
            doc_id=doc_id,
            segments=final_segments,
            context_prefix=f"[{boot_slug}]",
            superseded_at=superseded_ts,
            now_str=now_str,
        )
        parts_to_embed.extend(created)
    elif superseded_ts:
        _mark_entry_parts_superseded(service, entry_id=entry_id, superseded_at=superseded_ts)

    return {
        "imported": len(new_items),
        "deduplicated": dedup_count,
        "llm_jobs": 1 if use_llm_split else 0,
        "rule_direct": 0 if use_llm_split else len(new_items),
        "superseded": sum(1 for item in new_items if item.superseded),
    }


def _fetch_missing_ob_migration_parts_for_embedding(
    service: RosemaryService,
    *,
    model_name: str,
) -> list[tuple[str, str]]:
    """Query DB for active ob_migrate:* parts still missing embeddings for `model_name` (true resume)."""
    sens_clause = (
        ""
        if service.config.allow_external_dark_derivation
        else "AND p.sensitivity = 'light' AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity != 'dark')"
    )
    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT p.id, p.content
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            LEFT JOIN part_embeddings pe
              ON pe.part_id = p.id AND pe.model_name = ?
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
              AND d.deleted_at IS NULL
              AND pe.part_id IS NULL
              AND p.source != 'raw_fallback'
              AND (
                  e.idempotency_key LIKE 'ob_migrate:%'
                  OR e.meta_json LIKE '%"source": "ob_migrate"%'
                  OR e.meta_json LIKE '%"source":"ob_migrate"%'
              )
              {sens_clause}
            ORDER BY e.created_at ASC, e.id ASC, p.part_index ASC, p.id ASC
            """,
            (model_name,),
        ).fetchall()
    return [(str(row["id"]), str(row["content"])) for row in rows]


def _batch_embed_parts(
    service: RosemaryService,
    embed_provider: EmbeddingProvider,
    parts_to_embed: list[tuple[str, str]],
    *,
    batch_size: int,
) -> tuple[int, int]:
    model_name = getattr(embed_provider, "model_name", "").strip()
    if not model_name or not parts_to_embed:
        return 0, 0

    eligible_parts = list(parts_to_embed)
    if not service.config.allow_external_dark_derivation:
        all_ids = [pid for pid, _ in eligible_parts]
        light_ids: set[str] = set()
        with service.db.read_conn() as conn:
            for start in range(0, len(all_ids), 500):
                chunk_ids = all_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk_ids)
                for row in conn.execute(
                    f"""
                    SELECT p.id
                    FROM parts p
                    JOIN documents d ON d.id = p.doc_id
                    WHERE p.id IN ({placeholders})
                      AND p.deleted_at IS NULL
                      AND d.deleted_at IS NULL
                      AND p.sensitivity = 'light'
                      AND (d.fixed_sensitivity IS NULL OR d.fixed_sensitivity != 'dark')
                    """,
                    chunk_ids,
                ).fetchall():
                    light_ids.add(row["id"])
        eligible_parts = [(pid, text) for pid, text in eligible_parts if pid in light_ids]
        if not eligible_parts:
            return 0, 0

    embedded = 0
    batches = 0
    for start in range(0, len(eligible_parts), batch_size):
        batch = eligible_parts[start : start + batch_size]
        vectors = embed_provider.embed_texts([text for _, text in batch])
        if len(vectors) != len(batch):
            raise ValidationError(
                f"Embedding provider returned {len(vectors)} vectors for batch of {len(batch)} parts",
                code="embed_count_mismatch",
            )
        batches += 1
        with service.db.write_tx() as conn:
            for (part_id, _), vec in zip(batch, vectors):
                conn.execute(
                    """
                    INSERT INTO part_embeddings (part_id, model_name, dim, vector)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(part_id, model_name) DO UPDATE SET
                        dim    = excluded.dim,
                        vector = excluded.vector
                    """,
                    (part_id, model_name, len(vec), pack_vector(vec)),
                )
                embedded += 1
    return embedded, batches


def run_ob_migration(
    service: RosemaryService,
    source_path: str | Path,
    *,
    split_mode: str = "rule",
    skip_superseded: bool = False,
    archive_topics: bool | None = None,
    include_letters: bool = False,
    exclude_ids: Iterable[str] | None = None,
    force_dark_ids: Iterable[str] | None = None,
    force_light_ids: Iterable[str] | None = None,
    embed_provider: EmbeddingProvider | None = None,
    embed_batch_size: int = 32,
    now: str | datetime | None = None,
) -> dict[str, Any]:
    """Execute resumable, low-cost OB bucket migration into Rosemary.

    Strictly enforces:
    - Idempotency via `idempotency_key = "ob_migrate:<ob_id>"` and provenance in `meta_json`.
    - Conservative dark routing for `sealed` and ambiguous/unknown buckets.
    - 35-day summary cutoff (NO summary rows or jobs for diaries older than 35 days).
    - `<= 800` chars: 1:1 rule-direct `part` (`source='rule_split'`, zero LLM calls, `derivation_status='ready'`).
    - `> 800` chars: `split_mode='rule'` (zero-LLM heading/paragraph split) or `split_mode='llm'` (async job).
    - Queue protection: ALL async jobs queued by migration use `priority = 10` and `skip_conflict_check = True`.
    """
    if split_mode not in _VALID_SPLIT_MODES:
        raise ValidationError(
            f"Invalid split_mode {split_mode!r}; expected 'rule' or 'llm'.",
            code="invalid_split_mode",
        )
    if not isinstance(embed_batch_size, int) or isinstance(embed_batch_size, bool) or embed_batch_size < 1:
        raise ValidationError("embed_batch_size must be an integer >= 1", code="invalid_batch_size")

    effective_archive_topics = _is_ob_plain_source(source_path) if archive_topics is None else bool(archive_topics)
    raw_buckets = load_ob_buckets(source_path, include_letters=include_letters)
    _, now_str = service._resolve_now(now)
    plans, today_str, summary_cutoff_str = _plan_buckets(
        raw_buckets,
        config=service.config,
        scanner=service.scanner,
        split_mode=split_mode,
        skip_superseded=skip_superseded,
        now_str=now_str,
        exclude_ids=exclude_ids,
        force_dark_ids=force_dark_ids,
        force_light_ids=force_light_ids,
    )

    imported_count = 0
    deduplicated_count = 0
    skipped_count = 0
    superseded_marked_count = 0
    rule_direct_count = 0
    llm_jobs_enqueued = 0
    touched_topic_doc_ids: set[str] = set()
    archived_topic_doc_ids: set[str] = set()
    recent_summary_days: set[str] = set()
    older_diary_days_no_summary: set[str] = set()

    boot_groups: dict[str, list[PlannedBucket]] = {}
    non_boot_plans: list[PlannedBucket] = []

    for plan in plans:
        if plan.action == "skip":
            skipped_count += 1
            continue
        if plan.target_type == "boot":
            boot_groups.setdefault(plan.target_slug, []).append(plan)
        else:
            non_boot_plans.append(plan)

    parts_to_embed: list[tuple[str, str]] = []

    # 1. Migrate boot groups (cleanly merging multiple pinned items targeting the same boot doc)
    for boot_slug, items in sorted(boot_groups.items()):
        stats = _migrate_boot_group(
            service,
            boot_slug=boot_slug,
            items=items,
            split_mode=split_mode,
            now_str=now_str,
            parts_to_embed=parts_to_embed,
        )
        imported_count += stats["imported"]
        deduplicated_count += stats["deduplicated"]
        llm_jobs_enqueued += stats["llm_jobs"]
        rule_direct_count += stats["rule_direct"]
        superseded_marked_count += stats["superseded"]

    # 2. Migrate topic and diary entries
    for plan in non_boot_plans:
        use_llm_split = split_mode == "llm" and plan.char_count > OB_SHORT_THRESHOLD
        enqueue_summary = plan.target_type == "diary" and plan.in_recent_35d

        segment = {
            "seg_id": "seg_1",
            "content": plan.content,
            "sensitivity": plan.sensitivity,
            "verbatim": plan.verbatim,
            "playful": plan.playful,
            "keep_longer": plan.keep_longer,
        }

        ink_res = service.ink(
            target_type=plan.target_type,
            target_id=plan.target_slug if plan.target_type != "diary" else None,
            title=plan.title or None,
            category=plan.topic_category if plan.target_type == "topic" else None,
            fixed_sensitivity=plan.sensitivity if plan.target_type == "topic" else None,
            segments=[segment],
            idempotency_key=plan.idempotency_key,
            allow_duplicate=True,
            occurred_start=plan.occurred_start,
            author=plan.author,
            meta=plan.provenance_meta,
            job_priority=OB_MIGRATION_JOB_PRIORITY,
            skip_conflict_check=True,
            server_received_at=now_str,
            enqueue_summary=enqueue_summary,
            enqueue_derive=use_llm_split,
        )

        if ink_res.get("deduplicated"):
            deduplicated_count += 1
            continue

        imported_count += 1
        entry_id = ink_res["entry_id"]
        doc_id = ink_res["doc_id"]
        superseded_ts = (plan.superseded_at or now_str) if plan.superseded else None

        if plan.target_type == "diary" and plan.diary_date:
            if plan.in_recent_35d:
                recent_summary_days.add(plan.diary_date)
            else:
                older_diary_days_no_summary.add(plan.diary_date)

        if not use_llm_split:
            context_prefix = _build_context_prefix(
                target_slug=plan.target_slug,
                diary_date=plan.diary_date,
                title=plan.title,
            )
            created_parts = _replace_with_rule_parts(
                service,
                entry_id=entry_id,
                doc_id=doc_id,
                segments=[segment],
                context_prefix=context_prefix,
                superseded_at=superseded_ts,
                now_str=now_str,
            )
            parts_to_embed.extend(created_parts)
            rule_direct_count += 1
        else:
            llm_jobs_enqueued += 1
            if superseded_ts:
                _mark_entry_parts_superseded(service, entry_id=entry_id, superseded_at=superseded_ts)

        if plan.superseded:
            superseded_marked_count += 1

        if plan.target_type == "topic":
            touched_topic_doc_ids.add(doc_id)

    # Archive all touched topics AFTER all ink writes complete so multiple buckets routing to the
    # same topic:<slug> are not left active by auto-reactivation, and pass include_dark=True for dark topics.
    if effective_archive_topics and touched_topic_doc_ids:
        for doc_id in sorted(touched_topic_doc_ids):
            service.mend(
                action="set_doc_status",
                doc_id=doc_id,
                status="archived",
                include_dark=True,
                now=now_str,
            )
            archived_topic_doc_ids.add(doc_id)

    # 3. Resumable batched embeddings: query DB for ob_migrate:* parts still missing vectors for current model.
    embedded_parts = 0
    embedding_batches = 0
    embed_model: str | None = None
    if embed_provider is not None:
        embed_model = getattr(embed_provider, "model_name", "").strip() or None
        if embed_model:
            missing_parts = _fetch_missing_ob_migration_parts_for_embedding(
                service,
                model_name=embed_model,
            )
            if missing_parts:
                embedded_parts, embedding_batches = _batch_embed_parts(
                    service,
                    embed_provider,
                    missing_parts,
                    batch_size=embed_batch_size,
                )

    # Refresh light boot tokenizer in case light boot docs were populated
    service.sync_light_boot_tokenizer()

    return {
        "dry_run": False,
        "source_path": str(Path(source_path)),
        "total_buckets": len(raw_buckets),
        "split_mode": split_mode,
        "skip_superseded": skip_superseded,
        "archive_topics": effective_archive_topics,
        "archived_topics": len(archived_topic_doc_ids),
        "include_letters": bool(include_letters),
        "as_of": now_str,
        "current_business_date": today_str,
        "summary_cutoff_date": summary_cutoff_str,
        "imported": imported_count,
        "deduplicated": deduplicated_count,
        "skipped": skipped_count,
        "superseded_marked": superseded_marked_count,
        "rule_direct_entries": rule_direct_count,
        "llm_derive_jobs_enqueued": llm_jobs_enqueued,
        "recent_35d_summary_days": sorted(recent_summary_days),
        "older_diary_days_no_summary": sorted(older_diary_days_no_summary),
        "embedded_parts": embedded_parts,
        "embedding_batches": embedding_batches,
        "embed_model": embed_model,
        "job_priority": OB_MIGRATION_JOB_PRIORITY,
        "skip_conflict_check": True,
    }
