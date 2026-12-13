"""OB (Ombre-Brain) 700+ bucket migration tool with Dry-Run, conservative dark defaults, and low-cost derivation."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
OB_UNDATED_FALLBACK_DATE = "1970-01-01"

_VALID_SPLIT_MODES = frozenset({"rule", "llm"})
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNIX_LONG_DIGIT_RE = re.compile(r"^\d{9,}(?:\.\d+)?$")
_UNIX_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+\S")
_SLUG_CLEAN_RE = re.compile(r"[^\w\u4e00-\u9fff-]+")

_PINNED_KINDS = frozenset({"pinned", "boot", "core", "profile", "rules", "code_rules", "intimate"})
_TOPIC_KINDS = frozenset({"topic", "project", "subject", "专题", "项目"})
_DIARY_KINDS = frozenset({"diary", "session", "daily", "journal", "chat", "log", "日常"})

_DARK_SENS_VALUES = frozenset({"dark", "intimate", "nsfw", "private", "secret", "restricted", "sealed"})
_LIGHT_SENS_VALUES = frozenset({"light", "public", "safe", "normal"})

_CODE_BOOT_KEYWORDS = ("code_rules", "code", "coding", "dev", "engineering", "写代码", "代码规矩", "工程")
_RULES_BOOT_KEYWORDS = ("rules", "rule", "habit", "guideline", "规矩", "习惯", "相处")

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


def load_ob_buckets(source_path: str | Path) -> list[dict[str, Any]]:
    """Load OB buckets from a JSON array/object, JSONL file, or SQLite (`memories`/`buckets`) database."""
    path = Path(source_path)
    if not path.exists() or not path.is_file():
        raise ValidationError(f"OB migration source file not found: {path}", code="source_not_found")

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


def split_ob_content_by_rules(
    content: str,
    *,
    context_prefix: str = "",
    max_chars: int = OB_RULE_SPLIT_CHUNK_CHARS,
) -> list[str]:
    """Zero-LLM splitter for OB buckets using Markdown headings, blank-line paragraphs, and sentences."""
    stripped = content.strip()
    if not stripped:
        return []

    prefix = f"{context_prefix.strip()} " if context_prefix.strip() else ""
    if len(stripped) <= OB_SHORT_THRESHOLD:
        return [f"{prefix}{stripped}".strip()]

    # First group by Markdown headings so each section retains its heading context.
    sections: list[str] = []
    buf: list[str] = []
    for line in stripped.splitlines():
        if _HEADING_LINE_RE.match(line.strip()) and buf:
            joined = "\n".join(buf).strip()
            if joined:
                sections.append(joined)
            buf = [line]
        else:
            buf.append(line)
    if buf:
        joined = "\n".join(buf).strip()
        if joined:
            sections.append(joined)

    pieces: list[str] = []
    for sec in sections:
        if len(sec) <= max_chars:
            pieces.append(sec)
        else:
            sub_chunks = rule_split_segment(sec, max_chars=max_chars)
            pieces.extend(sub_chunks or [sec])

    return [f"{prefix}{piece}".strip() for piece in pieces if piece.strip()]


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
    provenance_meta: dict[str, Any] = field(default_factory=dict)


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
) -> tuple[list[PlannedBucket], str, str]:
    if split_mode not in _VALID_SPLIT_MODES:
        raise ValidationError(
            f"Invalid split_mode {split_mode!r}; expected 'rule' or 'llm'.",
            code="invalid_split_mode",
        )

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
            ("occurred_start", "occurred_at", "event_time", "created_at", "timestamp", "date", "updated_at"),
        )
        parsed_ts = _parse_ob_timestamp(raw_ts, user_tz=config.user_tz)
        missing_ts = parsed_ts is None
        occurred_start = parsed_ts if parsed_ts is not None else undated_fallback_ts

        # Classification: pinned -> boot, topic/project -> topic, diary/session -> diary, else ambiguous
        is_pinned = (
            _is_truthy(raw.get("pinned"))
            or _is_truthy(raw.get("is_pinned"))
            or raw_kind in _PINNED_KINDS
            or "pinned" in tags_lower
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
        elif raw_sens in _LIGHT_SENS_VALUES or _is_explicit_false(raw.get("is_dark")) or "light" in tags_lower:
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
            estimated_parts = 1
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
                provenance_meta=provenance_meta,
            )
        )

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


def dry_run_ob_migration(
    source_path: str | Path,
    config: RosemaryConfig,
    *,
    split_mode: str = "rule",
    skip_superseded: bool = False,
    now: str | datetime | None = None,
) -> dict[str, Any]:
    """Generate a structured Dry-Run report for OB migration without touching any database."""
    raw_buckets = load_ob_buckets(source_path)
    now_str = _resolve_as_of(config, now)
    scanner = SensitivityScanner(wordlist_path=config.sensitive_wordlist_path)

    plans, today_str, summary_cutoff_str = _plan_buckets(
        raw_buckets,
        config=config,
        scanner=scanner,
        split_mode=split_mode,
        skip_superseded=skip_superseded,
        now_str=now_str,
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

    missing_timestamps: list[dict[str, Any]] = []
    oversized_buckets: list[dict[str, Any]] = []
    ambiguous_items: list[dict[str, Any]] = []
    empty_content: list[dict[str, Any]] = []
    deleted_skipped: list[dict[str, Any]] = []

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
            continue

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
    review_warnings = [w for w in (boot_intimate_warning, conservative_dark_warning) if w]

    return {
        "dry_run": True,
        "source_path": str(Path(source_path)),
        "total_buckets": len(raw_buckets),
        "split_mode": split_mode,
        "skip_superseded": skip_superseded,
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
        "anomalies": {
            "missing_timestamps": missing_timestamps,
            "oversized_buckets": oversized_buckets,
            "ambiguous_classification": ambiguous_items,
            "empty_content": empty_content,
            "soft_deleted_skipped": deleted_skipped,
        },
        "boot_merge_plan": boot_merge_plan,
        "manual_review_highlights": {
            "requires_review": bool(
                boot_merge_plan or sensitivity_counts["conservative_dark"] > 0 or missing_timestamps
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
        old_part_ids = [
            row["id"]
            for row in conn.execute("SELECT id FROM parts WHERE entry_id = ?", (entry_id,)).fetchall()
        ]
        if old_part_ids:
            placeholders = ",".join("?" for _ in old_part_ids)
            conn.execute(f"DELETE FROM parts_fts WHERE part_id IN ({placeholders})", old_part_ids)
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
                tokens = service.tokenizer.tokenize_for_fts(piece)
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
        if existing_entry["idempotency_key"] and str(existing_entry["idempotency_key"]).startswith("ob_migrate:"):
            already_migrated_ids.add(str(existing_entry["idempotency_key"]).removeprefix("ob_migrate:"))
        if existing_entry["meta_json"]:
            try:
                loaded_meta = json.loads(existing_entry["meta_json"])
                if isinstance(loaded_meta, dict):
                    existing_meta = loaded_meta
                    if loaded_meta.get("ob_id"):
                        already_migrated_ids.add(str(loaded_meta["ob_id"]))
                    for oid in loaded_meta.get("ob_ids") or []:
                        already_migrated_ids.add(str(oid))
            except json.JSONDecodeError:
                existing_meta = {}

    new_items = [item for item in ordered if item.ob_id not in already_migrated_ids]
    dedup_count = len(ordered) - len(new_items)
    if not new_items:
        return {"imported": 0, "deduplicated": dedup_count, "llm_jobs": 0, "rule_direct": 0, "superseded": 0}

    merged_blocks = [_format_boot_item_block(item) for item in new_items]
    merged_text = "\n\n".join(merged_blocks)
    all_ob_ids = list(dict.fromkeys([*(existing_meta.get("ob_ids") or []), *[item.ob_id for item in new_items]]))
    all_idem_keys = [f"ob_migrate:{oid}" for oid in all_ob_ids]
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
        primary_idem_key = (
            new_items[0].idempotency_key
            if len(new_items) == 1
            else f"ob_migrate:{new_items[0].ob_id}"
        )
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
    sens_clause = "" if service.config.allow_external_dark_derivation else "AND p.sensitivity = 'light'"
    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT p.id, p.content
            FROM parts p
            JOIN entries e ON e.id = p.entry_id
            LEFT JOIN part_embeddings pe
              ON pe.part_id = p.id AND pe.model_name = ?
            WHERE p.deleted_at IS NULL
              AND e.deleted_at IS NULL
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
                    f"SELECT id FROM parts WHERE id IN ({placeholders}) AND sensitivity = 'light'",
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

    raw_buckets = load_ob_buckets(source_path)
    _, now_str = service._resolve_now(now)
    plans, today_str, summary_cutoff_str = _plan_buckets(
        raw_buckets,
        config=service.config,
        scanner=service.scanner,
        split_mode=split_mode,
        skip_superseded=skip_superseded,
        now_str=now_str,
    )

    imported_count = 0
    deduplicated_count = 0
    skipped_count = 0
    superseded_marked_count = 0
    rule_direct_count = 0
    llm_jobs_enqueued = 0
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
