"""Provider-agnostic OpenAI-compatible LLM & Embedding providers plus local rule fallback."""

from __future__ import annotations

import json
import math
import re
import struct
import threading
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from rosemary.config import RosemaryConfig

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)>", re.DOTALL | re.IGNORECASE)
_HAS_SUMPROD = hasattr(math, "sumprod")

DEFAULT_GATE_TIMEOUT_SECONDS = 6.0
DEFAULT_REWRITE_TIMEOUT_SECONDS = 4.0
MAX_CUES_PER_PART = 3
MAX_CUE_CHARS = 80


# ---------------------------------------------------------------------------
# Compact float32 vector helpers (pure stdlib, zero numpy dependency)
# ---------------------------------------------------------------------------


def pack_vector(vec: Sequence[float]) -> bytes:
    """Pack a sequence of floats into a compact little-endian float32 BLOB."""
    n = len(vec)
    if n == 0:
        return b""
    return struct.pack(f"<{n}f", *(float(v) for v in vec))


def unpack_vector(blob: bytes, expected_dim: int | None = None) -> tuple[float, ...]:
    """Unpack a little-endian float32 BLOB into a tuple of floats."""
    if not blob:
        if expected_dim not in (None, 0):
            raise ValueError(f"Expected vector of dim {expected_dim}, got empty bytes")
        return ()
    if len(blob) % 4 != 0:
        raise ValueError(f"Invalid float32 vector byte length: {len(blob)}")
    dim = len(blob) // 4
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"Vector dim mismatch: expected {expected_dim}, got {dim}")
    return struct.unpack(f"<{dim}f", blob)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors; returns 0.0 on mismatch or zero norm."""
    if len(a) != len(b) or not a:
        return 0.0
    if _HAS_SUMPROD:
        dot = float(math.sumprod(a, b))
        norm_a = float(math.sumprod(a, a))
        norm_b = float(math.sumprod(b, b))
    else:
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for x, y in zip(a, b):
            fx = float(x)
            fy = float(y)
            dot += fx * fy
            norm_a += fx * fx
            norm_b += fy * fy
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# ---------------------------------------------------------------------------
# Provider protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    """Read-only derivation & summarization model interface.

    Implementations MUST NEVER alter memory sensitivity.
    """

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        """Split a non-verbatim segment into searchable event parts (read-only)."""
        ...

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        """Generate daily summary dict: {'fine_text', 'coarse_text', 'key_points'}."""
        ...

    def summarize_chunk(
        self,
        chunk_text: str,
        *,
        keep_longer_items: list[str],
        diary_date: str,
    ) -> dict[str, Any]:
        """Map step for oversized (>10k char) single-day summarization."""
        ...

    def reduce_day_summaries(
        self,
        chunk_summaries: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        """Reduce step merging chunk summaries into final daily summary dict."""
        ...

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        """Generate weekly summary from ONLY the 7 days' sealed coarse_text + key_points."""
        ...

    def detect_conflict(
        self,
        new_text: str,
        existing_text: str,
        *,
        new_context: str = "",
        existing_context: str = "",
    ) -> dict[str, Any]:
        """Check if `new_text` factually contradicts or supersedes `existing_text`.

        Returns {'is_conflict': bool, 'evidence': str}.
        """
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embedding model interface with explicit model_name isolation."""

    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string, preserving input order."""
        ...


# ---------------------------------------------------------------------------
# Deterministic local rule fallback helpers
# ---------------------------------------------------------------------------


def _truncate_clean(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 1].rstrip() + "…"


def _truncate_sentence_clean(text: str, max_chars: int) -> str:
    """Truncate text cleanly at sentence/clause boundaries before falling back to ellipsis."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[:max_chars]

    window = cleaned[:max_chars]
    min_sent_pos = int(max_chars * 0.55)
    last_sent = -1
    for ch in ("。", "！", "？", "!", "?"):
        pos = window.rfind(ch)
        if pos > last_sent:
            last_sent = pos
    if last_sent >= min_sent_pos:
        return window[: last_sent + 1].rstrip()

    min_clause_pos = int(max_chars * 0.65)
    last_clause = -1
    for ch in ("；", "，", ";", ","):
        pos = window.rfind(ch)
        if pos > last_clause:
            last_clause = pos
    if last_clause >= min_clause_pos:
        prefix = window[:last_clause].rstrip()
        if prefix and len(prefix) + 1 <= max_chars:
            return prefix + "。"
        if prefix:
            return prefix

    return cleaned[: max_chars - 1].rstrip() + "…"


def normalize_cues(
    raw_cues: Any,
    *,
    max_cues: int = MAX_CUES_PER_PART,
    max_chars: int = MAX_CUE_CHARS,
) -> list[str]:
    """Clean, truncate, deduplicate (case-insensitively), and cap associative cues."""
    if not isinstance(raw_cues, (list, tuple)):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_cues:
        if not isinstance(item, str):
            continue
        text = _truncate_clean(item, max_chars)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= max_cues:
            break
    return cleaned


def _one_sentence(text: str, max_chars: int = 80) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    first = parts[0] if parts else cleaned
    return _truncate_sentence_clean(first, max_chars)


def _merge_key_points(
    existing: Sequence[str],
    keep_longer_items: Sequence[str],
    *,
    max_total_with_ordinary: int = 5,
    ordinary_max_chars: int = 40,
    anchor_max_chars: int = 80,
) -> list[str]:
    anchors: list[str] = []
    seen_anchors: set[str] = set()
    for raw in keep_longer_items:
        if not isinstance(raw, str):
            continue
        point = _one_sentence(raw, anchor_max_chars)
        key = point.casefold()
        if point and key not in seen_anchors:
            seen_anchors.add(key)
            anchors.append(point)

    remaining_slots = max(0, max_total_with_ordinary - len(anchors))
    if remaining_slots == 0:
        return anchors

    ordinary: list[str] = []
    seen_ordinary: set[str] = set()
    for raw in existing:
        if not isinstance(raw, str):
            continue
        point = _one_sentence(raw, ordinary_max_chars)
        if not point:
            continue
        key = point.casefold()
        if key in seen_anchors or key in seen_ordinary:
            continue
        if any(
            (len(point) >= 6 and point in anchor) or (len(anchor) >= 6 and anchor in point)
            for anchor in anchors
        ):
            continue
        seen_ordinary.add(key)
        ordinary.append(point)
        if len(ordinary) >= remaining_slots:
            break

    return [*anchors, *ordinary]


def rule_split_segment(
    content: str,
    *,
    context_hint: str = "",
    max_chars: int = 700,
) -> list[str]:
    """Deterministically split text into non-empty chunks without LLM calls.

    Preserves short content as-is; splits long text by blank-line paragraphs and
    then by sentence boundaries. Never changes sensitivity.
    """
    _ = context_hint  # Reserved for optional contextual enrichment
    stripped = content.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if p.strip()]
    chunks: list[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        buf = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if buf:
                    chunks.append(buf)
                    buf = ""
                for start in range(0, len(sent), max_chars):
                    piece = sent[start : start + max_chars].strip()
                    if piece:
                        chunks.append(piece)
                continue
            candidate = f"{buf} {sent}".strip() if buf else sent
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = sent
        if buf:
            chunks.append(buf)

    return chunks or [stripped]


_CONFLICT_REVERSAL_MARKERS: tuple[str, ...] = (
    "不再",
    "改用",
    "改为",
    "改成",
    "改成了",
    "换成",
    "换成了",
    "换了",
    "戒了",
    "戒掉",
    "搬到",
    "搬去",
    "换到",
    "不吃",
    "不喝",
    "不用",
    "不喜欢",
    "讨厌",
    "停用",
    "放弃",
    "取消了",
    "离职",
    "分手",
    "no longer",
    "switched to",
    "stopped ",
    "quit ",
    "moved to",
)

_CONFLICT_STOPWORDS: frozenset[str] = frozenset(
    {
        "今天", "昨天", "前天", "明天", "最近", "现在", "以前", "以后", "后来", "已经", "一直",
        "平时", "日常", "每天", "经常", "开始", "决定", "正式", "准备", "还是", "其实", "非常",
        "比较", "特别", "感觉", "觉得", "我们", "你们", "他们", "自己", "这个", "那个", "一个",
        "一下", "一点", "因为", "所以", "但是", "然后", "而且", "如果", "虽然", "不过", "可以",
        "需要", "喜欢", "讨厌", "偏好", "使用", "住在", "不再", "改用", "改为", "改成", "换成",
        "戒了", "搬到", "搬去", "换到", "不吃", "不喝", "不用", "停用", "放弃", "每天早上",
        "the", "and", "for", "with", "that", "this", "from", "have", "been", "now", "use", "using",
    }
)

_CONFLICT_RESIDENCE_RE = re.compile(r"(?:住在|搬到|搬去|定居在|移居到|搬家到)([\u4e00-\u9fffA-Za-z0-9]{2,8})")
_CONFLICT_ATTR_RE = re.compile(
    r"(偏好|主力语言|主力编辑器|默认编辑器|最喜欢的[\u4e00-\u9fff]{1,4}|工作在|公司在)"
    r"(?:是|为|用|使用|：|:)?([\u4e00-\u9fffA-Za-z0-9_+#.-]{2,14})"
)
_CONFLICT_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+#.-]{1,24}")
_CONFLICT_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _extract_conflict_topic_tokens(text: str) -> set[str]:
    """Extract conservative subject/topic tokens (ASCII terms + CJK 2-char bigrams) excluding generic words."""
    tokens: set[str] = set()
    for m in _CONFLICT_ASCII_TOKEN_RE.finditer(text):
        tok = m.group(0).lower()
        if tok not in _CONFLICT_STOPWORDS:
            tokens.add(tok)
    for m in _CONFLICT_CJK_SPAN_RE.finditer(text):
        span = m.group(0)
        if len(span) <= 4 and span not in _CONFLICT_STOPWORDS:
            tokens.add(span)
        for i in range(len(span) - 1):
            bg = span[i : i + 2]
            if bg not in _CONFLICT_STOPWORDS:
                tokens.add(bg)
    return tokens


class RuleBasedLLMProvider:
    """Deterministic local rule-based fallback implementing LLMProvider."""

    def __init__(self, *, split_max_chars: int = 700) -> None:
        self.split_max_chars = split_max_chars

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        return rule_split_segment(content, context_hint=context_hint, max_chars=self.split_max_chars)

    def split_segment_with_cues(self, content: str, *, context_hint: str = "") -> list[dict[str, Any]]:
        """Return structured parts with empty cues while preserving subclass `split_segment` overrides."""
        pieces = self.split_segment(content, context_hint=context_hint)
        return [{"content": piece, "cues": []} for piece in pieces if isinstance(piece, str) and piece.strip()]

    @staticmethod
    def _summarize_text(
        text: str,
        *,
        keep_longer_items: list[str],
    ) -> dict[str, Any]:
        key_points = _merge_key_points([], keep_longer_items)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        body = "；".join(lines)

        anchor_prefix = f"【重点】{'；'.join(key_points)}。" if key_points else ""
        fine_raw = f"{anchor_prefix}{body}".strip() if anchor_prefix else body
        coarse_raw = f"{anchor_prefix}{_one_sentence(body, 110)}".strip() if anchor_prefix else body

        return {
            "fine_text": _truncate_sentence_clean(fine_raw, 320),
            "coarse_text": _truncate_sentence_clean(coarse_raw, 140),
            "key_points": key_points,
        }

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        _ = (track, diary_date)
        return self._summarize_text(entries_text, keep_longer_items=keep_longer_items)

    def summarize_chunk(
        self,
        chunk_text: str,
        *,
        keep_longer_items: list[str],
        diary_date: str,
    ) -> dict[str, Any]:
        _ = diary_date
        return self._summarize_text(chunk_text, keep_longer_items=keep_longer_items)

    def reduce_day_summaries(
        self,
        chunk_summaries: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        _ = (track, diary_date)
        chunk_points: list[str] = []
        fine_pieces: list[str] = []
        coarse_pieces: list[str] = []
        for cs in chunk_summaries:
            if cs.get("fine_text"):
                fine_pieces.append(str(cs["fine_text"]).strip())
            if cs.get("coarse_text"):
                coarse_pieces.append(str(cs["coarse_text"]).strip())
            for kp in cs.get("key_points") or []:
                chunk_points.append(str(kp))

        key_points = _merge_key_points(chunk_points, keep_longer_items)
        anchor_prefix = f"【重点】{'；'.join(key_points)}。" if key_points else ""

        fine_body = " ".join(fine_pieces).strip()
        coarse_body = " ".join(coarse_pieces).strip()
        fine_raw = f"{anchor_prefix}{fine_body}".strip() if anchor_prefix and anchor_prefix not in fine_body else fine_body
        coarse_raw = (
            f"{anchor_prefix}{coarse_body}".strip()
            if anchor_prefix and anchor_prefix not in coarse_body
            else coarse_body
        )

        return {
            "fine_text": _truncate_sentence_clean(fine_raw, 320),
            "coarse_text": _truncate_sentence_clean(coarse_raw, 140),
            "key_points": key_points,
        }

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        _ = (week_key, track)
        day_points: list[str] = []
        lines: list[str] = []
        for item in daily_coarses:
            d_label = str(item.get("date") or item.get("period_key") or "").strip()
            c_text = str(item.get("coarse_text") or "").strip()
            if c_text:
                lines.append(f"{d_label}: {c_text}" if d_label else c_text)
            for kp in item.get("key_points") or []:
                day_points.append(str(kp))

        key_points = _merge_key_points(day_points, keep_longer_items)
        anchor_prefix = f"【重点】{'；'.join(key_points)}。" if key_points else ""
        joined = "；".join(lines)
        coarse_raw = f"{anchor_prefix}{joined}".strip() if anchor_prefix and anchor_prefix not in joined else joined

        return {
            "coarse_text": _truncate_sentence_clean(coarse_raw, 350),
            "key_points": key_points,
        }

    def detect_conflict(
        self,
        new_text: str,
        existing_text: str,
        *,
        new_context: str = "",
        existing_context: str = "",
    ) -> dict[str, Any]:
        """Conservative local rule-based factual contradiction / supersession detector."""
        _ = (new_context, existing_context)
        new_clean = re.sub(r"\s+", " ", new_text).strip()
        old_clean = re.sub(r"\s+", " ", existing_text).strip()
        if not new_clean or not old_clean or new_clean == old_clean:
            return {"same_fact": False, "conflict": False, "is_conflict": False, "evidence": ""}

        # 1. Residence change: e.g., "住在杭州" vs "搬到上海" / "住在上海"
        old_res = _CONFLICT_RESIDENCE_RE.search(old_clean)
        new_res = _CONFLICT_RESIDENCE_RE.search(new_clean)
        if old_res and new_res:
            old_place = old_res.group(1)
            new_place = new_res.group(1)
            if old_place != new_place and old_place not in new_place and new_place not in old_place:
                return {
                    "same_fact": True,
                    "conflict": True,
                    "is_conflict": True,
                    "evidence": f"居住地变更：旧记录「{old_place}」与新记录「{new_place}」冲突",
                }

        # 2. Explicit attribute value change: e.g., "主力语言是Java" vs "主力语言改为Python"
        old_attr = _CONFLICT_ATTR_RE.search(old_clean)
        new_attr = _CONFLICT_ATTR_RE.search(new_clean)
        if old_attr and new_attr and old_attr.group(1) == new_attr.group(1):
            old_val = old_attr.group(2)
            new_val = new_attr.group(2)
            if old_val.lower() != new_val.lower() and old_val not in new_val and new_val not in old_val:
                return {
                    "same_fact": True,
                    "conflict": True,
                    "is_conflict": True,
                    "evidence": f"属性「{old_attr.group(1)}」变更：旧值「{old_val}」与新值「{new_val}」冲突",
                }

        # 3. Reversal / replacement marker in new_text + shared subject/topic tokens
        new_lower = new_clean.lower()
        old_lower = old_clean.lower()
        matched_marker: str | None = None
        for marker in _CONFLICT_REVERSAL_MARKERS:
            if marker in new_lower and marker not in old_lower:
                matched_marker = marker.strip()
                break

        if matched_marker is not None:
            new_tokens = _extract_conflict_topic_tokens(new_clean)
            old_tokens = _extract_conflict_topic_tokens(old_clean)
            # Exclude tokens that are purely part of the marker itself
            marker_tokens = _extract_conflict_topic_tokens(matched_marker)
            shared = sorted((new_tokens & old_tokens) - marker_tokens)
            if shared:
                sample = "、".join(shared[:3])
                return {
                    "same_fact": True,
                    "conflict": True,
                    "is_conflict": True,
                    "evidence": f"新记忆出现状态变更/否定标记「{matched_marker}」，与旧记忆共享主题「{sample}」",
                }

        return {"same_fact": False, "conflict": False, "is_conflict": False, "evidence": ""}


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP implementations (provider-agnostic, zero key-prefix checks)
# ---------------------------------------------------------------------------


def _build_endpoint(base_url: str, suffix: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must be a non-empty URL")
    if cleaned.endswith(suffix):
        return cleaned
    return f"{cleaned}{suffix}"


def _extract_json_payload(raw_text: str) -> Any:
    text = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Attempt to locate the first JSON object or array in the response text.
        for start_ch, end_ch in (("{", "}"), ("[", "]")):
            start = text.find(start_ch)
            end = text.rfind(end_ch)
            if start != -1 and end > start:
                return json.loads(text[start : end + 1])
        raise


_NO_THINKING_PARAM_ENDPOINTS: set[tuple[str, str]] = set()
_NO_THINKING_LOCK = threading.Lock()
_SECRET_SNIPPET_RE = re.compile(
    r"(?i)(Bearer\s+[A-Za-z0-9._\-+/=]+|sk-[A-Za-z0-9._\-]{8,}|(?:api[_-]?key|token|secret)\s*[:=]\s*['\"]?[^\s'\",;}{]+)"
)


def _format_http_error_snippet(
    resp: httpx.Response,
    *,
    api_key: str = "",
    max_chars: int = 300,
) -> str:
    """Return a concise, single-line, secret-redacted snippet of an HTTP error body (no headers)."""
    try:
        raw_text = resp.text
    except Exception:
        return ""
    if not raw_text:
        return ""
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    if not cleaned:
        return ""
    cleaned = _SECRET_SNIPPET_RE.sub("[REDACTED]", cleaned)
    if api_key and len(api_key) >= 6:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _raise_for_status_with_detail(
    resp: httpx.Response,
    *,
    api_key: str = "",
    max_chars: int = 300,
) -> None:
    """Raise `httpx.HTTPStatusError` on 4xx/5xx with a redacted response body snippet appended."""
    if not resp.is_error:
        return
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        snippet = _format_http_error_snippet(resp, api_key=api_key, max_chars=max_chars)
        if not snippet:
            raise
        raise httpx.HTTPStatusError(
            f"{exc} | body: {snippet}",
            request=exc.request,
            response=exc.response,
        ) from exc


def clear_thinking_param_cache() -> None:
    """Clear the in-memory cache of (base_url, model) endpoints that reject `enable_thinking`."""
    with _NO_THINKING_LOCK:
        _NO_THINKING_PARAM_ENDPOINTS.clear()


class OpenAICompatibleLLMProvider:
    """Provider-agnostic OpenAI-compatible chat completions client for derivation & summaries."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout: float = 60.0,
        temperature: float = 0.2,
        client: httpx.Client | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be non-empty")
        self.base_url = base_url.strip().rstrip("/")
        self.endpoint = _build_endpoint(base_url, "/chat/completions")
        self.api_key = api_key.strip()
        self.model_name = model_name.strip()
        self.timeout = timeout
        self.temperature = temperature
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_chat(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> httpx.Response:
        if self._external_client is not None:
            return self._external_client.post(
                self.endpoint,
                headers=self._headers(),
                json=payload,
                timeout=timeout,
            )
        with httpx.Client(timeout=timeout) as http_client:
            return http_client.post(
                self.endpoint,
                headers=self._headers(),
                json=payload,
            )

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        timeout: float | None = None,
        disable_thinking: bool = False,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_timeout = self.timeout if timeout is None else float(timeout)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": eff_temp,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        cache_key = (self.base_url.rstrip("/"), self.model_name)
        if disable_thinking:
            with _NO_THINKING_LOCK:
                skip_thinking_param = cache_key in _NO_THINKING_PARAM_ENDPOINTS
            if not skip_thinking_param:
                payload["enable_thinking"] = False
        if extra_body:
            payload.update(extra_body)

        resp = self._post_chat(payload, timeout=eff_timeout)
        if disable_thinking and resp.status_code in (400, 422) and "enable_thinking" in payload:
            with _NO_THINKING_LOCK:
                _NO_THINKING_PARAM_ENDPOINTS.add(cache_key)
            fallback_payload = dict(payload)
            fallback_payload.pop("enable_thinking", None)
            resp = self._post_chat(fallback_payload, timeout=eff_timeout)

        _raise_for_status_with_detail(resp, api_key=self.api_key)
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("LLM response contained no choices")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM response message content was empty")
        parsed = _extract_json_payload(content)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
        return parsed

    def split_segment_with_cues(self, content: str, *, context_hint: str = "") -> list[dict[str, Any]]:
        """Split a non-verbatim segment into event parts plus 0-3 cross-topic associative cues per part.

        Backward-compatible with LLM responses returning either:
        - {"parts": [{"content": "...", "cues": ["...", "..."]}]}
        - {"parts": ["片段1", "片段2"]} (legacy string list -> cues=[])
        """
        system_prompt = (
            "你是 Rosemary 记忆库的只读派生切片器。请按完整事件/场景切分给定文本，"
            "每段尽量保持在约 300–800 字的完整一幕，保留场景温度、情绪脉络、物件/环境线索与主观感受，"
            "避免把连贯对话或同一场景切得过碎；若原文较短且属于同一场景可直接保持一整段。"
            "同时补全必要的主语与上下文，严禁修改或评判密级。"
            "请为每段额外生成 1–3 条跨话题联想线索（cues）：写出未来聊天时可能自然触发这段回忆的处境、问法或独特细节。"
            '只输出 JSON：{"parts": [{"content": "片段1", "cues": ["线索1", "线索2"]}]}。'
        )
        user_prompt = json.dumps(
            {"context_hint": context_hint, "content": content},
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        raw_parts = data.get("parts")
        if not isinstance(raw_parts, list):
            raise ValueError("LLM split_segment JSON missing 'parts' list")

        structured: list[dict[str, Any]] = []
        for item in raw_parts:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    structured.append({"content": text, "cues": []})
            elif isinstance(item, dict):
                text = str(item.get("content") or item.get("text") or "").strip()
                if text:
                    cues = normalize_cues(item.get("cues"))
                    structured.append({"content": text, "cues": cues})

        if not structured:
            fallback = content.strip()
            return [{"content": fallback, "cues": []}] if fallback else []
        return structured

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        items = self.split_segment_with_cues(content, context_hint=context_hint)
        parts = [item["content"] for item in items if item.get("content")]
        return parts or [content.strip()]

    def gate_recall_candidates(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        limit: int = 2,
        recent_turns: Sequence[str] | None = None,
        timeout: float = DEFAULT_GATE_TIMEOUT_SECONDS,
    ) -> list[str]:
        """Companion relevance gate for /recall-hook (temperature=0, thinking disabled, 6s default timeout).

        Returns a validated subset of candidate `part_id`s (up to `limit`, may be empty `[]`).
        """
        if not candidates or limit < 1:
            return []

        valid_ids: list[str] = []
        valid_set: set[str] = set()
        compact_candidates: list[dict[str, Any]] = []
        for cand in candidates:
            pid = str(cand.get("part_id") or "").strip()
            if not pid or pid in valid_set:
                continue
            valid_ids.append(pid)
            valid_set.add(pid)
            compact_candidates.append(
                {
                    "part_id": pid,
                    "occurred_start": cand.get("occurred_start") or cand.get("diary_date") or "",
                    "doc_slug": cand.get("doc_slug") or "",
                    "content": _truncate_clean(str(cand.get("content") or ""), 240),
                }
            )

        if not compact_candidates:
            return []

        system_prompt = (
            "你是 Rosemary 记忆库的伴侣相关性小闸（只读筛选器）。"
            "判据只有一句：一个用心的伴侣此刻会不会自然想到这件事？"
            "撞词、泛情绪相近、眼前对话里已有的内容不选；沉重旧事除非正在谈同一件否则不选；"
            f"宁可少选，最多选 {int(limit)} 条，返回空数组 [] 是完全正常的。"
            '只输出 JSON：{"selected_part_ids": ["prt_..."]}。'
        )
        payload_obj: dict[str, Any] = {
            "query": query,
            "limit": int(limit),
            "candidates": compact_candidates,
        }
        if recent_turns:
            payload_obj["recent_turns"] = [
                _truncate_clean(str(t), 200) for t in recent_turns[-4:] if str(t).strip()
            ]
        user_prompt = json.dumps(payload_obj, ensure_ascii=False)

        data = self._chat_json(
            system_prompt,
            user_prompt,
            temperature=0.0,
            timeout=timeout,
            disable_thinking=True,
        )
        raw_selected = (
            data.get("selected_part_ids")
            if "selected_part_ids" in data
            else data.get("selected_ids", data.get("selected"))
        )
        if not isinstance(raw_selected, list):
            raise ValueError("LLM gate_recall_candidates JSON missing 'selected_part_ids' list")

        selected: list[str] = []
        seen: set[str] = set()
        for raw_id in raw_selected:
            pid = str(raw_id).strip()
            if pid in valid_set and pid not in seen:
                seen.add(pid)
                selected.append(pid)
                if len(selected) >= limit:
                    break
        return selected

    def rewrite_short_query(
        self,
        query: str,
        recent_turns: Sequence[str],
        *,
        timeout: float = DEFAULT_REWRITE_TIMEOUT_SECONDS,
    ) -> str:
        """Rewrite a short/coreferential query using recent 1-2 turns into a standalone search query."""
        cleaned_query = query.strip()
        cleaned_turns = [_truncate_clean(str(t), 240) for t in recent_turns[-4:] if str(t).strip()]
        if not cleaned_query or not cleaned_turns:
            return cleaned_query

        system_prompt = (
            "你是 Rosemary 检索查询补全器。用户最新一句较短或包含指代词（如“那个”“后来”“它”），"
            "请结合近 1–2 轮上下文补全成一句简短、独立、适合检索记忆库的查询；不要扩写无关内容。"
            '只输出 JSON：{"rewritten_query": "..."}。'
        )
        user_prompt = json.dumps(
            {"query": cleaned_query, "recent_turns": cleaned_turns},
            ensure_ascii=False,
        )
        data = self._chat_json(
            system_prompt,
            user_prompt,
            temperature=0.0,
            timeout=timeout,
            disable_thinking=True,
        )
        rewritten = str(data.get("rewritten_query") or data.get("query") or "").strip()
        return _truncate_clean(rewritten, 200) if rewritten else cleaned_query

    def summarize_day(
        self,
        entries_text: str,
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        system_prompt = (
            "你是 Rosemary 日记摘要生成器（只读派生，不改变密级）。"
            "直接沿用原文里的人名或称呼（如婷、澄等），保持与原文一致的视角，"
            "不要改写成“用户/AI/助手”，也不要擅自切换人称。"
            "请根据单日日记生成："
            "1) 细日摘要（fine_text）：精炼提炼当天核心脉络，建议 180–260 字，严禁超过 320 字，必须以完整句收尾；"
            "末尾用极简一句话保留当天的「收尾心境/未完话头」（格式如「收尾心境：...」），方便次日自然接续，整体仍<=320字；"
            "2) 粗日摘要（coarse_text）：精简为 80–120 字，严禁超过 140 字，完整句收尾；"
            "3) 关键锚点清单（key_points）：仅提炼 3–5 条核心要点，每条<=30字（必须完整保住所有 keep_longer_items 核心信息）。"
            '只输出 JSON：{"fine_text": "...", "coarse_text": "...", "key_points": ["..."]}。'
        )
        user_prompt = json.dumps(
            {
                "diary_date": diary_date,
                "track": track,
                "keep_longer_items": keep_longer_items,
                "entries_text": entries_text,
            },
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        return {
            "fine_text": str(data.get("fine_text") or "").strip(),
            "coarse_text": str(data.get("coarse_text") or "").strip(),
            "key_points": [str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()],
        }

    def summarize_chunk(
        self,
        chunk_text: str,
        *,
        keep_longer_items: list[str],
        diary_date: str,
    ) -> dict[str, Any]:
        system_prompt = (
            "你是 Rosemary 超长单日摘要的 Map 阶段生成器。"
            "直接沿用原文里的人名或称呼（如婷、澄等），保持与原文一致的视角，"
            "不要改写成“用户/AI/助手”，也不要擅自切换人称。"
            "请简明提炼当前分段的细摘要（fine_text，<=260字，完整句收尾）、"
            "粗摘要（coarse_text，<=120字，完整句收尾）与 key_points"
            "（普通要点 3–5 条、每条<=30字，必须完整保留所有 keep_longer_items）。"
            '只输出 JSON：{"fine_text": "...", "coarse_text": "...", "key_points": ["..."]}。'
        )
        user_prompt = json.dumps(
            {
                "diary_date": diary_date,
                "keep_longer_items": keep_longer_items,
                "chunk_text": chunk_text,
            },
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        return {
            "fine_text": str(data.get("fine_text") or "").strip(),
            "coarse_text": str(data.get("coarse_text") or "").strip(),
            "key_points": [str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()],
        }

    def reduce_day_summaries(
        self,
        chunk_summaries: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        track: str,
        diary_date: str,
    ) -> dict[str, Any]:
        system_prompt = (
            "你是 Rosemary 超长单日摘要的 Reduce 阶段合并器。"
            "直接沿用原文里的人名或称呼（如婷、澄等），保持与原文一致的视角，"
            "不要改写成“用户/AI/助手”，也不要擅自切换人称。"
            "请合并各分段摘要为最终单日摘要："
            "fine_text 精炼提炼核心脉络（建议 180–260 字，严禁超过 320 字，完整句收尾；"
            "末尾用极简一句话保留当天的「收尾心境/未完话头」，格式如「收尾心境：...」，方便次日自然接续，整体仍<=320字）、"
            "coarse_text（精简为 80–120 字，严禁超过 140 字，完整句收尾）、"
            "key_points（仅提炼 3–5 条核心要点，每条<=30字，必须完整保住所有 keep_longer_items）。"
            '只输出 JSON：{"fine_text": "...", "coarse_text": "...", "key_points": ["..."]}。'
        )
        user_prompt = json.dumps(
            {
                "diary_date": diary_date,
                "track": track,
                "keep_longer_items": keep_longer_items,
                "chunk_summaries": chunk_summaries,
            },
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        return {
            "fine_text": str(data.get("fine_text") or "").strip(),
            "coarse_text": str(data.get("coarse_text") or "").strip(),
            "key_points": [str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()],
        }

    def summarize_week(
        self,
        daily_coarses: list[dict[str, Any]],
        *,
        keep_longer_items: list[str],
        week_key: str,
        track: str,
    ) -> dict[str, Any]:
        system_prompt = (
            "你是 Rosemary 自然周摘要生成器。"
            "直接沿用原文里的人名或称呼（如婷、澄等），保持与原文一致的视角，"
            "不要改写成“用户/AI/助手”，也不要擅自切换人称。"
            "严格基于输入的每日已封账粗摘要与 key_points 提炼本周主线，不要写成逐日流水账："
            "输出 coarse_text（建议 200–300 字，严禁超过 350 字，完整句收尾）和 "
            "key_points（仅提炼 3–5 条本周核心脉络，每条<=30字，必须保留全部 keep_longer_items）。"
            '只输出 JSON：{"coarse_text": "...", "key_points": ["..."]}。'
        )
        user_prompt = json.dumps(
            {
                "week_key": week_key,
                "track": track,
                "keep_longer_items": keep_longer_items,
                "daily_coarses": daily_coarses,
            },
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        return {
            "coarse_text": str(data.get("coarse_text") or "").strip(),
            "key_points": [str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()],
        }

    def detect_conflict(
        self,
        new_text: str,
        existing_text: str,
        *,
        new_context: str = "",
        existing_context: str = "",
    ) -> dict[str, Any]:
        system_prompt = (
            "你是 Rosemary 记忆库的事实冲突双门控检测器（只读派生，严禁改变密级）。"
            "请按两步严格判断："
            "1) same_fact：新旧两条记忆是否在描述同一个具体事实、偏好、属性、习惯或约定？"
            "仅仅共享年份、人名、地点、项目名或同一大话题，不算 same_fact；"
            "2) conflict：在 same_fact 为 true 的前提下，新记忆是否与旧记忆明确矛盾或新状态明确推翻/取代旧状态？"
            "正常的随时间状态演进、阶段性进展、互补性补充细节、玩笑调侃或角色扮演都不算 conflict。"
            "只有当 same_fact 和 conflict 同时为 true 时才构成真正的冲突。"
            '只输出 JSON：{"same_fact": true/false, "conflict": true/false, "evidence": "引用新旧原文关键片段的简短中文依据"}。'
        )
        user_prompt = json.dumps(
            {
                "new_context": new_context,
                "new_text": new_text,
                "existing_context": existing_context,
                "existing_text": existing_text,
            },
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        if "same_fact" in data and "conflict" in data:
            same_fact = bool(data["same_fact"])
            conflict = bool(data["conflict"])
            is_conflict = same_fact and conflict
        else:
            is_conflict = bool(data.get("is_conflict", False))
            same_fact = bool(data.get("same_fact", is_conflict))
            conflict = bool(data.get("conflict", is_conflict))
        return {
            "same_fact": same_fact,
            "conflict": conflict,
            "is_conflict": is_conflict,
            "evidence": str(data.get("evidence") or "").strip(),
        }


class OpenAICompatibleEmbeddingProvider:
    """Provider-agnostic OpenAI-compatible embeddings client supporting batching."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        batch_size: int = 32,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be non-empty")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.endpoint = _build_endpoint(base_url, "/embeddings")
        self.api_key = api_key.strip()
        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.timeout = timeout
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []

        def _post_batch(http_client: httpx.Client, batch: list[str]) -> list[list[float]]:
            resp = http_client.post(
                self.endpoint,
                headers=self._headers(),
                json={"model": self.model_name, "input": batch},
                timeout=self.timeout,
            )
            _raise_for_status_with_detail(resp, api_key=self.api_key)
            body = resp.json()
            data = body.get("data")
            if not isinstance(data, list) or len(data) != len(batch):
                raise ValueError(
                    f"Embedding response count mismatch: expected {len(batch)}, got {len(data) if isinstance(data, list) else 'invalid'}"
                )
            ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
            return [[float(v) for v in item["embedding"]] for item in ordered]

        if self._external_client is not None:
            for start in range(0, len(texts), self.batch_size):
                all_vectors.extend(_post_batch(self._external_client, texts[start : start + self.batch_size]))
        else:
            with httpx.Client(timeout=self.timeout) as http_client:
                for start in range(0, len(texts), self.batch_size):
                    all_vectors.extend(_post_batch(http_client, texts[start : start + self.batch_size]))

        return all_vectors


def build_gate_llm_provider(
    config: RosemaryConfig,
    *,
    client: httpx.Client | None = None,
) -> OpenAICompatibleLLMProvider | None:
    """Build OpenAICompatibleLLMProvider for the gate/classification slot (falls back to llm_*)."""
    slot = config.resolve_gate_llm_config()
    if not slot.is_configured:
        return None
    return OpenAICompatibleLLMProvider(
        base_url=slot.base_url,
        api_key=slot.api_key,
        model_name=slot.model,
        timeout=config.recall_hook_gate_timeout_seconds,
        temperature=0.0,
        client=client,
    )


def build_summary_llm_provider(
    config: RosemaryConfig,
    *,
    client: httpx.Client | None = None,
) -> OpenAICompatibleLLMProvider | None:
    """Build OpenAICompatibleLLMProvider for the summary/writing slot (falls back to llm_*)."""
    slot = config.resolve_summary_llm_config()
    if not slot.is_configured:
        return None
    return OpenAICompatibleLLMProvider(
        base_url=slot.base_url,
        api_key=slot.api_key,
        model_name=slot.model,
        client=client,
    )


def build_llm_provider(
    config: RosemaryConfig,
    *,
    slot: Literal["default", "gate", "summary"] = "default",
    client: httpx.Client | None = None,
) -> LLMProvider | None:
    """Build OpenAICompatibleLLMProvider from RosemaryConfig for the given slot if configured, else None."""
    if slot == "gate":
        return build_gate_llm_provider(config, client=client)
    if slot == "summary":
        return build_summary_llm_provider(config, client=client)
    if not config.llm_base_url or not config.llm_model:
        return None
    return OpenAICompatibleLLMProvider(
        base_url=config.llm_base_url,
        api_key=config.llm_api_key,
        model_name=config.llm_model,
        client=client,
    )


def build_embed_provider(config: RosemaryConfig) -> EmbeddingProvider | None:
    """Build OpenAICompatibleEmbeddingProvider from RosemaryConfig if configured, else None."""
    if not config.embed_base_url or not config.embed_model:
        return None
    return OpenAICompatibleEmbeddingProvider(
        base_url=config.embed_base_url,
        api_key=config.embed_api_key,
        model_name=config.embed_model,
    )
