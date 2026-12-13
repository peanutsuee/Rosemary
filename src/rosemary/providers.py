"""Provider-agnostic OpenAI-compatible LLM & Embedding providers plus local rule fallback."""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

from rosemary.config import RosemaryConfig

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_HAS_SUMPROD = hasattr(math, "sumprod")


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


def _one_sentence(text: str, max_chars: int = 120) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    first = parts[0] if parts else cleaned
    return _truncate_clean(first, max_chars)


def _merge_key_points(existing: Sequence[str], keep_longer_items: Sequence[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for raw in [*keep_longer_items, *existing]:
        if not isinstance(raw, str):
            continue
        point = _one_sentence(raw)
        if point and point not in seen:
            seen.add(point)
            merged.append(point)
    return merged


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
        coarse_raw = f"{anchor_prefix}{_one_sentence(body, 140)}".strip() if anchor_prefix else body

        return {
            "fine_text": _truncate_clean(fine_raw, 500),
            "coarse_text": _truncate_clean(coarse_raw, 180),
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
            "fine_text": _truncate_clean(fine_raw, 500),
            "coarse_text": _truncate_clean(coarse_raw, 180),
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
            "coarse_text": _truncate_clean(coarse_raw, 500),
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
            return {"is_conflict": False, "evidence": ""}

        # 1. Residence change: e.g., "住在杭州" vs "搬到上海" / "住在上海"
        old_res = _CONFLICT_RESIDENCE_RE.search(old_clean)
        new_res = _CONFLICT_RESIDENCE_RE.search(new_clean)
        if old_res and new_res:
            old_place = old_res.group(1)
            new_place = new_res.group(1)
            if old_place != new_place and old_place not in new_place and new_place not in old_place:
                return {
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
                    "is_conflict": True,
                    "evidence": f"新记忆出现状态变更/否定标记「{matched_marker}」，与旧记忆共享主题「{sample}」",
                }

        return {"is_conflict": False, "evidence": ""}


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

    def _chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._external_client is not None:
            resp = self._external_client.post(
                self.endpoint,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
        else:
            with httpx.Client(timeout=self.timeout) as http_client:
                resp = http_client.post(
                    self.endpoint,
                    headers=self._headers(),
                    json=payload,
                )
        resp.raise_for_status()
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

    def split_segment(self, content: str, *, context_hint: str = "") -> list[str]:
        system_prompt = (
            "你是 Rosemary 记忆库的只读派生切片器。请按完整事件/场景切分给定文本，"
            "每段尽量保持在约 300–800 字的完整一幕，保留场景温度、情绪脉络、物件/环境线索与主观感受，"
            "避免把连贯对话或同一场景切得过碎；若原文较短且属于同一场景可直接保持一整段。"
            "同时补全必要的主语与上下文，严禁修改或评判密级。"
            '只输出 JSON：{"parts": ["片段1", "片段2"]}。'
        )
        user_prompt = json.dumps(
            {"context_hint": context_hint, "content": content},
            ensure_ascii=False,
        )
        data = self._chat_json(system_prompt, user_prompt)
        raw_parts = data.get("parts")
        if not isinstance(raw_parts, list):
            raise ValueError("LLM split_segment JSON missing 'parts' list")
        parts = [str(p).strip() for p in raw_parts if isinstance(p, str) and p.strip()]
        return parts or [content.strip()]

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
            "请根据单日日记生成细日摘要（fine_text，<=500字）、粗日摘要（coarse_text，<=180字）"
            "和关键锚点清单（key_points，每条<=1句，必须完整保住所有 keep_longer_items 核心信息）。"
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
            "你是 Rosemary 超长单日摘要的 Map 阶段生成器。请提炼当前分段的细摘要、粗摘要与 key_points，"
            "必须完整保留所有 keep_longer_items。"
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
            "你是 Rosemary 超长单日摘要的 Reduce 阶段合并器。请合并各分段摘要为最终单日摘要："
            "fine_text（<=500字）、coarse_text（<=180字）、key_points（每条<=1句，必保所有 keep_longer_items）。"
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
            "你是 Rosemary 自然周摘要生成器。严格只基于输入的每日已封账粗摘要与 key_points 浓缩本周："
            "输出 coarse_text（<=500字）和 key_points（每条<=1句，必须保留全部 keep_longer_items）。"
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
            "你是 Rosemary 记忆库的事实冲突检测器（只读派生，严禁改变密级）。"
            "请判断新记忆是否在客观事实、偏好、习惯或状态上明确推翻/矛盾于旧记忆；"
            "忽略玩笑、调侃、角色扮演与互补性补充细节，只有在明确矛盾或新状态取代旧状态时才判为冲突。"
            '只输出 JSON：{"is_conflict": true/false, "evidence": "简短中文依据"}。'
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
        return {
            "is_conflict": bool(data.get("is_conflict", False)),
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
            resp.raise_for_status()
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


def build_llm_provider(config: RosemaryConfig) -> LLMProvider | None:
    """Build OpenAICompatibleLLMProvider from RosemaryConfig if configured, else None."""
    if not config.llm_base_url or not config.llm_model:
        return None
    return OpenAICompatibleLLMProvider(
        base_url=config.llm_base_url,
        api_key=config.llm_api_key,
        model_name=config.llm_model,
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
