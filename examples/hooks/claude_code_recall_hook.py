#!/usr/bin/env python3
"""Claude Code `UserPromptSubmit` hook for Rosemary automatic memory surfacing (`POST /recall-hook`).

Features:
- Reads JSON payload from stdin (`{"prompt": "..."}`).
- Skips heartbeats, ping/pong, slash commands, system wrappers, image/media-only messages,
  and exact-sentence pure greetings / pure actions / short emotions (with forced bypass when
  explicit recall keywords like `还记得`/`上次`/`那次`/`之前说过` appear).
- Records recent user utterances isolated strictly by `(chat_id, mode)` and forwards them via
  `recent_turns` (without client-side pre-concatenation into `query`) so the server performs
  short/coreferential query completion and deterministic preference/people matching cleanly.
- Maintains a configurable local `seen.json` deduplication cache (default 12 hours for CC)
  and passes `exclude_entry_ids`.
- Sends `Authorization: Bearer <ROSEMARY_TOKEN>` with an 8.0s timeout (accommodating server-side
  short-query rewrite + companion LLM gate).
- Strictly fail-open: on ANY error, timeout, missing token, or unreachable server, prints nothing
  and exits with status code 0 so user prompts are never blocked.

Environment variables:
- ROSEMARY_URL: Base URL of Rosemary HTTP server (default: http://127.0.0.1:8000)
- ROSEMARY_TOKEN: Main auth token sent in Authorization: Bearer header (required)
- ROSEMARY_RECALL_MODE: "light" (default) or "dark"
- ROSEMARY_RECALL_LIMIT: Number of memories to surface, 1..3 (default: 2)
- ROSEMARY_RECALL_TIMEOUT: HTTP timeout in seconds (default: 8.0)
- ROSEMARY_EXCLUDE_RECENT_DAYS: Days excluded from surfacing (default: 0)
- ROSEMARY_MIN_VECTOR_SIMILARITY: Optional cosine similarity floor override
- ROSEMARY_SEEN_PATH: Path to dedup cache JSON (default: ~/.cache/rosemary/cc_seen.json)
- ROSEMARY_SEEN_TTL_HOURS: Dedup TTL in hours (default: 12)
- ROSEMARY_RECENT_PATH: Path to recent-utterance context cache JSON (default: ~/.cache/rosemary/cc_recent.json)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_SEEN_TTL_SECONDS = 12 * 3600
SHORT_QUERY_CHAR_THRESHOLD = 20
MAX_RECORDED_UTTERANCE_CHARS = 500

_HEARTBEAT_WORDS = frozenset(
    {
        "ping",
        "pong",
        "heartbeat",
        "hb",
        "ok",
        "ack",
        "health",
        "healthcheck",
        "keepalive",
        "在吗",
        "在么",
        "测试",
        "test",
    }
)

_GREETING_EMOTION_WORDS = frozenset(
    {
        "早",
        "早安",
        "早上好",
        "午安",
        "中午好",
        "下午好",
        "晚上好",
        "晚安",
        "安安",
        "hi",
        "hello",
        "hey",
        "morning",
        "goodmorning",
        "goodnight",
        "gn",
        "拜拜",
        "再见",
        "bye",
        "byebye",
        "回来了",
        "我回来了",
        "出门了",
        "到家了",
        "睡了",
        "去睡了",
        "醒了",
        "起床了",
        "抱抱",
        "贴贴",
        "亲亲",
        "摸摸",
        "蹭蹭",
        "拍拍",
        "举高高",
        "rua",
        "mua",
        "么么",
        "么么哒",
        "比心",
        "好累",
        "累了",
        "好困",
        "困了",
        "好饿",
        "饿了",
        "开心",
        "好开心",
        "难过",
        "伤心",
        "气死",
        "呜呜",
        "呜呜呜",
        "哈哈",
        "哈哈哈",
        "哈哈哈哈",
        "呵呵",
        "嘿嘿",
        "嘻嘻",
        "嗯",
        "嗯嗯",
        "嗯呐",
        "哦",
        "哦哦",
        "好的",
        "好滴",
        "好哒",
        "行",
        "行吧",
        "收到",
        "明白",
        "知道了",
        "谢谢",
        "谢谢你",
        "感谢",
        "多谢",
        "辛苦了",
        "不客气",
        "没事",
        "没关系",
        "可以",
        "对",
        "对的",
        "是的",
        "没错",
        "太好了",
        "厉害",
        "牛",
        "赞",
        "棒",
        "666",
        "lol",
        "lmao",
        "haha",
        "hahaha",
        "thanks",
        "thankyou",
        "thx",
        "ty",
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "sure",
        "nice",
        "cool",
        "wow",
        "aww",
    }
)

_RECALL_BYPASS_KEYWORDS: tuple[str, ...] = (
    "还记得",
    "记得吗",
    "记得么",
    "上次",
    "那次",
    "之前说过",
    "之前提过",
    "以前说过",
    "前阵子",
    "那天",
    "那时候",
    "曾经",
    "以前",
    "之前",
)

_MEDIA_PLACEHOLDER_RE = re.compile(
    r"(?:\[\s*(?:image|photo|picture|sticker|voice|audio|video|file|document|attachment|"
    r"图片|照片|表情|贴纸|语音|视频|文件|附件)\s*(?:#?\d+)?\s*\]|"
    r"<\s*(?:image|photo|media|sticker|voice|audio|video)\b[^>]*>)",
    re.IGNORECASE,
)

_SYSTEM_PREFIXES = (
    "[system]",
    "[system:",
    "<system",
    "<command-",
    "<local-command-",
    "system:",
    "[heartbeat]",
)

_MEANINGFUL_CHAR_RE = re.compile(r"[\w\u4e00-\u9fff\u3400-\u4dbf]")
_STRIP_PUNCT_RE = re.compile(r"[\s.!?,。！？，~～…、\-_·♡♥❤💕✨😊🥰😭😂]+")


def has_recall_bypass_keyword(text: str) -> bool:
    """Return True if text contains an explicit memory-recall cue that bypasses greeting filters."""
    return any(kw in text for kw in _RECALL_BYPASS_KEYWORDS)


def is_pure_greeting_or_emotion(text: str | None) -> bool:
    """Return True if text is an exact-sentence pure greeting, action, or short emotion."""
    if not text or not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith("/") or any(lowered.startswith(p) for p in _SYSTEM_PREFIXES):
        return False
    without_media = _MEDIA_PLACEHOLDER_RE.sub("", stripped).strip()
    if not without_media or has_recall_bypass_keyword(without_media):
        return False
    cleaned = _STRIP_PUNCT_RE.sub("", without_media.lower())
    return bool(cleaned) and cleaned in _GREETING_EMOTION_WORDS


def should_skip_message(text: str | None) -> bool:
    """Return True if a prompt should skip automatic memory recall."""
    if not text or not isinstance(text, str):
        return True
    stripped = text.strip()
    if not stripped:
        return True

    lowered = stripped.lower()

    # Slash commands (e.g. /clear, /help, /compact)
    if lowered.startswith("/"):
        return True

    # System / wrapper / heartbeat prefixes
    for prefix in _SYSTEM_PREFIXES:
        if lowered.startswith(prefix):
            return True

    # Strip image/media placeholders; if nothing meaningful remains, skip (image-only).
    without_media = _MEDIA_PLACEHOLDER_RE.sub("", stripped).strip()
    if not without_media:
        return True

    # Explicit recall keywords always bypass greeting / short-utterance filters.
    if has_recall_bypass_keyword(without_media):
        return False

    # Exact heartbeat / greeting / pure-action / short-emotion sentence match
    cleaned_word = _STRIP_PUNCT_RE.sub("", without_media.lower())
    if not cleaned_word or cleaned_word in _HEARTBEAT_WORDS or cleaned_word in _GREETING_EMOTION_WORDS:
        return True

    # Skip messages with fewer than 2 meaningful word/CJK characters
    if len(_MEANINGFUL_CHAR_RE.findall(without_media)) < 2:
        return True

    return False


class SeenCache:
    """Local `seen.json` deduplication store (default 12h for CC; fail-safe on I/O errors)."""

    def __init__(
        self,
        path: str | Path,
        *,
        ttl_seconds: float = DEFAULT_SEEN_TTL_SECONDS,
    ) -> None:
        self.path = Path(path)
        self.ttl_seconds = float(ttl_seconds)

    def load_active(self, *, now: float | None = None) -> dict[str, float]:
        """Load unexpired `{entry_id: timestamp}` entries from disk."""
        ts_now = time.time() if now is None else float(now)
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}

        cutoff = ts_now - self.ttl_seconds
        active: dict[str, float] = {}
        for key, val in data.items():
            if not isinstance(key, str) or not key.strip():
                continue
            try:
                seen_at = float(val)
            except (TypeError, ValueError):
                continue
            if seen_at > cutoff and seen_at <= ts_now + 60.0:
                active[key] = seen_at
        return active

    def get_exclude_ids(self, *, now: float | None = None) -> list[str]:
        """Return currently unexpired entry IDs to exclude."""
        return sorted(self.load_active(now=now).keys())

    def record_seen(self, entry_ids: list[str], *, now: float | None = None) -> None:
        """Merge newly surfaced entry IDs and persist pruned map atomically."""
        ts_now = time.time() if now is None else float(now)
        active = self.load_active(now=ts_now)
        for eid in entry_ids:
            if isinstance(eid, str) and eid.strip():
                active[eid.strip()] = ts_now
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(active, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)
        except Exception:
            return


class RecentUtteranceCache:
    """Recent user utterance buffer strictly isolated by `(chat_id, mode)` for server `recent_turns`."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_items: int = 2,
        max_chars: int = MAX_RECORDED_UTTERANCE_CHARS,
    ) -> None:
        self.path = Path(path)
        self.max_items = max(1, int(max_items))
        self.max_chars = max(1, int(max_chars))

    @staticmethod
    def _scope_key(chat_id: str | int | None, mode: str) -> str:
        chat_part = str(chat_id) if chat_id is not None and str(chat_id).strip() else "default"
        mode_part = "dark" if mode == "dark" else "light"
        return f"{chat_part}:{mode_part}"

    def _read_all(self) -> dict[str, list[str]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        cleaned: dict[str, list[str]] = {}
        for k, v in data.items():
            if isinstance(k, str) and isinstance(v, list):
                cleaned[k] = [str(item).strip() for item in v if isinstance(item, str) and item.strip()]
        return cleaned

    def _write_all(self, data: dict[str, list[str]]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(data, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)
        except Exception:
            return

    def get_recent(
        self,
        *,
        chat_id: str | int | None = None,
        mode: str = "light",
    ) -> list[str]:
        """Return latest stored utterances isolated strictly by `(chat_id, mode)`."""
        scope = self._scope_key(chat_id, mode)
        return list(self._read_all().get(scope, []))[-self.max_items :]

    def record(
        self,
        utterance: str,
        *,
        chat_id: str | int | None = None,
        mode: str = "light",
    ) -> str:
        """Record a trimmed utterance into `(chat_id, mode)` history without concatenating prior turns.

        Skips empty messages, pure greetings/emotions, and overly long dumps; always returns the raw
        trimmed utterance unchanged.
        """
        trimmed = utterance.strip()
        if not trimmed:
            return ""
        if len(trimmed) > self.max_chars or is_pure_greeting_or_emotion(trimmed):
            return trimmed

        scope = self._scope_key(chat_id, mode)
        store = self._read_all()
        history = list(store.get(scope, []))
        if not history or history[-1] != trimmed:
            history.append(trimmed)
        store[scope] = history[-self.max_items :]
        self._write_all(store)
        return trimmed

    def build_query_and_record(
        self,
        utterance: str,
        *,
        chat_id: str | int | None = None,
        mode: str = "light",
    ) -> str:
        """Legacy helper: for <20 char utterances, prepend latest 1-2 prior utterances from `(chat_id, mode)`."""
        trimmed = utterance.strip()
        if not trimmed:
            return ""
        scope = self._scope_key(chat_id, mode)
        store = self._read_all()
        history = list(store.get(scope, []))

        effective_query = trimmed
        if len(trimmed) < SHORT_QUERY_CHAR_THRESHOLD and history:
            prior = [item for item in history[-self.max_items :] if item != trimmed]
            if prior:
                effective_query = " ".join([*prior, trimmed])

        if not history or history[-1] != trimmed:
            history.append(trimmed)
        store[scope] = history[-self.max_items :]
        self._write_all(store)
        return effective_query


def _default_seen_path() -> Path:
    env_path = os.environ.get("ROSEMARY_SEEN_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "rosemary" / "cc_seen.json"


def _resolve_recent_path(seen_path: str | Path | None, recent_path: str | Path | None) -> Path:
    if recent_path is not None:
        return Path(recent_path)
    if seen_path is not None:
        sp = Path(seen_path)
        return sp.with_name(f"{sp.stem}_recent.json")
    env_path = os.environ.get("ROSEMARY_RECENT_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "rosemary" / "cc_recent.json"


def _parse_optional_float_env(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def fetch_recall_context(
    query: str,
    *,
    base_url: str,
    token: str,
    mode: str = "light",
    limit: int = 2,
    exclude_recent_days: int = 0,
    min_score: float | None = None,
    min_vector_similarity: float | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    seen_cache: SeenCache | None = None,
    recent_cache: RecentUtteranceCache | None = None,
    chat_id: str | int | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Call `POST /recall-hook` with fail-open error handling and server-side `recent_turns`."""
    if not token or not base_url or should_skip_message(query):
        return None

    effective_mode = "dark" if mode == "dark" else "light"
    trimmed_query = query.strip()
    prior_turns = (
        recent_cache.get_recent(chat_id=chat_id, mode=effective_mode)
        if recent_cache is not None
        else []
    )
    if recent_cache is not None:
        recent_cache.record(trimmed_query, chat_id=chat_id, mode=effective_mode)
    exclude_entry_ids = seen_cache.get_exclude_ids(now=now) if seen_cache is not None else []
    body: dict[str, Any] = {
        "query": trimmed_query,
        "mode": effective_mode,
        "limit": max(1, min(int(limit), 3)),
        "exclude_recent_days": max(0, int(exclude_recent_days)),
        "exclude_entry_ids": exclude_entry_ids,
    }
    if prior_turns:
        body["recent_turns"] = prior_turns
    if min_score is not None:
        body["min_score"] = float(min_score)
    if min_vector_similarity is not None:
        body["min_vector_similarity"] = float(min_vector_similarity)

    endpoint = f"{base_url.rstrip('/')}/recall-hook"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            raw_resp = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw_resp)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    except Exception:
        return None

    if not isinstance(parsed, dict):
        return None

    results = parsed.get("results")
    if seen_cache is not None and isinstance(results, list) and results:
        new_ids = [
            str(item["entry_id"])
            for item in results
            if isinstance(item, dict) and item.get("entry_id")
        ]
        if new_ids:
            seen_cache.record_seen(new_ids, now=now)

    return parsed


def handle_hook_payload(
    payload: dict[str, Any],
    *,
    base_url: str | None = None,
    token: str | None = None,
    mode: str | None = None,
    limit: int | None = None,
    exclude_recent_days: int | None = None,
    min_vector_similarity: float | None = None,
    timeout: float | None = None,
    seen_path: str | Path | None = None,
    seen_ttl_seconds: float | None = None,
    recent_path: str | Path | None = None,
    chat_id: str | int | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Process a Claude Code `UserPromptSubmit` hook JSON payload; return output dict or None."""
    prompt = (
        payload.get("prompt")
        or payload.get("user_prompt")
        or payload.get("message")
        or payload.get("text")
        or ""
    )
    if not isinstance(prompt, str) or should_skip_message(prompt):
        return None

    resolved_chat_id = (
        chat_id
        if chat_id is not None
        else (payload.get("chat_id") or payload.get("session_id") or payload.get("conversation_id"))
    )
    resolved_url = (base_url if base_url is not None else os.environ.get("ROSEMARY_URL", "http://127.0.0.1:8000")).strip()
    resolved_token = (token if token is not None else os.environ.get("ROSEMARY_TOKEN", "")).strip()
    resolved_mode = (mode if mode is not None else os.environ.get("ROSEMARY_RECALL_MODE", "light")).strip().lower()
    resolved_limit = limit if limit is not None else int(os.environ.get("ROSEMARY_RECALL_LIMIT", "2"))
    resolved_recent = (
        exclude_recent_days
        if exclude_recent_days is not None
        else int(os.environ.get("ROSEMARY_EXCLUDE_RECENT_DAYS", "0"))
    )
    resolved_min_sim = (
        min_vector_similarity
        if min_vector_similarity is not None
        else _parse_optional_float_env("ROSEMARY_MIN_VECTOR_SIMILARITY")
    )
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.environ.get("ROSEMARY_RECALL_TIMEOUT", "8.0"))
    )
    resolved_ttl = (
        seen_ttl_seconds
        if seen_ttl_seconds is not None
        else float(os.environ.get("ROSEMARY_SEEN_TTL_HOURS", "12")) * 3600.0
    )
    cache_path = Path(seen_path) if seen_path is not None else _default_seen_path()
    seen_cache = SeenCache(cache_path, ttl_seconds=resolved_ttl)
    recent_cache = RecentUtteranceCache(_resolve_recent_path(seen_path, recent_path))

    data = fetch_recall_context(
        prompt,
        base_url=resolved_url,
        token=resolved_token,
        mode=resolved_mode,
        limit=resolved_limit,
        exclude_recent_days=resolved_recent,
        min_vector_similarity=resolved_min_sim,
        timeout=resolved_timeout,
        seen_cache=seen_cache,
        recent_cache=recent_cache,
        chat_id=resolved_chat_id,
        now=now,
    )
    if not data:
        return None

    context_text = str(data.get("context_text") or "").strip()
    if not context_text:
        return None

    return {
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": context_text,
        }
    }


def main() -> int:
    """CLI entrypoint for Claude Code `UserPromptSubmit`; always exits 0 (fail-open)."""
    try:
        raw = sys.stdin.read()
        if not raw or not raw.strip():
            return 0
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return 0
        output = handle_hook_payload(payload)
        if output is not None:
            sys.stdout.write(json.dumps(output, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    except Exception:
        # Strict fail-open: never block user prompts on any hook error.
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
