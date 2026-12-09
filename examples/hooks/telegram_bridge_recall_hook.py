#!/usr/bin/env python3
"""Telegram bridge helper for Rosemary automatic memory surfacing (`POST /recall-hook`).

Features:
- Skips heartbeats, ping/pong, slash commands (`/start`, `/help`, etc.), system messages,
  and image/photo/sticker/voice-only messages without meaningful text captions.
- Supports explicit light/dark mode switch (`mode="light"` default or `"dark"`).
- Maintains a 12-hour local `seen.json` deduplication cache (supports per-chat namespacing)
  and passes `exclude_entry_ids` to `POST /recall-hook`.
- Sends `Authorization: Bearer <ROSEMARY_TOKEN>` with short timeout (~1.5s).
- Strictly fail-open: on ANY error, timeout, or unreachable server, returns empty context /
  untouched user message so Telegram message forwarding is never blocked.

Environment variables:
- ROSEMARY_URL: Base URL of Rosemary HTTP server (default: http://127.0.0.1:8000)
- ROSEMARY_TOKEN: Main auth token sent in Authorization: Bearer header
- ROSEMARY_RECALL_MODE: "light" (default) or "dark"
- ROSEMARY_RECALL_LIMIT: Number of memories to surface, 1..3 (default: 2)
- ROSEMARY_RECALL_TIMEOUT: HTTP timeout in seconds (default: 1.5)
- ROSEMARY_EXCLUDE_RECENT_DAYS: Days excluded from surfacing (default: 3)
- ROSEMARY_SEEN_PATH: Path to 12h dedup cache JSON (default: ~/.cache/rosemary/tg_seen.json)
- ROSEMARY_SEEN_TTL_HOURS: Dedup TTL in hours (default: 12)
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
from typing import Any, Literal

DEFAULT_TIMEOUT_SECONDS = 1.5
DEFAULT_SEEN_TTL_SECONDS = 12 * 3600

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
    "system:",
    "[heartbeat]",
)

_MEANINGFUL_CHAR_RE = re.compile(r"[\w\u4e00-\u9fff\u3400-\u4dbf]")


def extract_telegram_text(update_or_text: str | dict[str, Any] | None) -> str:
    """Extract user text/caption from a raw Telegram message dict or plain string.

    Returns empty string for media-only messages (photo/sticker/voice/video) with no caption.
    """
    if update_or_text is None:
        return ""
    if isinstance(update_or_text, str):
        return update_or_text
    if not isinstance(update_or_text, dict):
        return ""

    msg = update_or_text.get("message") if isinstance(update_or_text.get("message"), dict) else update_or_text
    if not isinstance(msg, dict):
        return ""

    # Ignore bot/system service updates (new_chat_members, pinned_message, etc.)
    if msg.get("is_system") or (isinstance(msg.get("from"), dict) and msg["from"].get("is_bot")):
        return ""

    text = msg.get("text")
    if isinstance(text, str) and text.strip():
        return text

    caption = msg.get("caption")
    if isinstance(caption, str) and caption.strip():
        return caption

    # Photo/sticker/voice/video/document without caption -> empty (will be skipped)
    return ""


def should_skip_telegram_message(update_or_text: str | dict[str, Any] | None) -> bool:
    """Return True if a Telegram message should skip automatic memory recall."""
    text = extract_telegram_text(update_or_text)
    if not text:
        return True
    stripped = text.strip()
    if not stripped:
        return True

    lowered = stripped.lower()

    # Telegram slash commands (/start, /help, /mode, /dark, etc.)
    if lowered.startswith("/"):
        return True

    for prefix in _SYSTEM_PREFIXES:
        if lowered.startswith(prefix):
            return True

    if lowered in _HEARTBEAT_WORDS:
        return True

    without_media = _MEDIA_PLACEHOLDER_RE.sub("", stripped).strip()
    if not without_media:
        return True

    cleaned_word = re.sub(r"[\s.!?,。！？，~～]+", "", without_media.lower())
    if not cleaned_word or cleaned_word in _HEARTBEAT_WORDS:
        return True

    if len(_MEANINGFUL_CHAR_RE.findall(without_media)) < 2:
        return True

    return False


class TelegramSeenCache:
    """12-hour `seen.json` deduplication cache supporting optional per-chat scoping."""

    def __init__(
        self,
        path: str | Path,
        *,
        ttl_seconds: float = DEFAULT_SEEN_TTL_SECONDS,
    ) -> None:
        self.path = Path(path)
        self.ttl_seconds = float(ttl_seconds)

    def _read_raw(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _prune_map(self, mapping: dict[str, Any], ts_now: float) -> dict[str, float]:
        cutoff = ts_now - self.ttl_seconds
        active: dict[str, float] = {}
        for key, val in mapping.items():
            if not isinstance(key, str) or not key.strip():
                continue
            try:
                seen_at = float(val)
            except (TypeError, ValueError):
                continue
            if seen_at > cutoff and seen_at <= ts_now + 60.0:
                active[key] = seen_at
        return active

    def get_exclude_ids(
        self,
        *,
        chat_id: str | int | None = None,
        now: float | None = None,
    ) -> list[str]:
        """Return unexpired seen entry IDs for `chat_id` (or default scope)."""
        ts_now = time.time() if now is None else float(now)
        scope_key = str(chat_id) if chat_id is not None else "default"
        raw = self._read_raw()
        scoped = raw.get(scope_key)
        if not isinstance(scoped, dict):
            return []
        return sorted(self._prune_map(scoped, ts_now).keys())

    def record_seen(
        self,
        entry_ids: list[str],
        *,
        chat_id: str | int | None = None,
        now: float | None = None,
    ) -> None:
        """Record newly surfaced entry IDs under `chat_id` and persist pruned JSON."""
        ts_now = time.time() if now is None else float(now)
        scope_key = str(chat_id) if chat_id is not None else "default"
        raw = self._read_raw()

        pruned_all: dict[str, dict[str, float]] = {}
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, dict):
                cleaned = self._prune_map(v, ts_now)
                if cleaned:
                    pruned_all[k] = cleaned

        bucket = pruned_all.setdefault(scope_key, {})
        for eid in entry_ids:
            if isinstance(eid, str) and eid.strip():
                bucket[eid.strip()] = ts_now

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(pruned_all, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)
        except Exception:
            return


def _default_seen_path() -> Path:
    env_path = os.environ.get("ROSEMARY_SEEN_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "rosemary" / "tg_seen.json"


def recall_for_telegram_message(
    update_or_text: str | dict[str, Any] | None,
    *,
    mode: Literal["light", "dark"] | None = None,
    chat_id: str | int | None = None,
    base_url: str | None = None,
    token: str | None = None,
    limit: int | None = None,
    exclude_recent_days: int | None = None,
    min_score: float | None = None,
    timeout: float | None = None,
    seen_path: str | Path | None = None,
    seen_ttl_seconds: float | None = None,
    now: float | None = None,
) -> str:
    """Fetch background recall context for a Telegram message; returns `""` on skip/error."""
    if should_skip_telegram_message(update_or_text):
        return ""

    query = extract_telegram_text(update_or_text).strip()
    if chat_id is None and isinstance(update_or_text, dict):
        msg = update_or_text.get("message") if isinstance(update_or_text.get("message"), dict) else update_or_text
        if isinstance(msg, dict) and isinstance(msg.get("chat"), dict):
            chat_id = msg["chat"].get("id")

    resolved_url = (base_url if base_url is not None else os.environ.get("ROSEMARY_URL", "http://127.0.0.1:8000")).strip()
    resolved_token = (token if token is not None else os.environ.get("ROSEMARY_TOKEN", "")).strip()
    if not resolved_url or not resolved_token:
        return ""

    resolved_mode = (mode if mode is not None else os.environ.get("ROSEMARY_RECALL_MODE", "light")).strip().lower()
    effective_mode: Literal["light", "dark"] = "dark" if resolved_mode == "dark" else "light"
    resolved_limit = max(1, min(int(limit if limit is not None else os.environ.get("ROSEMARY_RECALL_LIMIT", "2")), 3))
    resolved_recent = max(
        0,
        int(
            exclude_recent_days
            if exclude_recent_days is not None
            else os.environ.get("ROSEMARY_EXCLUDE_RECENT_DAYS", "3")
        ),
    )
    resolved_timeout = float(
        timeout
        if timeout is not None
        else os.environ.get("ROSEMARY_RECALL_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS))
    )
    resolved_ttl = float(
        seen_ttl_seconds
        if seen_ttl_seconds is not None
        else float(os.environ.get("ROSEMARY_SEEN_TTL_HOURS", "12")) * 3600.0
    )

    cache = TelegramSeenCache(
        Path(seen_path) if seen_path is not None else _default_seen_path(),
        ttl_seconds=resolved_ttl,
    )
    exclude_ids = cache.get_exclude_ids(chat_id=chat_id, now=now)

    payload: dict[str, Any] = {
        "query": query,
        "mode": effective_mode,
        "limit": resolved_limit,
        "exclude_recent_days": resolved_recent,
        "exclude_entry_ids": exclude_ids,
    }
    if min_score is not None:
        payload["min_score"] = float(min_score)

    endpoint = f"{resolved_url.rstrip('/')}/recall-hook"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {resolved_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=resolved_timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return ""
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return ""
    except Exception:
        return ""

    if not isinstance(data, dict):
        return ""

    results = data.get("results")
    if isinstance(results, list) and results:
        hit_ids = [
            str(item["entry_id"])
            for item in results
            if isinstance(item, dict) and item.get("entry_id")
        ]
        if hit_ids:
            cache.record_seen(hit_ids, chat_id=chat_id, now=now)

    return str(data.get("context_text") or "").strip()


def build_augmented_prompt(
    user_text: str,
    *,
    mode: Literal["light", "dark"] = "light",
    chat_id: str | int | None = None,
    base_url: str | None = None,
    token: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    seen_path: str | Path | None = None,
    now: float | None = None,
) -> str:
    """Return user prompt with optional recalled memory context prepended; silent fail-open."""
    context = recall_for_telegram_message(
        user_text,
        mode=mode,
        chat_id=chat_id,
        base_url=base_url,
        token=token,
        timeout=timeout,
        seen_path=seen_path,
        now=now,
    )
    if not context:
        return user_text
    return f"<rosemary_recall>\n{context}\n</rosemary_recall>\n\n{user_text}"


def main() -> int:
    """Optional stdin CLI helper for shell-based Telegram bridges; always exits 0 (fail-open)."""
    try:
        raw = sys.stdin.read()
        if not raw or not raw.strip():
            return 0
        payload = json.loads(raw)
        mode_override = payload.get("mode") if isinstance(payload, dict) else None
        chat_id = payload.get("chat_id") if isinstance(payload, dict) else None
        context = recall_for_telegram_message(payload, mode=mode_override, chat_id=chat_id)
        if context:
            sys.stdout.write(json.dumps({"context_text": context}, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    except Exception:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
