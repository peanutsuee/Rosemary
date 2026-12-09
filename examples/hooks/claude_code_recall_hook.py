#!/usr/bin/env python3
"""Claude Code `UserPromptSubmit` hook for Rosemary automatic memory surfacing (`POST /recall-hook`).

Features:
- Reads JSON payload from stdin (`{"prompt": "..."}`).
- Skips heartbeats, ping/pong, slash commands, system wrappers, and image/media-only messages.
- Maintains a 12-hour local `seen.json` deduplication cache and passes `exclude_entry_ids`.
- Sends `Authorization: Bearer <ROSEMARY_TOKEN>` with a short timeout (~1.5s).
- Strictly fail-open: on ANY error, timeout, missing token, or unreachable server, prints nothing
  and exits with status code 0 so user prompts are never blocked.

Environment variables:
- ROSEMARY_URL: Base URL of Rosemary HTTP server (default: http://127.0.0.1:8000)
- ROSEMARY_TOKEN: Main auth token sent in Authorization: Bearer header (required)
- ROSEMARY_RECALL_MODE: "light" (default) or "dark"
- ROSEMARY_RECALL_LIMIT: Number of memories to surface, 1..3 (default: 2)
- ROSEMARY_RECALL_TIMEOUT: HTTP timeout in seconds (default: 1.5)
- ROSEMARY_EXCLUDE_RECENT_DAYS: Days excluded from surfacing (default: 3)
- ROSEMARY_SEEN_PATH: Path to 12h dedup cache JSON (default: ~/.cache/rosemary/cc_seen.json)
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
from typing import Any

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
    "<local-command-",
    "system:",
    "[heartbeat]",
)

_MEANINGFUL_CHAR_RE = re.compile(r"[\w\u4e00-\u9fff\u3400-\u4dbf]")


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

    # Exact heartbeat / ping messages
    if lowered in _HEARTBEAT_WORDS:
        return True

    # Strip image/media placeholders; if nothing meaningful remains, skip (image-only).
    without_media = _MEDIA_PLACEHOLDER_RE.sub("", stripped).strip()
    if not without_media:
        return True

    # Re-check heartbeat words after stripping punctuation
    cleaned_word = re.sub(r"[\s.!?,。！？，~～]+", "", without_media.lower())
    if not cleaned_word or cleaned_word in _HEARTBEAT_WORDS:
        return True

    # Skip messages with fewer than 2 meaningful word/CJK characters
    if len(_MEANINGFUL_CHAR_RE.findall(without_media)) < 2:
        return True

    return False


class SeenCache:
    """Local 12-hour `seen.json` deduplication store (fail-safe on I/O errors)."""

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


def _default_seen_path() -> Path:
    env_path = os.environ.get("ROSEMARY_SEEN_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "rosemary" / "cc_seen.json"


def fetch_recall_context(
    query: str,
    *,
    base_url: str,
    token: str,
    mode: str = "light",
    limit: int = 2,
    exclude_recent_days: int = 3,
    min_score: float | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    seen_cache: SeenCache | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Call `POST /recall-hook` with short timeout and silent fail-open error handling."""
    if not token or not base_url or should_skip_message(query):
        return None

    exclude_entry_ids = seen_cache.get_exclude_ids(now=now) if seen_cache is not None else []
    body: dict[str, Any] = {
        "query": query,
        "mode": "dark" if mode == "dark" else "light",
        "limit": max(1, min(int(limit), 3)),
        "exclude_recent_days": max(0, int(exclude_recent_days)),
        "exclude_entry_ids": exclude_entry_ids,
    }
    if min_score is not None:
        body["min_score"] = float(min_score)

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
    timeout: float | None = None,
    seen_path: str | Path | None = None,
    seen_ttl_seconds: float | None = None,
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

    resolved_url = (base_url if base_url is not None else os.environ.get("ROSEMARY_URL", "http://127.0.0.1:8000")).strip()
    resolved_token = (token if token is not None else os.environ.get("ROSEMARY_TOKEN", "")).strip()
    resolved_mode = (mode if mode is not None else os.environ.get("ROSEMARY_RECALL_MODE", "light")).strip().lower()
    resolved_limit = limit if limit is not None else int(os.environ.get("ROSEMARY_RECALL_LIMIT", "2"))
    resolved_recent = (
        exclude_recent_days
        if exclude_recent_days is not None
        else int(os.environ.get("ROSEMARY_EXCLUDE_RECENT_DAYS", "3"))
    )
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.environ.get("ROSEMARY_RECALL_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS)))
    )
    resolved_ttl = (
        seen_ttl_seconds
        if seen_ttl_seconds is not None
        else float(os.environ.get("ROSEMARY_SEEN_TTL_HOURS", "12")) * 3600.0
    )
    cache_path = Path(seen_path) if seen_path is not None else _default_seen_path()
    seen_cache = SeenCache(cache_path, ttl_seconds=resolved_ttl)

    data = fetch_recall_context(
        prompt,
        base_url=resolved_url,
        token=resolved_token,
        mode=resolved_mode,
        limit=resolved_limit,
        exclude_recent_days=resolved_recent,
        timeout=resolved_timeout,
        seen_cache=seen_cache,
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
