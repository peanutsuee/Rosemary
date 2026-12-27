"""Multi-token constant-time authentication, backup endpoint isolation, rate limiting, and mandatory log redaction."""

from __future__ import annotations

import hmac
import ipaddress
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any
from urllib.parse import unquote

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rosemary.config import RosemaryConfig

MIN_BACKUP_TOKEN_BYTES = 32

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "backup_token",
    }
)

_QUERY_SECRET_RE = re.compile(
    r"([?&])(token|access_token|api_key|apikey|auth_token|backup_token)=([^&\s\"'<>]*)",
    re.IGNORECASE,
)
_BEARER_SECRET_RE = re.compile(
    r"\b(Bearer\s+)([^\s,\"';]+)",
    re.IGNORECASE,
)


def constant_time_equals(a: str, b: str) -> bool:
    """Constant-time UTF-8 string comparison using `hmac.compare_digest`."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def constant_time_token_match(candidate: str | None, valid_tokens: Sequence[str]) -> bool:
    """Verify `candidate` against a list of valid tokens without short-circuit timing leaks."""
    if not candidate or not valid_tokens:
        return False
    cand_bytes = candidate.encode("utf-8")
    matched = False
    for token in valid_tokens:
        if not token:
            continue
        if hmac.compare_digest(cand_bytes, token.encode("utf-8")):
            matched = True
    return matched


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Extract token from an `Authorization: Bearer <token>` header, or return None."""
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token if token else None


def verify_main_credentials(
    *,
    authorization_header: str | None,
    query_token: str | None,
    config: RosemaryConfig,
) -> bool:
    """Verify main endpoint credentials.

    Prefers `Authorization: Bearer <token>` when an Authorization header is present,
    falling back to `?token=<token>` query parameter when no Authorization header is sent.
    Supports multiple tokens in `config.auth_tokens` via constant-time comparison.
    """
    if not config.auth_tokens:
        return False

    if authorization_header is not None and authorization_header.strip():
        bearer = extract_bearer_token(authorization_header)
        return constant_time_token_match(bearer, config.auth_tokens)

    if query_token is not None and query_token.strip():
        return constant_time_token_match(query_token.strip(), config.auth_tokens)

    return False


def is_backup_endpoint_configured(config: RosemaryConfig) -> bool:
    """Return True ONLY when backup endpoint is explicitly enabled with a >=32B isolated token."""
    if not config.backup_endpoint_enabled:
        return False
    token = config.backup_token
    if not token or len(token.encode("utf-8")) < MIN_BACKUP_TOKEN_BYTES:
        return False
    if constant_time_token_match(token, config.auth_tokens):
        return False
    return True


def verify_backup_token(authorization_header: str | None, config: RosemaryConfig) -> bool:
    """Verify `Authorization: Bearer <backup_token>` in constant time."""
    if not is_backup_endpoint_configured(config):
        return False
    bearer = extract_bearer_token(authorization_header)
    if not bearer:
        return False
    return constant_time_equals(bearer, config.backup_token)


class AuthFailureRateLimiter:
    """Per-client sliding-window auth failure rate limiter (thread-safe)."""

    def __init__(
        self,
        *,
        max_failures: int = 5,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_failures < 1:
            raise ValueError("max_failures must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_failures = max_failures
        self.window_seconds = float(window_seconds)
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def _prune(self, dq: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def is_limited(self, client_key: str) -> tuple[bool, int]:
        """Return (is_limited, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            dq = self._failures.get(client_key)
            if not dq:
                return False, 0
            self._prune(dq, now)
            if not dq:
                self._failures.pop(client_key, None)
                return False, 0
            if len(dq) >= self.max_failures:
                retry_after = max(1, math.ceil((dq[0] + self.window_seconds) - now))
                return True, retry_after
            return False, 0

    def record_failure(self, client_key: str) -> int:
        """Record an authentication failure and return current failures in the active window."""
        now = self._clock()
        with self._lock:
            dq = self._failures.setdefault(client_key, deque())
            self._prune(dq, now)
            dq.append(now)
            return len(dq)

    def reset(self, client_key: str | None = None) -> None:
        """Reset failure tracking for one client or all clients."""
        with self._lock:
            if client_key is None:
                self._failures.clear()
            else:
                self._failures.pop(client_key, None)


def redact_query_string(query_string: str) -> str:
    """Redact sensitive query parameter values (`token`, `access_token`, `api_key`, etc.) to `***`."""
    if not query_string:
        return ""
    leading_q = query_string.startswith("?")
    body = query_string[1:] if leading_q else query_string
    if not body:
        return "?" if leading_q else ""

    redacted_parts: list[str] = []
    for part in body.split("&"):
        if "=" in part:
            raw_key, _raw_val = part.split("=", 1)
            decoded_key = unquote(raw_key).strip().lower()
            if decoded_key in _SENSITIVE_QUERY_KEYS:
                redacted_parts.append(f"{raw_key}=***")
            else:
                redacted_parts.append(part)
        else:
            redacted_parts.append(part)
    rebuilt = "&".join(redacted_parts)
    return f"?{rebuilt}" if leading_q else rebuilt


def redact_text(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Redact query tokens, Bearer credentials, and any explicitly provided secret strings."""
    if not text:
        return text
    result = _QUERY_SECRET_RE.sub(r"\1\2=***", text)
    result = _BEARER_SECRET_RE.sub(r"\1***", result)
    secrets = sorted({s for s in extra_secrets if s}, key=len, reverse=True)
    for secret in secrets:
        if secret in result:
            result = result.replace(secret, "***")
    return result


class TokenRedactionFilter(logging.Filter):
    """Logging filter that redacts tokens and Bearer secrets from all emitted LogRecords."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._extra_secrets: tuple[str, ...] = tuple(
            sorted({s for s in extra_secrets if s}, key=len, reverse=True)
        )

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) > 0
        ):
            record.args = tuple(
                redact_text(arg, extra_secrets=self._extra_secrets)
                if isinstance(arg, str)
                else arg
                for arg in record.args
            )
            if isinstance(record.msg, str):
                record.msg = redact_text(record.msg, extra_secrets=self._extra_secrets)
            return True

        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_text(rendered, extra_secrets=self._extra_secrets)
        record.args = ()
        return True


def install_log_redaction_filter(
    logger_names: Sequence[str] = ("uvicorn.access", "uvicorn.error", "rosemary.access"),
    *,
    extra_secrets: Iterable[str] = (),
) -> TokenRedactionFilter:
    """Attach a `TokenRedactionFilter` to standard server access/error loggers."""
    filt = TokenRedactionFilter(extra_secrets=extra_secrets)
    for name in logger_names:
        target_logger = logging.getLogger(name)
        target_logger.addFilter(filt)
    return filt


def _is_trusted_proxy(client_ip: str, trusted_proxies: Sequence[str]) -> bool:
    """Return True if `client_ip` matches any configured trusted proxy IP, CIDR, or `*`."""
    cleaned_ip = client_ip.strip()
    if not cleaned_ip or not trusted_proxies:
        return False

    parsed_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        parsed_ip = ipaddress.ip_address(cleaned_ip)
    except ValueError:
        parsed_ip = None

    for raw_entry in trusted_proxies:
        entry = str(raw_entry).strip()
        if not entry:
            continue
        if entry == "*" or entry.lower() == cleaned_ip.lower():
            return True
        if parsed_ip is not None:
            try:
                network = ipaddress.ip_network(entry, strict=False)
            except ValueError:
                continue
            if parsed_ip.version == network.version and parsed_ip in network:
                return True
    return False


def get_client_ip_from_scope(
    scope: Scope,
    *,
    trusted_proxies: Sequence[str] | None = None,
) -> str:
    """Determine client IP string from ASGI scope.

    Always prefers the direct connecting peer IP (`scope['client']`).
    Only consults `X-Forwarded-For` when `trusted_proxies` is explicitly configured
    and the direct peer IP matches a trusted proxy entry.
    """
    client = scope.get("client")
    direct_ip = str(client[0]).strip() if (client and len(client) >= 1 and client[0]) else ""

    proxies = tuple(str(p).strip() for p in (trusted_proxies or ()) if str(p).strip())
    if proxies and direct_ip and _is_trusted_proxy(direct_ip, proxies):
        headers = scope.get("headers") or ()
        xff_hops: list[str] = []
        for raw_k, raw_v in headers:
            if raw_k.lower() == b"x-forwarded-for":
                decoded = raw_v.decode("latin-1", errors="ignore")
                for hop in decoded.split(","):
                    cleaned_hop = hop.strip()
                    if cleaned_hop:
                        xff_hops.append(cleaned_hop)
        if xff_hops:
            if "*" in proxies:
                return xff_hops[0]
            # Walk right-to-left skipping trusted proxies to resist client-spoofed leftmost entries.
            for hop in reversed(xff_hops):
                if not _is_trusted_proxy(hop, proxies):
                    return hop
            return xff_hops[0]

    return direct_ip if direct_ip else "unknown"


class AccessLogRedactionMiddleware:
    """Pure ASGI middleware logging every HTTP request with all secrets redacted to `***`."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        logger: logging.Logger | None = None,
        extra_secrets: Iterable[str] = (),
        trusted_proxies: Sequence[str] = (),
    ) -> None:
        self.app = app
        self.logger = logger if logger is not None else logging.getLogger("rosemary.access")
        self._extra_secrets: tuple[str, ...] = tuple(
            sorted({s for s in extra_secrets if s}, key=len, reverse=True)
        )
        self._trusted_proxies: tuple[str, ...] = tuple(
            str(p).strip() for p in trusted_proxies if str(p).strip()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_time = time.monotonic()
        method = scope.get("method", "GET")
        path = scope.get("path", "/")
        raw_query = (scope.get("query_string") or b"").decode("latin-1", errors="replace")
        safe_query = redact_query_string(raw_query)
        target = f"{path}?{safe_query}" if safe_query else path
        client_ip = get_client_ip_from_scope(scope, trusted_proxies=self._trusted_proxies)

        auth_summary = ""
        for raw_k, raw_v in scope.get("headers") or ():
            if raw_k.lower() == b"authorization":
                raw_auth = raw_v.decode("latin-1", errors="replace")
                if raw_auth.strip().lower().startswith("bearer "):
                    auth_summary = " auth=Bearer ***"
                else:
                    auth_summary = " auth=***"
                break

        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.monotonic() - start_time) * 1000.0
            line = f'{client_ip} "{method} {target}" {status_code} {elapsed_ms:.1f}ms{auth_summary}'
            safe_line = redact_text(line, extra_secrets=self._extra_secrets)
            self.logger.info("%s", safe_line)
