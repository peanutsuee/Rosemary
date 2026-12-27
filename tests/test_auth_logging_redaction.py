"""Unit tests for TokenRedactionFilter (including uvicorn.access 5-tuple preservation) and AccessLogRedactionMiddleware."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from uvicorn.logging import AccessFormatter

from rosemary.auth import AccessLogRedactionMiddleware, TokenRedactionFilter


class _CapturingHandler(logging.Handler):
    def __init__(self, formatter: logging.Formatter | None = None) -> None:
        super().__init__()
        if formatter is not None:
            self.setFormatter(formatter)
        self.messages: list[str] = []
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.messages.append(self.format(record))


def _make_isolated_logger(
    name: str,
    *,
    formatter: logging.Formatter | None = None,
    log_filter: logging.Filter | None = None,
) -> tuple[logging.Logger, _CapturingHandler]:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.filters.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    if log_filter is not None:
        logger.addFilter(log_filter)
    handler = _CapturingHandler(formatter=formatter)
    logger.addHandler(handler)
    return logger, handler


def test_uvicorn_access_5_tuple_preserved_and_formatted_without_error() -> None:
    """TokenRedactionFilter must keep uvicorn.access 5-tuple intact for uvicorn AccessFormatter."""
    filt = TokenRedactionFilter(extra_secrets=["extra-path-secret-999"])
    path_with_secrets = (
        "/api/v1/dashboard/people/%E4%B8%AD%E6%96%87"
        "?token=SECRET123&name=%E9%98%BF%E6%98%8E&x=extra-path-secret-999"
    )
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="h11_impl.py",
        lineno=473,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:54321", "GET", path_with_secrets, "1.1", 200),
        exc_info=None,
    )

    assert filt.filter(record) is True
    assert isinstance(record.args, tuple)
    assert len(record.args) == 5
    assert isinstance(record.args[4], int)
    assert record.args[4] == 200
    assert "token=***" in record.args[2]
    assert "SECRET123" not in record.args[2]
    assert "extra-path-secret-999" not in record.args[2]
    assert "%E4%B8%AD%E6%96%87" in record.args[2]

    # Format with default AccessFormatter(use_colors=False)
    default_formatter = AccessFormatter(use_colors=False)
    default_out = default_formatter.format(record)
    assert "token=***" in default_out
    assert "SECRET123" not in default_out
    assert "extra-path-secret-999" not in default_out
    assert "%E4%B8%AD%E6%96%87" in default_out

    # Format with uvicorn's real LOGGING_CONFIG access format string
    uvicorn_formatter = AccessFormatter(
        fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
        use_colors=False,
    )
    uvicorn_out = uvicorn_formatter.format(record)
    assert "127.0.0.1:54321" in uvicorn_out
    assert "200 OK" in uvicorn_out
    assert "token=***" in uvicorn_out
    assert "SECRET123" not in uvicorn_out
    assert "extra-path-secret-999" not in uvicorn_out
    assert "%E4%B8%AD%E6%96%87" in uvicorn_out


def test_uvicorn_access_logger_end_to_end_with_access_formatter() -> None:
    """Logging through a uvicorn.access logger with TokenRedactionFilter + AccessFormatter raises 0 exceptions."""
    logger = logging.getLogger("uvicorn.access")
    orig_handlers = list(logger.handlers)
    orig_filters = list(logger.filters)
    orig_propagate = logger.propagate
    orig_level = logger.level

    try:
        filt = TokenRedactionFilter(extra_secrets=["SECRET123"])
        formatter = AccessFormatter(
            fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
            use_colors=False,
        )
        _, handler = _make_isolated_logger("uvicorn.access", formatter=formatter, log_filter=filt)

        logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "10.0.0.5:41234",
            "POST",
            "/api/v1/recall/%E4%B8%AD%E6%96%87?token=SECRET123",
            "1.1",
            200,
        )

        assert len(handler.messages) == 1
        out = handler.messages[0]
        assert "token=***" in out
        assert "SECRET123" not in out
        assert "%E4%B8%AD%E6%96%87" in out
        assert "200 OK" in out
        assert isinstance(handler.records[0].args, tuple)
        assert len(handler.records[0].args) == 5
    finally:
        logger.handlers = orig_handlers
        logger.filters = orig_filters
        logger.propagate = orig_propagate
        logger.level = orig_level


@pytest.mark.parametrize("logger_name", ["rosemary.access", "uvicorn.error"])
def test_regular_logger_redacts_bearer_and_percent_encoded_paths(logger_name: str) -> None:
    """Non-uvicorn.access loggers render + redact args (even unknown Bearer secrets) and handle %E4%B8 safely."""
    test_logger_name = f"{logger_name}.test_redaction" if logger_name != "rosemary.access" else logger_name
    logger = logging.getLogger(test_logger_name)
    orig_handlers = list(logger.handlers)
    orig_filters = list(logger.filters)
    orig_propagate = logger.propagate
    orig_level = logger.level

    try:
        filt = TokenRedactionFilter()
        _, handler = _make_isolated_logger(test_logger_name, log_filter=filt)

        logger.info("Authorization: Bearer %s", "my_secret_tok")
        logger.info("%s", "/path/%E4%B8%AD?token=abc")

        assert len(handler.messages) == 2
        assert handler.messages[0] == "Authorization: Bearer ***"
        assert "my_secret_tok" not in handler.messages[0]
        assert handler.records[0].args == ()

        assert handler.messages[1] == "/path/%E4%B8%AD?token=***"
        assert "abc" not in handler.messages[1]
        assert handler.records[1].args == ()
    finally:
        logger.handlers = orig_handlers
        logger.filters = orig_filters
        logger.propagate = orig_propagate
        logger.level = orig_level


def test_uvicorn_error_exact_name_redaction_and_percent_safety() -> None:
    """Exact 'uvicorn.error' logger name uses full-render redaction and clears args safely."""
    logger = logging.getLogger("uvicorn.error")
    orig_handlers = list(logger.handlers)
    orig_filters = list(logger.filters)
    orig_propagate = logger.propagate
    orig_level = logger.level

    try:
        filt = TokenRedactionFilter()
        _, handler = _make_isolated_logger("uvicorn.error", log_filter=filt)

        logger.info("Authorization: Bearer %s", "my_secret_tok")
        logger.info("%s", "/path/%E4%B8%AD?token=abc")

        assert len(handler.messages) == 2
        assert handler.messages[0] == "Authorization: Bearer ***"
        assert "my_secret_tok" not in handler.messages[0]
        assert handler.messages[1] == "/path/%E4%B8%AD?token=***"
        assert "abc" not in handler.messages[1]
    finally:
        logger.handlers = orig_handlers
        logger.filters = orig_filters
        logger.propagate = orig_propagate
        logger.level = orig_level


@pytest.mark.asyncio
async def test_access_log_redaction_middleware_percent_encoded_path_and_secrets() -> None:
    """AccessLogRedactionMiddleware logs via '%s' with percent-encoded paths, query tokens, and Bearer redacted."""
    filt = TokenRedactionFilter(extra_secrets=["explicit-secret-xyz"])
    logger, handler = _make_isolated_logger("test.rosemary.access.middleware", log_filter=filt)

    async def dummy_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = AccessLogRedactionMiddleware(
        dummy_app,
        logger=logger,
        extra_secrets=["explicit-secret-xyz"],
    )

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/v1/dashboard/people/%E9%98%BF%E6%98%8E",
        "query_string": b"q=%E4%B8%AD%E6%96%87&token=QUERY_SECRET_789&other=explicit-secret-xyz",
        "headers": [
            (b"authorization", b"Bearer HEADER_SECRET_456"),
        ],
        "client": ("127.0.0.1", 51234),
        "server": ("127.0.0.1", 8000),
    }

    sent_messages: list[dict[str, Any]] = []

    async def fake_receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def fake_send(message: dict[str, Any]) -> None:
        sent_messages.append(message)

    await middleware(scope, fake_receive, fake_send)

    assert len(sent_messages) == 2
    assert len(handler.messages) == 1
    logged = handler.messages[0]
    assert "/api/v1/dashboard/people/%E9%98%BF%E6%98%8E" in logged
    assert "q=%E4%B8%AD%E6%96%87" in logged
    assert "token=***" in logged
    assert "auth=Bearer ***" in logged
    assert "QUERY_SECRET_789" not in logged
    assert "HEADER_SECRET_456" not in logged
    assert "explicit-secret-xyz" not in logged
    assert " 200 " in logged


@pytest.mark.asyncio
async def test_access_log_redaction_middleware_without_filter_handles_percent_safe_msg() -> None:
    """Even without TokenRedactionFilter attached, middleware passes '%s' so raw %E9 in path/query never breaks logging."""
    logger, handler = _make_isolated_logger("test.rosemary.access.middleware.nofilter")

    async def dummy_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = AccessLogRedactionMiddleware(dummy_app, logger=logger)

    scope: dict[str, Any] = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/dashboard/people/%E9%98%BF%E6%98%8E",
        "query_string": b"token=SECRET_NO_FILTER&tag=%E6%B5%8B%E8%AF%95%s",
        "headers": [(b"authorization", b"Bearer RAW_BEARER_TOK")],
        "client": ("127.0.0.1", 51235),
    }

    async def fake_receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def fake_send(_message: dict[str, Any]) -> None:
        return None

    await middleware(scope, fake_receive, fake_send)

    assert len(handler.messages) == 1
    assert handler.records[0].msg == "%s"
    logged = handler.messages[0]
    assert "/api/v1/dashboard/people/%E9%98%BF%E6%98%8E" in logged
    assert "token=***" in logged
    assert "auth=Bearer ***" in logged
    assert "SECRET_NO_FILTER" not in logged
    assert "RAW_BEARER_TOK" not in logged
