"""Structured exception hierarchy for Rosemary."""

from __future__ import annotations

from typing import Any


class RosemaryError(Exception):
    """Base structured error for Rosemary service and transport layers."""

    default_code: str = "rosemary_error"
    default_status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code: str = code or self.default_code
        self.message: str = message
        self.status_code: int = self.default_status_code if status_code is None else status_code
        self.details: dict[str, Any] = dict(details) if details else {}
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        """Serialize error into a transport-friendly dictionary."""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "status_code": self.status_code,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationError(RosemaryError):
    """Input validation or domain constraint error (HTTP 400)."""

    default_code = "validation_error"
    default_status_code = 400


class PermissionDeniedError(RosemaryError):
    """Authorization, confirmation guard, or restricted action error (HTTP 403)."""

    default_code = "permission_denied"
    default_status_code = 403


class NotFoundError(RosemaryError):
    """Requested resource does not exist or is hidden in current scope (HTTP 404)."""

    default_code = "not_found"
    default_status_code = 404


class ConflictError(RosemaryError):
    """Optimistic lock, idempotency, uniqueness, or state conflict error (HTTP 409)."""

    default_code = "conflict"
    default_status_code = 409
