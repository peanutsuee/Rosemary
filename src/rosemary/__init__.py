"""Rosemary: local-first SQLite MCP memory library with light/dark isolation."""

from rosemary.config import RosemaryConfig
from rosemary.db import DEFAULT_BOOT_DOCS, Database
from rosemary.errors import (
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    RosemaryError,
    ValidationError,
)
from rosemary.sensitivity import SensitivityScanner
from rosemary.service import RosemaryService
from rosemary.time_utils import (
    compute_diary_date,
    format_absolute_date,
    iso_week_key,
    monday_of,
    now_iso,
    parse_day_cutoff,
    parse_iso,
    to_user_tz,
)
from rosemary.tokenizer import ChineseTokenizer, escape_fts_query, tokenize_for_fts

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RosemaryConfig",
    "Database",
    "DEFAULT_BOOT_DOCS",
    "SensitivityScanner",
    "RosemaryService",
    "RosemaryError",
    "ValidationError",
    "PermissionDeniedError",
    "NotFoundError",
    "ConflictError",
    "ChineseTokenizer",
    "tokenize_for_fts",
    "escape_fts_query",
    "compute_diary_date",
    "format_absolute_date",
    "iso_week_key",
    "monday_of",
    "now_iso",
    "parse_day_cutoff",
    "parse_iso",
    "to_user_tz",
]
