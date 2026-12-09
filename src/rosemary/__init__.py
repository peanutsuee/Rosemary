"""Rosemary: local-first SQLite MCP memory library with light/dark isolation."""

from rosemary.config import RosemaryConfig
from rosemary.db import DEFAULT_BOOT_DOCS, Database
from rosemary.sensitivity import SensitivityScanner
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RosemaryConfig",
    "Database",
    "DEFAULT_BOOT_DOCS",
    "SensitivityScanner",
    "compute_diary_date",
    "format_absolute_date",
    "iso_week_key",
    "monday_of",
    "now_iso",
    "parse_day_cutoff",
    "parse_iso",
    "to_user_tz",
]
