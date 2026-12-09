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
from rosemary.providers import (
    EmbeddingProvider,
    LLMProvider,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMProvider,
    RuleBasedLLMProvider,
    build_embed_provider,
    build_llm_provider,
    cosine_similarity,
    pack_vector,
    rule_split_segment,
    unpack_vector,
)
from rosemary.retrieval import (
    extract_custom_terms_from_text,
    load_light_boot_custom_terms,
    recall_parts,
)
from rosemary.sensitivity import SensitivityScanner
from rosemary.service import RosemaryService
from rosemary.summaries import (
    WakeWindows,
    WeekWindow,
    compute_wake_windows,
    generate_day_summary,
    generate_week_summary,
    iso_week_dates,
    seal_overdue_summaries,
)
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
from rosemary.worker import DerivationWorker

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RosemaryConfig",
    "Database",
    "DEFAULT_BOOT_DOCS",
    "SensitivityScanner",
    "RosemaryService",
    "DerivationWorker",
    "LLMProvider",
    "EmbeddingProvider",
    "RuleBasedLLMProvider",
    "OpenAICompatibleLLMProvider",
    "OpenAICompatibleEmbeddingProvider",
    "build_llm_provider",
    "build_embed_provider",
    "rule_split_segment",
    "pack_vector",
    "unpack_vector",
    "cosine_similarity",
    "recall_parts",
    "load_light_boot_custom_terms",
    "extract_custom_terms_from_text",
    "WakeWindows",
    "WeekWindow",
    "compute_wake_windows",
    "iso_week_dates",
    "generate_day_summary",
    "generate_week_summary",
    "seal_overdue_summaries",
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
