"""Rosemary: local-first SQLite MCP memory library with light/dark isolation."""

from rosemary.auth import (
    AccessLogRedactionMiddleware,
    AuthFailureRateLimiter,
    TokenRedactionFilter,
    constant_time_token_match,
    install_log_redaction_filter,
    is_backup_endpoint_configured,
    redact_query_string,
    redact_text,
)
from rosemary.backup import (
    BackupError,
    HotBackupManager,
    SnapshotArtifact,
    compute_file_sha256,
    create_hot_snapshot,
    verify_sqlite_integrity,
)
from rosemary.config import RosemaryConfig
from rosemary.conflicts import detect_and_record_conflicts
from rosemary.db import CURRENT_SCHEMA_VERSION, DEFAULT_BOOT_DOCS, Database
from rosemary.errors import (
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    RosemaryError,
    ValidationError,
)
from rosemary.exporter import export_markdown
from rosemary.http_app import RECALL_HOOK_NOTICE, create_app
from rosemary.mcp_server import (
    MCP_TOOL_NAMES,
    PHASE1_MCP_TOOL_NAMES,
    PHASE15_MCP_TOOL_NAMES,
    create_mcp_server,
    create_mcp_streamable_http_app,
    run_stdio,
    run_stdio_async,
)
from rosemary.migrate_ob import (
    dry_run_ob_migration,
    load_ob_buckets,
    run_ob_migration,
    split_ob_content_by_rules,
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
from rosemary.reindex import reindex_embeddings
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
    "CURRENT_SCHEMA_VERSION",
    "DEFAULT_BOOT_DOCS",
    "SensitivityScanner",
    "RosemaryService",
    "DerivationWorker",
    "detect_and_record_conflicts",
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
    "BackupError",
    "HotBackupManager",
    "SnapshotArtifact",
    "create_hot_snapshot",
    "verify_sqlite_integrity",
    "compute_file_sha256",
    "AccessLogRedactionMiddleware",
    "AuthFailureRateLimiter",
    "TokenRedactionFilter",
    "constant_time_token_match",
    "install_log_redaction_filter",
    "is_backup_endpoint_configured",
    "redact_query_string",
    "redact_text",
    "PHASE1_MCP_TOOL_NAMES",
    "PHASE15_MCP_TOOL_NAMES",
    "MCP_TOOL_NAMES",
    "create_mcp_server",
    "create_mcp_streamable_http_app",
    "run_stdio",
    "run_stdio_async",
    "RECALL_HOOK_NOTICE",
    "create_app",
    "export_markdown",
    "reindex_embeddings",
    "load_ob_buckets",
    "dry_run_ob_migration",
    "run_ob_migration",
    "split_ob_content_by_rules",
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
