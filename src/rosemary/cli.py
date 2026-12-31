"""Command-line interface for Rosemary operations, server, worker, backup, export, purge, and OB migration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rosemary.auth import install_log_redaction_filter
from rosemary.backup import create_hot_snapshot
from rosemary.config import RosemaryConfig
from rosemary.errors import RosemaryError
from rosemary.exporter import export_markdown
from rosemary.mcp_server import run_stdio
from rosemary.migrate_ob import dry_run_ob_migration, run_ob_migration
from rosemary.providers import (
    build_embed_provider,
    build_gate_llm_provider,
    build_llm_provider,
    build_summary_llm_provider,
)
from rosemary.reindex import reindex_embeddings
from rosemary.service import RosemaryService
from rosemary.summaries import seal_overdue_summaries
from rosemary.worker import DerivationWorker


def _print_json(data: Any) -> None:
    """Safely print UTF-8 JSON to stdout, falling back to ASCII escapes on non-UTF8 terminals."""
    encoding = (getattr(sys.stdout, "encoding", None) or "utf-8").lower()
    use_unicode = "utf" in encoding
    text = json.dumps(data, ensure_ascii=not use_unicode, indent=2)
    print(text)


def _print_err(message: str) -> None:
    print(message, file=sys.stderr)


def _load_config(args: argparse.Namespace) -> RosemaryConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "db", None):
        overrides["db_path"] = Path(args.db)
    return RosemaryConfig.from_env(**overrides)


def _build_service(config: RosemaryConfig, *, with_providers: bool = True) -> RosemaryService:
    llm_provider = build_llm_provider(config) if with_providers else None
    gate_llm_provider = build_gate_llm_provider(config) if with_providers else None
    summary_llm_provider = build_summary_llm_provider(config) if with_providers else None
    if llm_provider is None and summary_llm_provider is not None:
        llm_provider = summary_llm_provider
    embed_provider = build_embed_provider(config) if with_providers else None
    return RosemaryService(
        config,
        llm_provider=llm_provider,
        embed_provider=embed_provider,
        gate_llm_provider=gate_llm_provider,
        summary_llm_provider=summary_llm_provider,
    )


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from rosemary.http_app import create_app

    config = _load_config(args)
    extra_secrets: list[str] = list(config.auth_tokens)
    for secret in (
        config.backup_token,
        config.llm_api_key,
        config.gate_llm_api_key,
        config.summary_llm_api_key,
        config.embed_api_key,
    ):
        if secret:
            extra_secrets.append(secret)
    install_log_redaction_filter(extra_secrets=extra_secrets)

    service = _build_service(config, with_providers=True)
    app = create_app(
        service,
        mcp_stateless_http=config.mcp_stateless_http,
        enable_embedded_worker=config.embedded_worker_enabled,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_stdio(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=True)
    run_stdio(service)
    return 0


def _cmd_worker(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=True)
    worker = DerivationWorker(service)

    if args.once:
        outcome = worker.run_once(now=args.now)
        _print_json({"mode": "once", "processed": 1 if outcome is not None else 0, "result": outcome})
        return 0

    if args.drain:
        results = worker.drain(max_jobs=args.max_jobs, now=args.now)
        _print_json({"mode": "drain", "processed": len(results), "results": results})
        return 0

    # Continuous polling loop until Ctrl-C
    worker.recover_stale_running_jobs()
    try:
        while True:
            results = worker.drain(max_jobs=args.max_jobs)
            if not results:
                time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        return 0


def _cmd_backup(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=False)
    output_path = Path(args.output)
    artifact = create_hot_snapshot(
        service.db,
        target_path=output_path,
        service=service,
        record_success=True,
        now=args.now,
    )
    _print_json(
        {
            "ok": True,
            "path": str(artifact.path),
            "sha256": artifact.sha256,
            "size_bytes": artifact.size_bytes,
            "integrity_check": "ok",
            "last_backup_at": artifact.last_backup_at,
        }
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=False)
    result = export_markdown(
        service,
        args.output,
        include_dark=bool(args.include_dark),
        include_archived=not bool(args.no_archived),
        include_deleted=bool(args.include_deleted),
    )
    _print_json(result)
    return 0


def _cmd_purge(args: argparse.Namespace) -> int:
    if not args.yes:
        _print_err(
            "Refusing to run irreversible physical purge without --yes. "
            f"Re-run with: rosemary purge --entry-id {args.entry_id} --yes"
        )
        return 2
    config = _load_config(args)
    service = _build_service(config, with_providers=False)
    result = service.purge_entry(args.entry_id)
    _print_json(result)
    return 0


def _cmd_gc_trash(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=False)
    result = service.purge_expired_trash(now=args.now)
    _print_json(result)
    return 0


def _cmd_rebuild_fts(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=False)
    result = service.rebuild_fts(now=args.now)
    _print_json(result)
    return 0


def _cmd_reindex_embeddings(args: argparse.Namespace) -> int:
    config = _load_config(args)
    embed_provider = build_embed_provider(config)
    if embed_provider is None:
        _print_err(
            "Embedding provider is not configured. Set ROSEMARY_EMBED_BASE_URL and ROSEMARY_EMBED_MODEL first."
        )
        return 2
    service = _build_service(config, with_providers=False)
    result = reindex_embeddings(
        service,
        embed_provider,
        batch_size=args.batch_size,
        clear_old_models=bool(args.clear_old_models),
    )
    _print_json(result)
    return 0


def _cmd_migrate_ob(args: argparse.Namespace) -> int:
    config = _load_config(args)
    if getattr(args, "keep_topics_active", False):
        archive_topics: bool | None = False
    elif getattr(args, "archive_topics", False):
        archive_topics = True
    else:
        archive_topics = None
    exclude_ids = getattr(args, "exclude_id", None) or None
    if args.dry_run:
        report = dry_run_ob_migration(
            args.source,
            config,
            split_mode=args.split_mode,
            skip_superseded=bool(args.skip_superseded),
            archive_topics=archive_topics,
            include_letters=bool(args.include_letters),
            exclude_ids=exclude_ids,
            now=args.now,
        )
        _print_json(report)
        return 0

    service = _build_service(config, with_providers=False)
    embed_provider = build_embed_provider(config)
    result = run_ob_migration(
        service,
        args.source,
        split_mode=args.split_mode,
        skip_superseded=bool(args.skip_superseded),
        archive_topics=archive_topics,
        include_letters=bool(args.include_letters),
        exclude_ids=exclude_ids,
        embed_provider=embed_provider,
        embed_batch_size=args.embed_batch_size,
        now=args.now,
    )
    _print_json(result)
    return 0


def _cmd_seal_summaries(args: argparse.Namespace) -> int:
    config = _load_config(args)
    service = _build_service(config, with_providers=True)
    result = seal_overdue_summaries(
        service.db,
        config=service.config,
        llm_provider=service.summary_llm_provider,
        now=args.now,
        force_days=args.force_days,
    )
    _print_json(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rosemary",
        description="Rosemary local-first SQLite MCP memory library CLI",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Override ROSEMARY_DB_PATH for this command.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = subparsers.add_parser("serve", help="Run the HTTP + MCP Streamable HTTP server.")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument("--log-level", default="info", help="Uvicorn log level (default: info).")
    p_serve.set_defaults(handler=_cmd_serve)

    # stdio
    p_stdio = subparsers.add_parser("stdio", help="Run the MCP server over stdio.")
    p_stdio.set_defaults(handler=_cmd_stdio)

    # worker
    p_worker = subparsers.add_parser("worker", help="Run the async derivation & summary worker.")
    mode_group = p_worker.add_mutually_exclusive_group()
    mode_group.add_argument("--once", action="store_true", help="Process at most one due job and exit.")
    mode_group.add_argument("--drain", action="store_true", help="Drain up to --max-jobs due jobs and exit.")
    p_worker.add_argument("--max-jobs", type=int, default=100, help="Max jobs per drain cycle (default: 100).")
    p_worker.add_argument("--poll-interval", type=float, default=2.0, help="Seconds between polls (default: 2.0).")
    p_worker.add_argument("--now", default=None, help="Optional ISO8601 timestamp override.")
    p_worker.set_defaults(handler=_cmd_worker)

    # backup
    p_backup = subparsers.add_parser(
        "backup",
        help="Create a verified SQLite hot backup via VACUUM INTO + PRAGMA integrity_check.",
    )
    p_backup.add_argument("--output", required=True, help="Destination path for the snapshot .db file.")
    p_backup.add_argument("--now", default=None, help="Optional ISO8601 timestamp for last_backup_at.")
    p_backup.set_defaults(handler=_cmd_backup)

    # export
    p_export = subparsers.add_parser(
        "export",
        help="Export memories to light/dark separated Markdown directories.",
    )
    p_export.add_argument("--output", required=True, help="Output root directory.")
    p_export.add_argument(
        "--include-dark",
        action="store_true",
        help="Also export dark memories into a separate <output>/dark/ tree.",
    )
    p_export.add_argument(
        "--no-archived",
        action="store_true",
        help="Exclude archived topic documents.",
    )
    p_export.add_argument(
        "--include-deleted",
        action="store_true",
        help="Include soft-deleted entries/documents currently in trash.",
    )
    p_export.set_defaults(handler=_cmd_export)

    # purge (human-only irreversible deletion)
    p_purge = subparsers.add_parser(
        "purge",
        help="Irreversibly delete an entry and all derived traces (requires --yes).",
    )
    p_purge.add_argument("--entry-id", required=True, help="Entry ID to permanently purge.")
    p_purge.add_argument(
        "--yes",
        action="store_true",
        help="Required safety confirmation flag for irreversible purge.",
    )
    p_purge.set_defaults(handler=_cmd_purge)

    # gc-trash
    p_gc = subparsers.add_parser("gc-trash", help="Physically purge expired trash entries past purge_after.")
    p_gc.add_argument("--now", default=None, help="Optional ISO8601 timestamp override.")
    p_gc.set_defaults(handler=_cmd_gc_trash)

    # rebuild-fts
    p_rebuild_fts = subparsers.add_parser(
        "rebuild-fts",
        help="Rebuild local parts_fts index and update fts_tokenizer_version without calling external APIs.",
    )
    p_rebuild_fts.add_argument("--now", default=None, help="Optional ISO8601 timestamp override.")
    p_rebuild_fts.set_defaults(handler=_cmd_rebuild_fts)

    # reindex-embeddings
    p_reindex = subparsers.add_parser(
        "reindex-embeddings",
        help="Recompute part embeddings for the configured model (live BM25 fallback during rebuild).",
    )
    p_reindex.add_argument("--batch-size", type=int, default=32, help="Embedding batch size (default: 32).")
    p_reindex.add_argument(
        "--clear-old-models",
        action="store_true",
        help="Delete embeddings for older models AFTER the new model finishes indexing.",
    )
    p_reindex.set_defaults(handler=_cmd_reindex_embeddings)

    # migrate-ob
    p_mig = subparsers.add_parser(
        "migrate-ob",
        help="Migrate OB buckets (.obplain.tar / dir / JSON / JSONL / SQLite) into Rosemary with Dry-Run preview.",
    )
    p_mig.add_argument(
        "--source",
        required=True,
        help="Path to OB export (.obplain.tar, extracted OB dir, .json, .jsonl, or .db/.sqlite).",
    )
    p_mig.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze source and print Dry-Run report without modifying the database.",
    )
    p_mig.add_argument(
        "--split-mode",
        choices=("rule", "llm"),
        default="rule",
        help="How to split buckets >800 chars (default: rule).",
    )
    p_mig.add_argument(
        "--skip-superseded",
        action="store_true",
        help="Skip OB buckets already marked superseded instead of importing as superseded.",
    )
    p_mig.add_argument(
        "--embed-batch-size",
        type=int,
        default=32,
        help="Batch size for embedding rule-direct parts (default: 32).",
    )
    topic_status_group = p_mig.add_mutually_exclusive_group()
    topic_status_group.add_argument(
        "--archive-topics",
        action="store_true",
        help="Archive migrated topic docs so they stay searchable without cluttering wake() (default for .obplain.tar/dir).",
    )
    topic_status_group.add_argument(
        "--keep-topics-active",
        action="store_true",
        help="Keep migrated topic docs active in wake() even for .obplain.tar/dir backups.",
    )
    p_mig.add_argument(
        "--include-letters",
        action="store_true",
        default=False,
        help="Also import `letters` from OB `bucket_history.sqlite3` (skipped by default because they duplicate `feel/` session summaries).",
    )
    p_mig.add_argument(
        "--exclude-id",
        action="append",
        default=[],
        help="OB bucket ID to exclude from migration (may be specified multiple times).",
    )
    p_mig.add_argument("--now", default=None, help="Optional ISO8601 timestamp override.")
    p_mig.set_defaults(handler=_cmd_migrate_ob)

    # seal-summaries
    p_seal = subparsers.add_parser(
        "seal-summaries",
        help="Seal overdue past day and natural-week summaries.",
    )
    p_seal.add_argument("--now", default=None, help="Optional ISO8601 timestamp override.")
    p_seal.add_argument(
        "--force-days",
        type=int,
        default=None,
        help="Force regenerate & reseal day/week summaries for the past N days (e.g. 35).",
    )
    p_seal.set_defaults(handler=_cmd_seal_summaries)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args))
    except RosemaryError as exc:
        _print_err(f"Error [{exc.code}]: {exc.message}")
        return 1
    except Exception as exc:
        _print_err(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
