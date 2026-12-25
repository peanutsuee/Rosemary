"""MCP server (stdio + Streamable HTTP) exposing strictly the 8 Rosemary tools."""

from __future__ import annotations

from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette

from rosemary.config import RosemaryConfig
from rosemary.errors import RosemaryError
from rosemary.service import RosemaryService

PHASE1_MCP_TOOL_NAMES: tuple[str, ...] = ("wake", "ink", "leaf", "recall", "mend")
PHASE15_MCP_TOOL_NAMES: tuple[str, ...] = ("bookmark", "remind", "postcard")
MCP_TOOL_NAMES: tuple[str, ...] = PHASE1_MCP_TOOL_NAMES + PHASE15_MCP_TOOL_NAMES

_MCP_INSTRUCTIONS = (
    "Rosemary local-first memory library. Exposes strictly 8 tools: "
    "wake, ink, leaf, recall, mend (Phase 1) and bookmark, remind, postcard (Phase 1.5). "
    "Default views are light-only; dark memories require explicit opt-in and follow a "
    "strict one-way sensitivity ratchet. Irreversible purge is never exposed via MCP."
)


def create_mcp_server(
    service: RosemaryService,
    *,
    name: str = "rosemary",
) -> MCPServer[Any]:
    """Build an `MCPServer` exposing strictly the 8 Rosemary tools delegated to `RosemaryService`."""
    mcp = MCPServer(
        name=name,
        instructions=_MCP_INSTRUCTIONS,
    )

    @mcp.tool(
        name="wake",
        description=(
            "Read-only startup view with Prompt Cache static-to-dynamic layout. "
            "Modes: 'day' (default, light-only, zero dark leakage), "
            "'night' (light+dark complete view + boot:intimate + active dark topics), "
            "'code' (clean coding view with boot:profile + boot:rules + boot:code_rules "
            "+ active light code topics, without daily chatter)."
        ),
    )
    def wake(
        mode: Literal["day", "night", "code"] = "day",
        profile: str | None = None,
        channel: str | None = None,
        token_budget: int | None = None,
        now: str | None = None,
        flashback_seed: int | None = None,
    ) -> dict[str, Any]:
        try:
            full = service.wake(
                mode=mode,
                profile=profile,
                channel=channel,
                token_budget=token_budget,
                now=now,
                lazy_seal=False,
                flashback_seed=flashback_seed,
            )
            # Prompt Cache prefix rule: NEVER place dynamic fields (e.g. current_time)
            # before rendered_text, and never duplicate static/dynamic/rendered copies.
            return {
                "mode": full["mode"],
                "rendered_text": full["rendered_text"],
                "truncated": full["truncated"],
            }
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="ink",
        description=(
            "Write/append an entry to a diary, topic, or boot document with immediate FTS indexing. "
            "For overnight backfills, pass explicit `occurred_start`. For existing boot documents, "
            "use `mend(action='patch_entry' | 'edit_entry')` instead."
        ),
    )
    def ink(
        target_type: Literal["diary", "topic", "boot"],
        segments: list[dict[str, Any]],
        target_id: str | None = None,
        title: str | None = None,
        summary_hint: str | None = None,
        category: str | None = None,
        idempotency_key: str | None = None,
        allow_duplicate: bool = False,
        window_id: str | None = None,
        occurred_start: str | None = None,
        occurred_end: str | None = None,
        author: Literal["user_quote", "assistant", "human_edit", "mixed"] = "mixed",
        meta: dict[str, Any] | None = None,
        boot_profiles: list[str] | None = None,
        fixed_sensitivity: Literal["light", "dark"] | None = None,
    ) -> dict[str, Any]:
        try:
            return service.ink(
                target_type=target_type,
                segments=segments,
                target_id=target_id,
                title=title,
                summary_hint=summary_hint,
                category=category,
                idempotency_key=idempotency_key,
                allow_duplicate=allow_duplicate,
                window_id=window_id,
                occurred_start=occurred_start,
                occurred_end=occurred_end,
                author=author,
                meta=meta,
                boot_profiles=boot_profiles,
                fixed_sensitivity=fixed_sensitivity,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="leaf",
        description=(
            "Read original entries, document catalogs, derivation status, or detected conflicts. "
            "Actions: 'get_doc', 'list_docs', 'get_entry', 'derivation_status', 'list_conflicts'. "
            "Displays `occurred_start` + `recorded_tz` as primary timestamp."
        ),
    )
    def leaf(
        action: Literal["get_doc", "list_docs", "get_entry", "derivation_status", "list_conflicts"],
        doc_id: str | None = None,
        entry_id: str | None = None,
        doc_type: Literal["diary", "topic", "boot"] | None = None,
        category: str | None = None,
        status: Literal["pending", "superseded", "dismissed", "all"] | None = None,
        include_dark: bool = False,
        include_archived: bool = False,
        include_deleted: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            return service.leaf(
                action=action,
                doc_id=doc_id,
                entry_id=entry_id,
                doc_type=doc_type,
                category=category,
                status=status,
                include_dark=include_dark,
                include_archived=include_archived,
                include_deleted=include_deleted,
                limit=limit,
                offset=offset,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="recall",
        description=(
            "Hybrid/exact retrieval over memories with strict light/dark isolation. "
            "Defaults to light-only (`include_dark=False`). Displays `occurred_start` + `recorded_tz`."
        ),
    )
    def recall(
        query: str | None = None,
        mode: Literal["hybrid", "exact", "flashback"] = "hybrid",
        include_dark: bool = False,
        scope: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_superseded: bool = False,
        include_archived: bool = True,
        only_key: bool = False,
        context_window: int = 1,
        limit: int = 8,
        flashback_seed: int | None = None,
        exclude_recent_days: int = 7,
        now: str | None = None,
    ) -> dict[str, Any]:
        try:
            return service.recall(
                query=query,
                mode=mode,
                include_dark=include_dark,
                scope=scope,
                date_from=date_from,
                date_to=date_to,
                include_superseded=include_superseded,
                include_archived=include_archived,
                only_key=only_key,
                context_window=context_window,
                limit=limit,
                flashback_seed=flashback_seed,
                exclude_recent_days=exclude_recent_days,
                now=now,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="mend",
        description=(
            "Modify, patch, undo, reclassify, toggle resurface eligibility, soft-delete, restore, archive, "
            "supersede outdated parts, dismiss conflicts, or retry derivation. "
            "Allowed actions: 'patch_entry', 'edit_entry', 'undo_entry', 'set_sensitivity', 'set_resurface', "
            "'soft_delete', 'restore', 'set_doc_status', 'retry_derivation', 'supersede_part', 'dismiss_conflict'. "
            "High-risk operations use two-stage preview + one-shot `confirm_token`; dark writes require `include_dark=True`. "
            "Irreversible 'purge' is strictly forbidden on MCP."
        ),
    )
    def mend(
        action: str,
        entry_id: str | None = None,
        doc_id: str | None = None,
        part_id: str | None = None,
        conflict_id: str | None = None,
        superseded_by_part_id: str | None = None,
        expected_version: int | None = None,
        patches: list[dict[str, str]] | None = None,
        segments: list[dict[str, Any]] | None = None,
        target_version: int | None = None,
        sensitivity: Literal["light", "dark"] | None = None,
        seg_ids: list[str] | None = None,
        confirm_remove_dark: bool = False,
        confirm_declassify: bool = False,
        confirm_token: str | None = None,
        include_dark: bool = False,
        allow_resurface: bool | None = None,
        status: Literal["active", "archived"] | None = None,
        reason: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        if action == "purge":
            raise ToolError(
                "[purge_not_allowed] Irreversible purge is restricted to human/CLI operations "
                "and is never exposed via MCP."
            )
        try:
            return service.mend(
                action=action,
                entry_id=entry_id,
                doc_id=doc_id,
                part_id=part_id,
                conflict_id=conflict_id,
                superseded_by_part_id=superseded_by_part_id,
                expected_version=expected_version,
                patches=patches,
                segments=segments,
                target_version=target_version,
                sensitivity=sensitivity,
                seg_ids=seg_ids,
                confirm_remove_dark=confirm_remove_dark,
                confirm_declassify=confirm_declassify,
                confirm_token=confirm_token,
                include_dark=include_dark,
                allow_resurface=allow_resurface,
                status=status,
                reason=reason,
                now=now,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="bookmark",
        description=(
            "Manage living status bookmarks ('since' auto +1 across DAY_CUTOFF with >30d stale reminder, "
            "'countdown' target-date anchor that auto-collapses after expiry, 'ongoing'). "
            "Actions: 'list', 'upsert', 'append_log' (concurrency-safe append for multi-window handoffs), 'close'. "
            "Defaults to light-only (`include_dark=False`) and inherits dark sensitivity from linked entries."
        ),
    )
    def bookmark(
        action: Literal["list", "upsert", "append_log", "close"],
        bookmark_id: str | None = None,
        idempotency_key: str | None = None,
        title: str | None = None,
        kind: Literal["since", "countdown", "ongoing"] | None = None,
        scope: Literal["global", "talk", "code"] | None = None,
        anchor_date: str | None = None,
        expires_at: str | None = None,
        sensitivity: Literal["light", "dark"] | None = None,
        source_entry_id: str | None = None,
        content: str | None = None,
        log_text: str | None = None,
        window_id: str | None = None,
        include_dark: bool = False,
        include_closed: bool = False,
        now: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            return service.bookmark(
                action=action,
                bookmark_id=bookmark_id,
                idempotency_key=idempotency_key,
                title=title,
                kind=kind,
                scope=scope,
                anchor_date=anchor_date,
                expires_at=expires_at,
                sensitivity=sensitivity,
                source_entry_id=source_entry_id,
                content=content,
                log_text=log_text,
                window_id=window_id,
                include_dark=include_dark,
                include_closed=include_closed,
                now=now,
                limit=limit,
                offset=offset,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="remind",
        description=(
            "Manage independent todos and scheduled/recurring reminders. "
            "Actions: 'list', 'upsert', 'complete', 'snooze', 'delete'. "
            "Supports `due_at` and `recurrence` ('daily', 'weekly', 'monthly', 'yearly', 'every_n_days'). "
            "Future or snoozed reminders stay out of `wake` until due. Defaults to light-only (`include_dark=False`)."
        ),
    )
    def remind(
        action: Literal["list", "upsert", "complete", "snooze", "delete"],
        reminder_id: str | None = None,
        idempotency_key: str | None = None,
        title: str | None = None,
        notes: str | None = None,
        due_at: str | None = None,
        recurrence: Literal["daily", "weekly", "monthly", "yearly", "every_n_days"] | None = None,
        recurrence_interval: int | None = None,
        sensitivity: Literal["light", "dark"] | None = None,
        source_entry_id: str | None = None,
        snoozed_until: str | None = None,
        snooze_minutes: int | None = None,
        snooze_hours: int | None = None,
        snooze_days: int | None = None,
        include_dark: bool = False,
        include_completed: bool = False,
        include_deleted: bool = False,
        only_due: bool = False,
        now: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            return service.remind(
                action=action,
                reminder_id=reminder_id,
                idempotency_key=idempotency_key,
                title=title,
                notes=notes,
                due_at=due_at,
                recurrence=recurrence,
                recurrence_interval=recurrence_interval,
                sensitivity=sensitivity,
                source_entry_id=source_entry_id,
                snoozed_until=snoozed_until,
                snooze_minutes=snooze_minutes,
                snooze_hours=snooze_hours,
                snooze_days=snooze_days,
                include_dark=include_dark,
                include_completed=include_completed,
                include_deleted=include_deleted,
                only_due=only_due,
                now=now,
                limit=limit,
                offset=offset,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    @mcp.tool(
        name="postcard",
        description=(
            "Channel-isolated cross-window handoff postcards with history preservation (never burn-after-read). "
            "Actions: 'write' (always appends a new postcard), 'list' (read-only), 'archive'. "
            "Channels (e.g. 'talk', 'code') are normalized to lowercase. Defaults to light-only (`include_dark=False`)."
        ),
    )
    def postcard(
        action: Literal["write", "list", "archive"],
        postcard_id: str | None = None,
        idempotency_key: str | None = None,
        channel: str | None = None,
        content: str | None = None,
        sensitivity: Literal["light", "dark"] | None = None,
        source_entry_id: str | None = None,
        include_dark: bool = False,
        include_archived: bool = False,
        now: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            return service.postcard(
                action=action,
                postcard_id=postcard_id,
                idempotency_key=idempotency_key,
                channel=channel,
                content=content,
                sensitivity=sensitivity,
                source_entry_id=source_entry_id,
                include_dark=include_dark,
                include_archived=include_archived,
                now=now,
                limit=limit,
                offset=offset,
            )
        except RosemaryError as exc:
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    return mcp


def create_mcp_streamable_http_app(
    mcp_server: MCPServer[Any],
    *,
    streamable_http_path: str = "/mcp",
    json_response: bool = True,
    stateless_http: bool = False,
    transport_security: TransportSecuritySettings | None = None,
) -> Starlette:
    """Build the Starlette ASGI app for Streamable HTTP transport.

    Note: When mounting into a parent FastAPI/Starlette app, the parent's `lifespan`
    must enter `async with mcp_server.session_manager.run():`.
    """
    security = (
        transport_security
        if transport_security is not None
        else TransportSecuritySettings(enable_dns_rebinding_protection=False)
    )
    return mcp_server.streamable_http_app(
        streamable_http_path=streamable_http_path,
        json_response=json_response,
        stateless_http=stateless_http,
        transport_security=security,
    )


def run_stdio(service: RosemaryService | None = None) -> None:
    """Run the Rosemary MCP server over stdio."""
    svc = service if service is not None else RosemaryService(RosemaryConfig.from_env())
    mcp = create_mcp_server(svc)
    mcp.run(transport="stdio")


async def run_stdio_async(service: RosemaryService | None = None) -> None:
    """Run the Rosemary MCP server over stdio asynchronously."""
    svc = service if service is not None else RosemaryService(RosemaryConfig.from_env())
    mcp = create_mcp_server(svc)
    await mcp.run_stdio_async()
