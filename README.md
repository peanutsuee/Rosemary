# Rosemary

English | [简体中文](README_ZH.md)

Local-first, white-box SQLite MCP memory library with strict light/dark isolation, natural-week summary ladders, Chinese hybrid search (BM25 + vector RRF), Phase 1.5 companion & multi-window collaboration tools, `/recall-hook` automatic surfacing, and single-container self-hosting.

See [DESIGN.md](DESIGN.md) for the full architecture specification and [PROMPT.md](PROMPT.md) for the LLM operating guide.

---

## Core Concepts & Capabilities

- **Three notebooks**:
  - `diary:YYYY-MM-DD`: Rolling daily journal anchored to **event occurrence time** (`occurred_start` + `recorded_tz`) and customizable `DAY_CUTOFF` (default `00:00`). Daily and weekly summaries strictly scan `diary` only and never mix in `topic` content.
  - `topic:<slug>`: Long-running projects/subjects with lightweight `category` (default `code`, plus `idea` / `personal`), `fixed_sensitivity` (`light` | `dark`, one-way dark ratchet), manual `archived` status, and automatic reactivation on new writes. Dark topics are completely invisible in `day`, `code`, and `include_dark=False` calls, and are surfaced in `wake(mode="night")`.
  - `boot:*`: Built-in startup context (`boot:profile` and `boot:rules` in `light` for `day`/`night`/`code`; `boot:code_rules` in `light` for `code`; `boot:intimate` isolated in `dark` for `night` only).
- **Three `wake` modes (`day` / `night` / `code`)**:
  - `day` (default): Light-only startup view with zero dark existence leakage (no dark dates, dark topic names, dark bookmarks/reminders/postcards, or dark alert/truncated counts).
  - `night`: Full light+dark view including `boot:intimate`, merged `full` summaries, active dark topics directory, and light+dark bookmarks/reminders/postcards.
  - `code`: Clean coding view loading `boot:profile` + `boot:rules` + `boot:code_rules` + active light `category="code"` topics, concise 1-line `global` bookmarks, `code` bookmarks (with recent logs), and `code`-channel postcards, with zero daily chatter and zero dark leakage.
- **Complete 8 MCP tools (capped — irreversible `purge` is strictly CLI/human-only)**:
  - **Phase 1 (5 core tools)**:
    - `wake`: Read-only Prompt-Cache-friendly startup view (static prefix -> `---动态区---` -> dynamic suffix).
    - `ink`: Write/append entries with immediate FTS5 indexing, `idempotency_key` (409 conflict guard), explicit `dedup_reason` (`"idempotency_key"` | `"recent_window"`), and `allow_duplicate=False` opt-out for intentional repeats.
    - `leaf`: Exact pagination over original entries, document catalogs, and derivation status (always returning `occurred_start`, `recorded_tz`, `diary_date`, and `created_at`).
    - `recall`: Chinese hybrid BM25 + vector RRF search plus weighted `mode="flashback"` serendipitous recall (diaries filtered by `diary_date`; `include_dark=False` default, auto-excludes `boot`/superseded).
    - `mend`: Strict `patch_entry`, `edit_entry`, `undo_entry`, `set_sensitivity`, `soft_delete` (30-day trash), `restore`, `set_doc_status`, `supersede_part` (with `superseded_at` persistence across rebuilds), `dismiss_conflict`, and `retry_derivation`.
  - **Phase 1.5 (3 companion & multi-window tools)**:
    - `bookmark`: Living status anchors (`since` auto `+1` across `DAY_CUTOFF` with >30-day stale reminder, `countdown` auto-collapsing after expiry, `ongoing`), concurrency-safe `append_log` persisted in the dedicated `bookmark_logs` table (latest 5 in `wake`), scope filtering (`global` | `talk` | `code`), and `idempotency_key` 409 protection.
    - `remind`: Independent todos and scheduled/recurring reminders (`daily` / `weekly` / `monthly` / `yearly` / `every_n_days` with calendar clamping), future/snoozed hiding from `wake`, soft delete, and `idempotency_key` 409 protection.
    - `postcard`: Channel-isolated (`talk` / `code` / custom channels, case-normalized) cross-window handoff notes — append-only `write` with `idempotency_key`, read-only non-ephemeral `list`/`wake`, and history-preserving `archive`.
- **Engineering & privacy guarantees**:
  - **Light/Dark isolation & one-way ratchet**: Single-transaction explicit-term hard floor across all write tools, automatic dark inheritance via `source_entry_id` + `sensitivity_links`, atomic zero-window summary sealing on `light -> dark`, and retroactive one-way dark ratcheting across entries, topics, `bookmarks`, `bookmark_logs`, `reminders`, `postcards`, and `conflicts`.
  - **Configurable dark derivation boundary (`ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`)**: Defaults to `true`; set to `false` to ensure dark raw text never leaves your machine (forces local `rule_split`, skips external embeddings for dark parts while retaining FTS5 + LIKE recall, and uses local rule-based `full` summaries).
  - **Summary stale-write protection (`source_hash`)**: Both `day` and `week` summaries on both `light` and `full` tracks re-verify `source_hash` inside `BEGIN IMMEDIATE` before committing; any mid-flight edit, delete, or `light -> dark` reclassification discards the stale output, wipes to `dirty`, and re-enqueues recomputation cleanly.
  - **SQLite startup & migration invariants**: Enforces `WAL`, `foreign_keys = ON`, `busy_timeout`, `BEGIN IMMEDIATE` write locks, explicit FTS5 availability probing on startup, and `PRAGMA user_version`-driven schema migrations.
  - **Offline resilience**: `ink` persists raw text and indexes FTS5 in the same transaction so recent memories are immediately searchable even if external derivation models are unreachable.

---

## Quick Start

### 1. Local Python (3.11+)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env
# Edit .env with your ROSEMARY_AUTH_TOKENS and optional LLM/Embedding endpoints
rosemary serve --host 0.0.0.0 --port 8000
```

HTTP & MCP endpoints (protected by `Authorization: Bearer <token>` or `?token=<token>`):
- **MCP Streamable HTTP**: `http://<host>:8000/mcp`
- **MCP stdio**: `rosemary stdio`
- **Unified REST API**: `POST /api/v1/{wake,ink,leaf,recall,mend,bookmark,remind,postcard}` & `GET /api/v1/conflicts`
- **Auto-surfacing hook**: `POST http://<host>:8000/recall-hook` (see [`examples/hooks/`](examples/hooks/) for Claude Code & Telegram bridge templates)
- **Health check**: `GET http://<host>:8000/health` (public, zero sensitive info)

### 2. Single-Container Docker

```bash
docker build -t rosemary:latest .
docker run -d \
  --name rosemary \
  -p 8000:8000 \
  --env-file .env \
  -v rosemary_data:/data \
  rosemary:latest
```

---

## Operations CLI (`rosemary`)

| Command | Description |
|---|---|
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | Start unified FastAPI HTTP + `/mcp` + `/api/v1/*` + `/recall-hook` server |
| `rosemary stdio` | Run MCP server over stdio |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | Run async derivation & summary worker |
| `rosemary backup --output <path.db>` | Create verified hot SQLite snapshot (`VACUUM INTO` + `PRAGMA integrity_check`), update `last_backup_at`, print SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | Export light/dark separated Markdown trees (`<dir>/light/` and optional `<dir>/dark/`) |
| `rosemary purge --entry-id <id> --yes` | **Human-only** irreversible physical deletion of an entry and all derived rows (`--yes` required) |
| `rosemary gc-trash` | Permanently delete trash entries past 30-day `purge_after` |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | Rebuild part embeddings for a new model with live BM25 fallback during transition (respects `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`) |
| `rosemary migrate-ob --source <file> [--dry-run] [--split-mode rule\|llm] [--skip-superseded]` | Dry-Run and execute resumable OB bucket migration (`JSON` / `JSONL` / `SQLite`) |
| `rosemary seal-summaries` | Seal overdue past daily and natural-week summaries |

All commands accept `--db <path>` to override `ROSEMARY_DB_PATH`.

---

## Backup & Encryption Security Warning

> **CRITICAL**: Your Rosemary SQLite database contains **dark / private memories** alongside light memories. Never copy a live `.db` with `cp`, and never upload plaintext backups to cloud storage or GitHub!

1. **Recommended backup route (local VPS script + `age` public-key encryption)**:
   - Use [`scripts/backup.sh`](scripts/backup.sh) via cron/systemd timer:
     `VACUUM INTO -> PRAGMA integrity_check -> gzip -> age -r "$AGE_RECIPIENT" -> upload (GitHub private Release / rclone / local) -> prune -> update last_backup_at`.
   - Generate an `age` keypair **offline** (`age-keygen -o rosemary-backup.key`).
   - Put **ONLY the `age` public key** (`AGE_RECIPIENT=age1...`) on your server.
   - **NEVER place the `age` private key on the server.** Store the private key offline in **at least 2 separate locations** (e.g. hardware encrypted USB + offline password manager / paper backup).
   - **Drill decryption and recovery monthly** to guarantee your backups actually restore cleanly:
     ```bash
     age -d -i /offline/rosemary-backup.key rosemary-YYYYMMDDTHHMMSSZ.db.gz.age | gunzip > test-restore.db
     sqlite3 test-restore.db "PRAGMA integrity_check;"
     ```
2. **Failure monitoring (dual-track)**:
   - Configure optional `BACKUP_ALERT_WEBHOOK` in [`scripts/backup.sh`](scripts/backup.sh) for instant failure notifications.
   - Enable `ROSEMARY_BACKUP_MONITOR_ENABLED=true` so `wake` automatically warns you in the dynamic section if no backup has succeeded for more than 48 hours.
3. **Remote backup HTTP endpoint is OFF by default (`ROSEMARY_BACKUP_ENDPOINT_ENABLED=false`)**:
   - `GET /api/backup/v1/snapshot` returns `404` unless you explicitly set `ROSEMARY_BACKUP_ENDPOINT_ENABLED=true` AND configure a dedicated `ROSEMARY_BACKUP_TOKEN` (>= 32 bytes, separate from `ROSEMARY_AUTH_TOKENS`). Keep it disabled whenever you have SSH/cron access on your VPS.

---

## Migrating Legacy OB (700+ Buckets)

Always run a Dry-Run preview first and inspect the conservative-dark review samples and anomalies before importing:

```bash
# 1. Dry-Run preview (read-only, zero DB changes)
rosemary migrate-ob --source /path/to/ob_export.json --dry-run

# 2. Execute low-cost resumable migration (rule-split default, <=800 chars zero LLM, 35-day summary cutoff)
rosemary migrate-ob --source /path/to/ob_export.json --split-mode rule
```

Re-running the exact same command is 100% idempotent via `idempotency_key = "ob_migrate:<ob_id>"`.
