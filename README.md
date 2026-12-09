# Rosemary

Local-first, white-box SQLite MCP memory library with strict light/dark isolation, natural-week summary ladders, Chinese hybrid search (BM25 + vector RRF), `/recall-hook` automatic surfacing, and single-container self-hosting.

See [DESIGN.md](DESIGN.md) for the full architecture specification and [PROMPT.md](PROMPT.md) for the LLM operating guide.

---

## Core Concepts

- **Three notebooks**:
  - `diary:YYYY-MM-DD`: Rolling daily journal anchored to **event occurrence time** (`occurred_start` + `recorded_tz`) and customizable `DAY_CUTOFF` (default `00:00`). Daily and weekly summaries strictly scan `diary` only and never mix in `topic` content.
  - `topic:<slug>`: Long-running projects/subjects with lightweight `category` (default `code`, plus `idea` / `personal`), `fixed_sensitivity` (`light` | `dark`, one-way dark ratchet), manual `archived` status, and automatic reactivation on new writes. Dark topics are completely invisible in `day`, `code`, and `include_dark=False` calls, and are surfaced in `wake(mode="night")`.
  - `boot:*`: Built-in startup context (`boot:profile` and `boot:rules` in `light` for `day`/`night`/`code`; `boot:code_rules` in `light` for `code`; `boot:intimate` isolated in `dark` for `night` only).
- **Three `wake` modes (`day` / `night` / `code`)**:
  - `day` (default): Light-only startup view with zero dark existence leakage (no dark dates, dark topic names, or dark alert counts).
  - `night`: Full light+dark view including `boot:intimate`, merged `full` summaries, and a directory of active dark topics (`slug`, `title`, `category`, `summary_hint`).
  - `code`: Clean coding view loading `boot:profile` + `boot:rules` + `boot:code_rules` + active light `category="code"` topics and code-channel postcards, with zero daily chatter and zero dark leakage.
- **5 Phase-1 MCP tools**: `wake`, `ink`, `leaf`, `recall`, `mend` (irreversible `purge` is strictly CLI/human-only).
- **Light/Dark isolation**: Default views are `light`-only with zero dark existence leakage, a single-transaction explicit-term hard floor, atomic zero-window summary sealing on `light -> dark`, and one-way sensitivity ratcheting.
- **Offline resilience**: `ink` persists raw text and indexes FTS5 in the same transaction so recent memories are immediately searchable even if derivation models are unreachable.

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

MCP endpoints:
- **Streamable HTTP**: `http://<host>:8000/mcp` (authenticate with `Authorization: Bearer <token>` or `?token=<token>`)
- **stdio**: `rosemary stdio`
- **Auto-surfacing hook**: `POST http://<host>:8000/recall-hook` (see `examples/hooks/` for Claude Code & Telegram bridge templates)
- **Health check**: `GET http://<host>:8000/health`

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
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | Start unified FastAPI HTTP + `/mcp` + `/recall-hook` server |
| `rosemary stdio` | Run MCP server over stdio |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | Run async derivation & summary worker |
| `rosemary backup --output <path.db>` | Create verified hot SQLite snapshot (`VACUUM INTO` + `PRAGMA integrity_check`), update `last_backup_at`, print SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | Export light/dark separated Markdown trees (`<dir>/light/` and optional `<dir>/dark/`) |
| `rosemary purge --entry-id <id> --yes` | **Human-only** irreversible physical deletion of an entry and all derived rows (`--yes` required) |
| `rosemary gc-trash` | Permanently delete trash entries past 30-day `purge_after` |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | Rebuild part embeddings for a new model with live BM25 fallback during transition |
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
   - Configure optional `BACKUP_ALERT_WEBHOOK` in `scripts/backup.sh` for instant failure notifications.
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
