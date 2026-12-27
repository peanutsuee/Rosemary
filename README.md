# Rosemary

English | [简体中文](README_ZH.md)

Local-first, white-box SQLite MCP memory library with strict light/dark isolation, natural-week summary ladders, Chinese hybrid search (BM25 + vector RRF + cross-topic associative `cues`), Phase 1.5 companion & multi-window collaboration tools, v1.1 companion-gated `/recall-hook` automatic surfacing, built-in binder-journal Web Dashboard, and single-container self-hosting.

See [DESIGN.md](DESIGN.md) for the full architecture specification and [PROMPT.md](PROMPT.md) for the LLM operating guide.

---

## Core Concepts & Capabilities

- **Three notebooks**:
  - `diary:YYYY-MM-DD`: Rolling daily journal anchored to **event occurrence time** (`occurred_start` + `recorded_tz`) and customizable `DAY_CUTOFF` (default `00:00`). Daily and weekly summaries strictly scan `diary` only and never mix in `topic` content.
  - `topic:<slug>`: Long-running projects/subjects with lightweight `category` (default `code`, plus `idea` / `personal`), `fixed_sensitivity` (`light` | `dark`, one-way dark ratchet), manual `archived` status, and automatic reactivation on new writes. Dark topics are completely invisible in `day`, `code`, and `include_dark=False` calls, and are surfaced in `wake(mode="night")`.
  - `boot:*`: Built-in startup context (`boot:profile` and `boot:rules` in `light` for `day`/`night`/`code`; `boot:code_rules` in `light` for `code`; `boot:intimate` isolated in `dark` for `night` only), plus optional light-only `boot:preferences` for zero-vector deterministic preference/taboo notes. All `boot:*` documents are protected against `mend(soft_delete)`.
- **Three `wake` modes (`day` / `night` / `code`)**:
  - `day` (default): Light-only startup view with zero dark existence leakage (no dark dates, dark topic names, dark bookmarks/reminders/postcards, or dark alert/truncated counts).
  - `night`: Full light+dark view including `boot:intimate`, merged `full` summaries, active dark topics directory, and light+dark bookmarks/reminders/postcards.
  - `code`: Clean coding view loading `boot:profile` + `boot:rules` + `boot:code_rules` + active light `category="code"` topics, concise 1-line `global` bookmarks, `code` bookmarks (with recent logs), and `code`-channel postcards, with zero daily chatter and zero dark leakage.
- **Complete 8 MCP tools (capped — irreversible `purge` is strictly CLI/human-only)**:
  - **Phase 1 (5 core tools)**:
    - `wake`: Read-only Prompt-Cache-friendly startup view (static prefix -> `---动态区---` -> dynamic suffix). MCP responses are strictly slimmed to `{"mode", "rendered_text", "truncated"}` with `lazy_seal=False` by default (REST `/api/v1/wake` retains the full payload). Includes a static summary boundary note ("compressed overview, verify originals via `leaf`"), actionable IDs on fallback snippets/bookmarks/reminders/postcards, explicit omission/truncation notices (today >10 fallbacks, dirty-day >5 / >160 chars, older bookmark logs, >5 pending conflicts, over-budget pruning limits), and optional `ROSEMARY_RESPONSE_SEAL` appended strictly to the end of `dynamic_text`.
    - `ink`: Write/append entries with immediate FTS5 indexing, `idempotency_key` (409 conflict guard hiding dark `existing_entry_id` from light callers), 5-minute `recent_window` dedup with explicit `dedup_reason`, `allow_duplicate=False`, and `quote_reminder` when non-verbatim segments contain paired Chinese quotes (consistent across fresh, idempotent, and recent-window replies).
    - `leaf`: Exact pagination over original entries, document catalogs, derivation status, and detected conflicts (`action`: `"get_doc"` | `"list_docs"` | `"get_entry"` | `"derivation_status"` | `"list_conflicts"` with `status`: `"pending"` / `"superseded"` / `"dismissed"` / `"all"`), strict per-action parameter allowlists (`400 unsupported_parameters`), always returning `occurred_start`, `recorded_tz`, `diary_date`, and `created_at`.
    - `recall`: Chinese hybrid BM25 (stopword-filtered, `OR` for colloquial queries) + vector RRF (fusing content and cross-topic `cues` vectors with per-model calibrated cosine floors and uncalibrated rerank-only fallback, permitting 0-recall; `embed_texts` runs outside SQLite read transactions with `math.sumprod`) plus weighted `mode="flashback"` (defaults to `diary` with `allow_resurface=1`, never forcing recent days when older records are absent). Returns `total`, true `total_matched`, `has_more`, per-hit `author`, and optional `response_seal`.
    - `mend`: Strict `patch_entry`, `edit_entry`, `undo_entry` (re-runs wordlist and syncs light `boot` tokenizer), `set_sensitivity`, `set_resurface` (`allow_resurface` toggle), 30-day trash `soft_delete`, `restore`, `set_doc_status`, `supersede_part` (preserving `superseded_at` across rebuilds), `dismiss_conflict`, and `retry_derivation`. **Write paths default to `include_dark=False`** (pure-dark targets hidden as 404; mixed entries require `include_dark=True` for dark-touching edits). Four high-risk operations (dark->light declassification, dark segment removal/declassification in `edit_entry`/`undo_entry`, whole-doc `soft_delete(doc_id=...)`) enforce **two-stage preview + 300s one-shot `confirm_token`**. Rejects dual `entry_id` + `doc_id` on `soft_delete`/`restore`, bans `boot:*` soft-deletion, downgrades `author="user_quote"` to `"mixed"` on body edits with `quote_reminder`, and enforces strict per-action parameter allowlists. **Never exposes `purge`**.
  - **Phase 1.5 (3 companion & multi-window tools — all enforce strict per-action allowlists & write-path `include_dark=False` 404 isolation)**:
    - `bookmark`: Living status anchors (`since` auto `+1` across `DAY_CUTOFF` with >30-day stale reminder, `countdown` auto-collapsing after expiry, `ongoing`), concurrency-safe `append_log` persisted in `bookmark_logs` (latest 5 in `wake`; pass `bookmark(action="list", bookmark_id=...)` to inspect all untruncated visible `logs`; 600s short-window dedup when `idempotency_key` is omitted), scope isolation (`global` | `talk` | `code`), and `idempotency_key` 409 protection (auto-upgraded/dark-inherited retries succeed idempotently).
    - `remind`: Independent todos and scheduled/recurring reminders (`daily` / `weekly` / `monthly` / `yearly` / `every_n_days`) with persisted `anchor_due_at` preventing month-end (31st) / leap-day (Feb 29) drift across repeated completions; `complete` supports optional `idempotency_key` (preventing double-advance on retry), and repeat one-shot `complete` returns idempotently (`already_completed=True`); future/snoozed items stay out of `wake`.
    - `postcard`: Channel-isolated (`talk` / `code` / custom channels, case-normalized) cross-window handoff notes — append-only `write` with `idempotency_key`, 600s short-window dedup, and `quote_reminder`; read-only non-ephemeral `list`/`wake`; history-preserving `archive`.
- **Engineering & privacy guarantees**:
  - **Read/write light/dark isolation & one-way ratchet**: Single-transaction explicit-term hard floor across all write tools, automatic dark inheritance via `source_entry_id` + `sensitivity_links`, atomic zero-window summary sealing on `light -> dark`, zero dark ID leak across all `idempotency_key` conflicts, `export_markdown` stale `.md` cleanup + Windows reserved filename escaping, and retroactive one-way dark ratcheting across entries, topics, `bookmarks`, `bookmark_logs`, `reminders`, `postcards`, and `conflicts`.
  - **Dual-slot LLM & embedded single-container maintenance worker**: Optional separate LLM slots for gate/classification (`ROSEMARY_GATE_LLM_*`) and summary/chunking (`ROSEMARY_SUMMARY_LLM_*`, falling back to `ROSEMARY_LLM_*`). `rosemary serve` (strictly single-process uvicorn, never `--workers > 1`) runs an embedded daemon worker by default (`ROSEMARY_EMBEDDED_WORKER=true`, off in `create_app()` for clean tests) driving `DerivationWorker.drain()`, `seal_overdue_summaries`, `purge_expired_trash`, 30-day `purge_old_recall_logs`, and stale `running` job recovery (`>= 900s`), with mandatory log token redaction across `uvicorn.access`/`uvicorn.error`/`rosemary.access`.
  - **Dark external derivation boundary & dual-gate conflict detection**: `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION` (default `true`; set `false` to keep dark raw text strictly local with `rule_split`, local `full` summaries, no external dark embeddings, and no external dark hook gate). Background conflict detection uses dual-gate `same_fact` + `conflict` verification, configurable `ROSEMARY_CONFLICT_MIN_SIMILARITY=0.68`, and isolated error handling so failures never block `derive_entry`; JSON parsing strips reasoning `<think>...</think>` blocks.
  - **Summary stale-write protection (`source_hash`) & unfinished-week guard**: Both `day` and `week` summaries on both `light` and `full` tracks re-verify `source_hash` inside `BEGIN IMMEDIATE` before committing; unfinished natural weeks are never sealed, and any stale day during week rollup aborts and requeues cleanly.
  - **SQLite startup, read locks & migrations**: Enables `WAL` and probes FTS5 once in `init_db()`, enforces `PRAGMA query_only = ON` on `read_conn()`, serializes writes via `BEGIN IMMEDIATE`, and maintains smooth zero-loss migrations up to **`PRAGMA user_version = 6`** (`v5`: `reminders.lead_days`; `v6`: `topic_entry_links`).
  - **Offline resilience**: `ink` persists raw text and indexes FTS5 in the same transaction so recent memories are immediately searchable even if external derivation models are unreachable.
- **Built-in Web Dashboard (`/` & `/dashboard`, single-process hosted, zero extra dependencies)**:
  - **Auth & strict light/dark isolation**: The static HTML shell (`/`, `/dashboard`, `/dashboard/assets/*`) is served without auth and opens with a 3D hardcover lock screen requiring a token from `ROSEMARY_AUTH_TOKENS`; all `/api/v1/dashboard/*` endpoints enforce Bearer / `?token=` auth and strict `include_dark` / `dark_only` isolation (Day mode has zero dark leakage; Night mode supports Light+Dark and Dark-only views).
  - **6 journal tabs + 3 top stickies + global search**:
    - *Daily*: Monthly calendar, sealed weekly summaries, 180-day `keep_longer` chronicle, day detail drawer with white-box editing (`cues`, `keep_longer`, `allow_resurface`), manual brush slicing / forced reslice, and manual diary-to-topic bucket linking (`topic_entry_links`).
    - *Buckets (`topic:*`)*: Create/edit/archive topic buckets and jump bidirectionally to linked diary days.
    - *People*: Interactive relationship constellation backed by `boot:people` / `boot:intimate` (zero-vector trigger words, no boot token overhead) plus diary mention lookups.
    - *Boot*: Inspect/edit `boot:*` sections, browse revision history, and soft-delete custom boot notes.
    - *Recall*: Date-filtered `recall_logs` viewer and live `/recall-hook` tester.
    - *Settings*: 30-day trash viewer with two-stage `confirm_token` physical purge, derivation queue monitor & retry, light/dark isolated Markdown ZIP export, visual OB legacy archive preview/commit, and persisted font-size / responsive mobile layout.
  - Top sticky popovers surface active **Bookmarks** (anchors), **Reminders** (with `lead_days`), and **Pending Conflicts**, alongside ID-prioritized global search.
- **Controlled auto-surfacing (v1.1 5-step `POST /recall-hook` & CC / TG hook templates)**:
  - Server pipeline: (1) deterministic zero-vector preference/taboo notes (`boot:preferences`, plus dark notes in `dark` mode); (2) short/coreferential query completion via `recent_turns`; (3) Top-12 broad hybrid retrieval (content + `cues`, strictly excluding `boot`/deleted/`superseded`/`allow_resurface=0`/recent days/unauthorized dark, plus pure-regex explicit past-date supplement <=1 item); (4) companion LLM gate (`ROSEMARY_RECALL_HOOK_GATE_ENABLED=true`, `temp=0`, 6s timeout with safe fallback); (5) per-item truncation (`max_chars_per_item=120`) with explicit `[节选 shown/orig字]` markers, provenance tags (`[原话/...]` strictly for `is_verbatim` or non-`llm_split` `user_quote`, `[llm_split/...]` for rewritten parts), anti-paraphrase notice, and non-blocking `recall_logs` recording (`GET /api/v1/recall-logs`).
  - Ready-to-use templates in [`examples/hooks/claude_code_recall_hook.py`](examples/hooks/claude_code_recall_hook.py) and [`examples/hooks/telegram_bridge_recall_hook.py`](examples/hooks/telegram_bridge_recall_hook.py).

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

HTTP, Web Dashboard & MCP endpoints (API/MCP protected by `Authorization: Bearer <token>` or `?token=<token>`):
- **Web Dashboard**: `http://<host>:8000/` or `http://<host>:8000/dashboard` (static shell is public; unlock with a token from `ROSEMARY_AUTH_TOKENS` to access `/api/v1/dashboard/*`)
- **MCP Streamable HTTP**: `http://<host>:8000/mcp` (set `ROSEMARY_MCP_STATELESS_HTTP=true` behind remote proxies or non-sticky MCP connectors)
- **MCP stdio**: `rosemary stdio`
- **Unified REST API**: `POST /api/v1/{wake,ink,leaf,recall,mend,bookmark,remind,postcard}`, `GET /api/v1/conflicts`, & `GET /api/v1/recall-logs`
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
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | Start single-process FastAPI HTTP + Web Dashboard (`/` & `/dashboard`) + `/mcp` + `/api/v1/*` + `/recall-hook` server (log redaction, `.backup_tmp/` cleanup, `ROSEMARY_MCP_STATELESS_HTTP`, embedded maintenance worker) |
| `rosemary stdio` | Run MCP server over stdio |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | Run async derivation & summary worker |
| `rosemary backup --output <path.db>` | Create verified hot SQLite snapshot (`VACUUM INTO` + `PRAGMA integrity_check`), update `last_backup_at`, print SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | Export light/dark separated Markdown trees (`<dir>/light/` and optional `<dir>/dark/`) |
| `rosemary purge --entry-id <id> --yes` | **Human-only** irreversible physical deletion of an entry and all derived rows (`--yes` required) |
| `rosemary gc-trash` | Permanently delete trash entries past 30-day `purge_after` |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | Rebuild part and `cues` embeddings for a new model with live BM25 fallback during transition (respects `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`) |
| `rosemary migrate-ob --source <path> [--dry-run] [--split-mode rule\|llm] [--skip-superseded] [--archive-topics \| --keep-topics-active] [--exclude-id <id>]` | Dry-Run and execute resumable OB bucket migration (`.obplain.tar` / extracted dir / `JSON` / `JSONL` / `SQLite`) |
| `rosemary seal-summaries` | Seal overdue past daily and natural-week summaries |

All commands accept `--db <path>` to override `ROSEMARY_DB_PATH`.

### Key Environment Variables (Full template in [`.env.example`](.env.example))

| Variable | Default | Description |
|---|---|---|
| `ROSEMARY_MCP_STATELESS_HTTP` | `false` | Enable stateless Streamable HTTP MCP (recommended `true` behind remote proxies/connectors) |
| `ROSEMARY_RESPONSE_SEAL` | `""` | Optional lightweight authenticity phrase (disabled when blank); appended strictly to end of `wake` `dynamic_text` and returned as `response_seal` on `recall` |
| `ROSEMARY_EMBEDDED_WORKER` | `true` | Run embedded maintenance worker inside `rosemary serve` (never use `--workers > 1`) |
| `ROSEMARY_GATE_LLM_*` / `ROSEMARY_SUMMARY_LLM_*` | `""` | Optional v1.1 dual-slot LLM overrides (gate & conflicts / summaries & chunking); fall back to `ROSEMARY_LLM_*` |
| `ROSEMARY_RECALL_HOOK_GATE_ENABLED` / `TIMEOUT_SECONDS` | `true` / `6.0` | Toggle `/recall-hook` companion LLM gate and hard timeout (safe fallback on timeout/error) |
| `ROSEMARY_MIN_VECTOR_SIMILARITY` | Per-model table | Optional explicit cosine floor override; defaults to built-in calibration table (uncalibrated models safely degrade to rerank-only) |
| `ROSEMARY_CONFLICT_DETECTION_ENABLED` / `MIN_SIMILARITY` | `true` / `0.68` | Toggle async dual-gate conflict detection and tune vector candidate threshold |
| `ROSEMARY_TRUSTED_PROXY_IPS` | `""` | Comma-separated trusted proxy IPs/CIDRs for `X-Forwarded-For` (blank ignores spoofable XFF) |

---

## Offline Retrieval Evaluation & Threshold Calibration

Evaluate BM25 hit rates, zero-recall negative queries, and embedding cosine percentiles (`p10`–`p95`) with [`scripts/eval_retrieval.py`](scripts/eval_retrieval.py) and [`examples/eval_queries.example.json`](examples/eval_queries.example.json):

```bash
python scripts/eval_retrieval.py
python scripts/eval_retrieval.py --db-path data/rosemary.db --queries my_eval.json
python scripts/eval_retrieval.py --mode embed --thresholds 0.35,0.45,0.55,0.65 --json
```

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

Always run a Dry-Run preview first and inspect the `boot_merge_plan`, conservative-dark review samples, and anomalies before importing:

```bash
# 1. Dry-Run preview (read-only, zero DB changes; natively supports .obplain.tar, extracted dir, JSON, JSONL, SQLite)
rosemary migrate-ob --source /path/to/backup.obplain.tar --dry-run

# 2. Execute low-cost resumable migration (rule-split default, <=800 chars zero LLM, 35-day summary cutoff;
#    auto-archives migrated topics for .obplain.tar/dir unless --keep-topics-active is passed; supports --exclude-id)
rosemary migrate-ob --source /path/to/backup.obplain.tar --split-mode rule
```

Re-running the exact same command is 100% idempotent via `idempotency_key = "ob_migrate:<ob_id>"` and resumes remaining un-embedded parts cleanly.
