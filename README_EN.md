# Rosemary

[简体中文](README.md) | English

> *"There's rosemary, that's for remembrance; pray, love, remember."* — William Shakespeare, *Hamlet*
>
> In the language of flowers, rosemary stands for remembrance. Rosemary isn't meant to be a cold database—it's a white-box, page-turning memory journal so your AI can truly remember you and your shared story.

Rosemary is an open-source, self-hosted long-term memory library for AI companions and assistants (via the MCP protocol). It organizes daily journals, long-running topics, people, and cross-session notes inside a binder-style journal you can open, read, and edit right in your browser—with strict separation between everyday and private memories, stored cleanly in a single SQLite file.

> To teach your AI how to use Rosemary well, see the operating handbook in [PROMPT.md](PROMPT.md). For architecture and design details, see [DESIGN.md](DESIGN.md).

| Day View (Everyday Chat) | Night View (Full Memory) |
| :---: | :---: |
| ![Rosemary Day Journal View](docs/images/dashboard-day.png) | ![Rosemary Night Journal View](docs/images/dashboard-night.png) |

---

## Highlights

1. **Binder-Journal Web Dashboard — Transparent & Editable**
   Open your browser to a hardcover-locked, loose-leaf journal that adapts cleanly to desktop and mobile. It includes **7 tabs**—**Daily** (monthly calendar, weekly summaries, 6-month milestone chronicle, and full day-detail editing), **Buckets** (long-running topics and projects), **People** (relationship constellation and linked diary mentions), **Postcards** (cross-window handoff notes), **Boot** (profile, rules, and preferences), **Recall** (auto-surfacing logs and live tester), and **Settings** (trash bin, background queue, Markdown export, and legacy data import)—plus **3 top sticky notes** (**Anchors / Reminders / Pending**) and global search. Everything your AI remembers or recalls stays visible and editable in plain sight.

2. **Strict Light/Dark Isolation + Clean Coding Mode**
   Three startup modes keep every context clean: `day` for everyday chat (private `night` memories are completely invisible—no dates, titles, reminders, or counts ever leak); `night` for the full picture including private notes and topics; and `code` for focused engineering work, loading only your core rules and coding projects without daily chatter.

3. **Natural Day/Week Summary Ladders + Controlled Auto-Surfacing**
   Past diaries roll up automatically into daily and weekly overviews so every new chat starts light on tokens while staying grounded in history, with exact originals one tool call away. Pair it with the auto-surfacing endpoint and hook templates so your AI naturally recalls relevant memories, people, or preferences mid-conversation without interrupting or fabricating details.

4. **Just 8 Focused MCP Tools**
   A compact, well-bounded toolset that models pick up quickly and use reliably. Full instructions and best practices live in [PROMPT.md](PROMPT.md):

   | Tool | What It Does |
   | :--- | :--- |
   | `wake` | Read-only startup context: core profile, recent day/week summaries, and active notes (`day` / `night` / `code`) |
   | `ink` | Write new diary entries, topic updates, or boot notes—immediately searchable on save |
   | `recall` | Search past memories via hybrid natural-language lookup, exact match, or a random flashback |
   | `leaf` | Read exact original entries or full documents, browse catalogs, inspect background status, and review conflicts |
   | `mend` | Patch wording, rewrite, undo, adjust light/dark sensitivity, move to trash, restore, or archive topics |
   | `bookmark` | Track ongoing status anchors (day counters, countdowns, active threads, and multi-window progress logs) |
   | `remind` | Manage to-dos and scheduled or recurring reminders (staying out of sight until due or gently previewed) |
   | `postcard` | Leave channel-scoped handoff notes across chat windows without disappearing after one read |

5. **Single-File SQLite Self-Hosting & 30-Day Trash Safety Net**
   Everything lives in one portable SQLite file for effortless backups and migration. When an AI deletes a memory, it goes to a 30-day trash bin where anything can be restored in one click; **permanent physical deletion is strictly human-only** (via the Web Settings page or CLI confirmation). You can also export clean Markdown archives split neatly into light and dark folders.

---

## 5-Minute Quick Start

> **Works locally with zero external APIs**: You don't need an external LLM or Embedding API to get started. Leave the model settings blank, set an access token, and Rosemary runs out of the box with local keyword search, rule-based summaries, and the full Web Dashboard. Whenever you want semantic search, richer summaries, and smart auto-surfacing filtering, plug in any OpenAI-compatible provider (DeepSeek, SiliconFlow, Gemini, OpenRouter, Ollama, etc.).

### Step 1: Start Rosemary

#### Option 1: Deploy on Railway (Easiest)

1. Import or deploy this repository on [Railway](https://railway.app/) (Railway automatically builds from the root [`Dockerfile`](Dockerfile)).
2. Add these core environment variables under **Variables**:
   - `ROSEMARY_AUTH_TOKENS`: **Required**. Your access token(s) (generate a long random string with `openssl rand -hex 32`; separate multiple tokens with commas).
   - `ROSEMARY_DB_PATH=/data/rosemary.db`: **Required**. Points to your persistent storage path.
   - `ROSEMARY_USER_TZ=Asia/Shanghai`: Set to your local IANA timezone (e.g., `America/New_York`, `Europe/London`, `Asia/Tokyo`).
   - `ROSEMARY_MCP_STATELESS_HTTP=true`: **Recommended for cloud hosting** so remote proxies and non-sticky MCP connectors stay reliable.
   - `PORT=8000`: The container listens on port `8000` by default (route your Railway public domain to `8000`).
3. **Attach a Persistent Volume**: Add a Volume to your Railway service mounted at **`/data`**. Without a mounted volume, redeploying the container will wipe your SQLite database.
4. Open your Railway domain in a browser and unlock the journal cover with your `ROSEMARY_AUTH_TOKENS` value.

#### Option 2: Single-Container Docker

```bash
cp .env.example .env
# Edit .env and set ROSEMARY_AUTH_TOKENS

docker build -t rosemary:latest .
docker run -d \
  --name rosemary \
  -p 8000:8000 \
  --env-file .env \
  -v rosemary_data:/data \
  rosemary:latest
```

#### Option 3: Local Python (3.11+)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env
# Edit .env and set ROSEMARY_AUTH_TOKENS (for local runs, set ROSEMARY_DB_PATH=data/rosemary.db)

rosemary serve --host 0.0.0.0 --port 8000
```

Once running, key endpoints are:
- **Web Dashboard**: `http://127.0.0.1:8000/` (or `/dashboard`)
- **Health Check**: `http://127.0.0.1:8000/health` (public, no sensitive data)
- **Remote MCP Endpoint**: `http://127.0.0.1:8000/mcp`

---

### Step 2: Connect Your AI

#### Method A: MCP Streamable HTTP (Recommended for Cloud / Remote Setups)

Point any MCP Streamable HTTP client to `/mcp`. Authentication supports two formats:
- **Recommended**: HTTP header `Authorization: Bearer <your-token>`
- **Fallback**: Query parameter `https://<your-domain>/mcp?token=<your-token>` for clients that cannot send custom headers

Example MCP JSON config:

```json
{
  "mcpServers": {
    "rosemary": {
      "url": "https://<your-domain>/mcp",
      "headers": {
        "Authorization": "Bearer <your-token>"
      }
    }
  }
}
```

> **Remote Hosting Tip**: When running on Railway, behind a reverse proxy, or with stateless MCP connectors, set `ROSEMARY_MCP_STATELESS_HTTP=true` on the server.

#### Method B: MCP stdio (Local Clients)

For local MCP clients that spawn a stdio server directly (such as Claude Desktop, Claude Code, or Cursor):

```json
{
  "mcpServers": {
    "rosemary": {
      "command": "rosemary",
      "args": ["stdio"],
      "env": {
        "ROSEMARY_DB_PATH": "/path/to/data/rosemary.db",
        "ROSEMARY_USER_TZ": "Asia/Shanghai"
      }
    }
  }
}
```

#### Don't Skip This: Give `PROMPT.md` to Your AI

After connecting MCP, add [**`PROMPT.md`**](PROMPT.md) to your AI's system prompt, project instructions, or custom skill. It is a concise field guide written directly for the model—covering when to call `wake`, how to log past-midnight conversations, how to keep light and dark memories separate, and how to avoid common mistakes.

---

## Advanced & Operations

Expand any section below for day-to-day self-hosting, encrypted backups, automatic memory surfacing, or legacy migration.

<details>
<summary><strong>Operations CLI Reference</strong></summary>

All subcommands accept `--db <path>` to override `ROSEMARY_DB_PATH`.

| Command | Description |
| :--- | :--- |
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | Start the single-process HTTP server (Web Dashboard, `/mcp`, REST API, `/recall-hook`, and embedded background worker) |
| `rosemary stdio` | Run the local MCP server over stdio |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | Manually process queued chunking, embedding, and summary jobs |
| `rosemary backup --output <path.db>` | Create a verified hot backup snapshot, update backup timestamp, and print its SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | Export memories as clean Markdown folders (`<dir>/light/` and optional `<dir>/dark/`) |
| `rosemary purge --entry-id <id> --yes` | **Human-only**: Permanently erase an entry and all derived traces (`--yes` required) |
| `rosemary gc-trash` | Permanently remove trash entries past the retention window (default 30 days) |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | Rebuild embeddings after switching models while keeping keyword search live |
| `rosemary migrate-ob --source <path> [--dry-run] [--split-mode rule\|llm]` | Preview or run resumable migration from a legacy OB archive |
| `rosemary seal-summaries [--force-days N]` | Manually seal overdue daily and natural-week summaries |

</details>

<details>
<summary><strong>Key Environment Variables (Full Template in <code>.env.example</code>)</strong></summary>

See [`.env.example`](.env.example) for the full annotated reference. Most commonly used settings:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ROSEMARY_DB_PATH` | `data/rosemary.db` | Path to the SQLite database file (`/data/rosemary.db` in Docker) |
| `ROSEMARY_AUTH_TOKENS` | empty | Access token(s), comma-separated for zero-downtime rotation |
| `ROSEMARY_USER_TZ` | `Asia/Shanghai` | User timezone for diary dates and reminders |
| `ROSEMARY_DAY_CUTOFF` | `00:00` | Daily boundary (`HH:MM`); night owls can set `03:00` or `04:00` |
| `ROSEMARY_TRASH_RETENTION_DAYS` | `30` | Days before soft-deleted memories are eligible for cleanup |
| `ROSEMARY_MCP_STATELESS_HTTP` | `false` | Stateless Streamable HTTP MCP mode; set `true` behind cloud proxies |
| `ROSEMARY_EMBEDDED_WORKER` | `true` | Run the built-in background worker inside `rosemary serve` (keep single-process; never use multiple workers) |
| `ROSEMARY_LLM_BASE_URL` / `API_KEY` / `MODEL` | empty | OpenAI-compatible LLM for summaries & chunking (leave blank for pure local rules) |
| `ROSEMARY_GATE_LLM_*` / `ROSEMARY_SUMMARY_LLM_*` | empty | Optional separate slots for filtering/conflict checks vs. summaries/chunking (falls back to `ROSEMARY_LLM_*`) |
| `ROSEMARY_EMBED_BASE_URL` / `API_KEY` / `MODEL` | empty | OpenAI-compatible Embedding model (leave blank for pure local keyword search) |
| `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION` | `true` | Allow sending dark text to external models; set `false` to keep dark raw text strictly local |
| `ROSEMARY_RECALL_HOOK_GATE_ENABLED` | `true` | Toggle the relevance filter gate on `/recall-hook` |
| `ROSEMARY_CONFLICT_DETECTION_ENABLED` | `true` | Toggle background factual conflict detection |
| `ROSEMARY_BACKUP_MONITOR_ENABLED` | `false` | Warn inside `wake` if no successful backup has run for 48 hours |
| `ROSEMARY_TRUSTED_PROXY_IPS` | empty | Trusted reverse-proxy IPs/CIDRs (empty ignores client-spoofable forwarding headers) |

</details>

<details>
<summary><strong>Hot Backups &amp; <code>age</code> Encryption Security</strong></summary>

> **Important**: Your Rosemary SQLite database stores both everyday and private memories. **Never copy a live `.db` file with `cp`**, and **never upload plaintext backups** to cloud drives or Git repositories.

1. **Recommended Setup: Local Hot Snapshot + `age` Public-Key Encryption**
   - Schedule [`scripts/backup.sh`](scripts/backup.sh) via `cron` or a `systemd` timer. It runs a safe hot snapshot, verifies database integrity, compresses with `gzip`, encrypts with your `age` public key, and uploads to a private repo, `rclone` remote, or local archive folder.
   - Generate your `age` keypair **offline** (`age-keygen -o rosemary-backup.key`):
     - Put **only the public key** (`AGE_RECIPIENT=age1...`) on your server.
     - **Never keep the private key on the server.** Store it offline in at least two separate locations (e.g., encrypted USB drive + password manager or paper backup).
2. **Test Recovery Monthly**
   ```bash
   age -d -i /offline/rosemary-backup.key rosemary-YYYYMMDDTHHMMSSZ.db.gz.age | gunzip > test-restore.db
   sqlite3 test-restore.db "PRAGMA integrity_check;"
   ```
   > **Restore Warning**: Before replacing your live database, **stop the Rosemary service first and delete any stale `.db-wal` and `.db-shm` files** so old journal frames are never replayed over the restored file.
3. **Remote Backup Endpoint**
   - `GET /api/backup/v1/snapshot` is disabled by default (`ROSEMARY_BACKUP_ENDPOINT_ENABLED=false`). Enable it only on SSH-less cloud platforms, paired with a dedicated `ROSEMARY_BACKUP_TOKEN` separate from `ROSEMARY_AUTH_TOKENS`.

</details>

<details>
<summary><strong>Auto-Surfacing Hook Templates (<code>examples/hooks/</code>)</strong></summary>

To let your AI surface relevant memories automatically before replying (without calling `recall` manually), connect your client to `POST /recall-hook` or start from the ready-made templates in [`examples/hooks/`](examples/hooks/):

- [**`claude_code_recall_hook.py`**](examples/hooks/claude_code_recall_hook.py): A `UserPromptSubmit` hook for Claude Code that skips heartbeats, slash commands, and short greetings, tracks recent turns per conversation and mode, and caches recently surfaced entries locally to prevent repetition.
- [**`telegram_bridge_recall_hook.py`**](examples/hooks/telegram_bridge_recall_hook.py): A helper for Telegram bridge bots with the same smart filtering plus optional low-probability diary flashbacks on casual greetings.

Both scripts are strictly **fail-open**: if the server times out, is unreachable, or lacks a token, they exit silently without blocking your chat. Common environment variables:
- `ROSEMARY_URL`: Rosemary server base URL (default `http://127.0.0.1:8000`)
- `ROSEMARY_TOKEN`: An access token from `ROSEMARY_AUTH_TOKENS`
- `ROSEMARY_RECALL_MODE`: `light` (default) or `dark`

See the top comments in each script for all options, and [`scripts/eval_retrieval.py`](scripts/eval_retrieval.py) if you want to tune retrieval thresholds offline.

</details>

<details>
<summary><strong>Migrating from Legacy OB Archives</strong></summary>

If you are moving from a legacy OB memory library, Rosemary natively reads `.obplain.tar` archives, extracted folders, `JSON`, `JSONL`, and `SQLite` exports via either the Web UI or CLI:

- **Option 1 (Easiest): Web Dashboard Import**
  Open the **Settings** tab in the journal, upload your legacy archive to preview the merge plan and light/dark classification, and commit once everything looks right.
- **Option 2: CLI Dry-Run & Resumable Import**
  ```bash
  # 1. Read-only Dry-Run preview (makes zero database changes)
  rosemary migrate-ob --source /path/to/backup.obplain.tar --dry-run

  # 2. Execute migration (low-cost rule splitting by default; safely resumable on re-run)
  rosemary migrate-ob --source /path/to/backup.obplain.tar --split-mode rule
  ```
  By default, migrated topic buckets from full archive bundles start archived (searchable via `recall` without cluttering `wake`). Pass `--keep-topics-active` to keep them active, or `--exclude-id <id>` to skip specific entries.

</details>

---

## Further Reading

- [PROMPT.md](PROMPT.md) — Concise 8-tool operating handbook for your AI (recommended for system prompts or skills)
- [DESIGN.md](DESIGN.md) — Full architecture specification, isolation model, and schema design
- [.env.example](.env.example) — Complete annotated environment configuration template
