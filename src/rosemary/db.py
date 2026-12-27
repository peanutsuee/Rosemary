"""SQLite database management and schema initialization for Rosemary."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from rosemary.time_utils import DEFAULT_TZ, now_iso

CURRENT_SCHEMA_VERSION = 6

SCHEMA_STATEMENTS: tuple[str, ...] = (
    # 1. documents
    """
    CREATE TABLE IF NOT EXISTS documents (
        id                 TEXT PRIMARY KEY,
        doc_type           TEXT NOT NULL CHECK (doc_type IN ('diary', 'topic', 'boot')),
        slug               TEXT UNIQUE,
        title              TEXT NOT NULL,
        summary_hint       TEXT,
        category           TEXT DEFAULT 'code',
        boot_profiles_json TEXT,
        fixed_sensitivity  TEXT CHECK (fixed_sensitivity IN ('light', 'dark')),
        diary_date         TEXT,
        status             TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
        deleted_at         TEXT,
        purge_after        TEXT,
        created_at         TEXT NOT NULL,
        updated_at         TEXT NOT NULL,
        CHECK (doc_type != 'boot' OR fixed_sensitivity IS NOT NULL)
    )
    """,
    # 2. entries
    """
    CREATE TABLE IF NOT EXISTS entries (
        id                  TEXT PRIMARY KEY,
        doc_id              TEXT NOT NULL REFERENCES documents(id),
        seq                 INTEGER NOT NULL,
        idempotency_key     TEXT UNIQUE,
        content_sha256      TEXT NOT NULL,
        window_id           TEXT,
        occurred_start      TEXT NOT NULL,
        occurred_end        TEXT,
        recorded_tz         TEXT NOT NULL,
        author              TEXT NOT NULL CHECK (author IN ('user_quote', 'assistant', 'human_edit', 'mixed')),
        raw_segments_json   TEXT NOT NULL,
        has_dark            INTEGER NOT NULL DEFAULT 0 CHECK (has_dark IN (0, 1)),
        allow_resurface     INTEGER NOT NULL DEFAULT 1 CHECK (allow_resurface IN (0, 1)),
        version             INTEGER NOT NULL DEFAULT 1,
        derivation_status   TEXT NOT NULL DEFAULT 'pending' CHECK (derivation_status IN ('pending', 'running', 'ready', 'failed', 'skipped')),
        derivation_attempts INTEGER NOT NULL DEFAULT 0,
        derivation_error    TEXT,
        meta_json           TEXT,
        deleted_at          TEXT,
        purge_after         TEXT,
        created_at          TEXT NOT NULL,
        updated_at          TEXT NOT NULL,
        UNIQUE (doc_id, seq)
    )
    """,
    # 3. entry_revisions
    """
    CREATE TABLE IF NOT EXISTS entry_revisions (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_id          TEXT NOT NULL REFERENCES entries(id),
        version           INTEGER NOT NULL,
        raw_segments_json TEXT NOT NULL,
        reason            TEXT,
        created_at        TEXT NOT NULL
    )
    """,
    # 4. parts
    """
    CREATE TABLE IF NOT EXISTS parts (
        id                    TEXT PRIMARY KEY,
        entry_id              TEXT NOT NULL REFERENCES entries(id),
        doc_id                TEXT NOT NULL REFERENCES documents(id),
        seg_id                TEXT NOT NULL,
        part_index            INTEGER NOT NULL,
        source                TEXT NOT NULL CHECK (source IN ('raw_fallback', 'verbatim_bypass', 'llm_split', 'rule_split')),
        content               TEXT NOT NULL,
        sensitivity           TEXT NOT NULL CHECK (sensitivity IN ('light', 'dark')),
        is_verbatim           INTEGER NOT NULL DEFAULT 0 CHECK (is_verbatim IN (0, 1)),
        is_playful            INTEGER NOT NULL DEFAULT 0 CHECK (is_playful IN (0, 1)),
        keep_longer           INTEGER NOT NULL DEFAULT 0 CHECK (keep_longer IN (0, 1)),
        allow_resurface       INTEGER NOT NULL DEFAULT 1 CHECK (allow_resurface IN (0, 1)),
        cues_json             TEXT,
        superseded_at         TEXT,
        superseded_by_part_id TEXT,
        supersede_reason      TEXT,
        deleted_at            TEXT,
        created_at            TEXT NOT NULL
    )
    """,
    # 5a. parts_fts (FTS5 unicode61)
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS parts_fts USING fts5(
        part_id UNINDEXED,
        tokens,
        tokenize='unicode61'
    )
    """,
    # 5b. part_embeddings
    """
    CREATE TABLE IF NOT EXISTS part_embeddings (
        part_id    TEXT NOT NULL REFERENCES parts(id),
        model_name TEXT NOT NULL,
        dim        INTEGER NOT NULL,
        vector     BLOB NOT NULL,
        PRIMARY KEY (part_id, model_name)
    )
    """,
    # 5c. part_cue_embeddings (v1.1 lightweight side table for cross-topic cue vectors)
    """
    CREATE TABLE IF NOT EXISTS part_cue_embeddings (
        part_id    TEXT NOT NULL REFERENCES parts(id),
        cue_index  INTEGER NOT NULL,
        model_name TEXT NOT NULL,
        dim        INTEGER NOT NULL,
        vector     BLOB NOT NULL,
        PRIMARY KEY (part_id, cue_index, model_name)
    )
    """,
    # 5d. recall_logs (v1.1 lightweight observability log; 0-recall always recorded)
    """
    CREATE TABLE IF NOT EXISTS recall_logs (
        id                     INTEGER PRIMARY KEY AUTOINCREMENT,
        mode                   TEXT NOT NULL CHECK (mode IN ('light', 'dark')),
        query_preview          TEXT NOT NULL,
        effective_query        TEXT,
        candidate_count        INTEGER NOT NULL DEFAULT 0,
        gate_used              INTEGER NOT NULL DEFAULT 0,
        gate_status            TEXT NOT NULL,
        pref_hits_count        INTEGER NOT NULL DEFAULT 0,
        selected_count         INTEGER NOT NULL DEFAULT 0,
        selected_part_ids_json TEXT,
        zero_reason            TEXT,
        latency_ms             INTEGER NOT NULL DEFAULT 0,
        created_at             TEXT NOT NULL
    )
    """,
    # 6. summaries
    """
    CREATE TABLE IF NOT EXISTS summaries (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        granularity     TEXT NOT NULL CHECK (granularity IN ('day', 'week')),
        period_key      TEXT NOT NULL,
        track           TEXT NOT NULL CHECK (track IN ('light', 'full')),
        fine_text       TEXT,
        coarse_text     TEXT,
        key_points_json TEXT,
        status          TEXT NOT NULL CHECK (status IN ('draft', 'sealed', 'dirty', 'failed')),
        source_hash     TEXT,
        entry_count     INTEGER NOT NULL DEFAULT 0,
        updated_at      TEXT NOT NULL,
        UNIQUE (granularity, period_key, track)
    )
    """,
    # 7a. bookmarks
    """
    CREATE TABLE IF NOT EXISTS bookmarks (
        id              TEXT PRIMARY KEY,
        idempotency_key TEXT UNIQUE,
        title           TEXT NOT NULL,
        kind            TEXT NOT NULL CHECK (kind IN ('since', 'countdown', 'ongoing')),
        scope           TEXT NOT NULL DEFAULT 'global' CHECK (scope IN ('global', 'talk', 'code')),
        anchor_date     TEXT,
        expires_at      TEXT,
        sensitivity     TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
        source_entry_id TEXT REFERENCES entries(id),
        closed_at       TEXT,
        updated_at      TEXT NOT NULL
    )
    """,
    # 7a-2. bookmark_logs (append-only progress logs for multi-window bookmarks)
    """
    CREATE TABLE IF NOT EXISTS bookmark_logs (
        id              TEXT PRIMARY KEY,
        bookmark_id     TEXT NOT NULL REFERENCES bookmarks(id),
        idempotency_key TEXT UNIQUE,
        content         TEXT NOT NULL,
        sensitivity     TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
        source_entry_id TEXT REFERENCES entries(id),
        window_id       TEXT,
        created_at      TEXT NOT NULL
    )
    """,
    # 7b. reminders
    """
    CREATE TABLE IF NOT EXISTS reminders (
        id                        TEXT PRIMARY KEY,
        idempotency_key           TEXT UNIQUE,
        title                     TEXT NOT NULL,
        notes                     TEXT,
        due_at                    TEXT,
        anchor_due_at             TEXT,
        recurrence                TEXT CHECK (recurrence IN ('daily', 'weekly', 'monthly', 'yearly', 'every_n_days')),
        recurrence_interval       INTEGER,
        lead_days                 INTEGER NOT NULL DEFAULT 0 CHECK (lead_days >= 0),
        sensitivity               TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
        source_entry_id           TEXT REFERENCES entries(id),
        completed_at              TEXT,
        snoozed_until             TEXT,
        last_complete_key         TEXT,
        last_complete_result_json TEXT,
        deleted_at                TEXT,
        updated_at                TEXT NOT NULL
    )
    """,
    # 7c. postcards
    """
    CREATE TABLE IF NOT EXISTS postcards (
        id              TEXT PRIMARY KEY,
        idempotency_key TEXT UNIQUE,
        channel         TEXT NOT NULL,
        content         TEXT NOT NULL,
        sensitivity     TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
        source_entry_id TEXT REFERENCES entries(id),
        archived_at     TEXT,
        created_at      TEXT NOT NULL
    )
    """,
    # 7d. conflicts
    """
    CREATE TABLE IF NOT EXISTS conflicts (
        id               TEXT PRIMARY KEY,
        new_part_id      TEXT NOT NULL REFERENCES parts(id),
        existing_part_id TEXT NOT NULL REFERENCES parts(id),
        evidence         TEXT,
        sensitivity      TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
        status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'superseded', 'dismissed')),
        created_at       TEXT NOT NULL
    )
    """,
    # 7e. sensitivity_links
    """
    CREATE TABLE IF NOT EXISTS sensitivity_links (
        source_type TEXT NOT NULL,
        source_id   TEXT NOT NULL,
        target_type TEXT NOT NULL,
        target_id   TEXT NOT NULL,
        PRIMARY KEY (source_type, source_id, target_type, target_id)
    )
    """,
    # 8. jobs
    """
    CREATE TABLE IF NOT EXISTS jobs (
        id           TEXT PRIMARY KEY,
        job_type     TEXT NOT NULL,
        dedup_key    TEXT UNIQUE,
        payload_json TEXT NOT NULL,
        priority     INTEGER NOT NULL DEFAULT 1,
        status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'done', 'failed')),
        attempts     INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        next_run_at  TEXT NOT NULL,
        last_error   TEXT,
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL
    )
    """,
    # 9. system_meta (backup monitor metadata, runtime checkpoints, etc.)
    """
    CREATE TABLE IF NOT EXISTS system_meta (
        key        TEXT PRIMARY KEY,
        value      TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    # 10. topic_entry_links (v6 manual diary-to-topic bucket links)
    """
    CREATE TABLE IF NOT EXISTS topic_entry_links (
        topic_doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        entry_id     TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
        created_at   TEXT NOT NULL,
        PRIMARY KEY (topic_doc_id, entry_id)
    )
    """,
)

INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_documents_type_date ON documents(doc_type, diary_date)",
    "CREATE INDEX IF NOT EXISTS idx_documents_type_status_del ON documents(doc_type, status, deleted_at)",
    "CREATE INDEX IF NOT EXISTS idx_documents_topic_cat_sens ON documents(doc_type, status, category, fixed_sensitivity, deleted_at)",
    "CREATE INDEX IF NOT EXISTS idx_entries_doc_sha_created ON entries(doc_id, content_sha256, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_entries_derivation_status ON entries(derivation_status)",
    "CREATE INDEX IF NOT EXISTS idx_entries_deleted_purge ON entries(deleted_at, purge_after)",
    "CREATE INDEX IF NOT EXISTS idx_entries_occurred_start ON entries(occurred_start)",
    "CREATE INDEX IF NOT EXISTS idx_entry_revisions_entry_ver ON entry_revisions(entry_id, version)",
    "CREATE INDEX IF NOT EXISTS idx_parts_entry_id ON parts(entry_id)",
    "CREATE INDEX IF NOT EXISTS idx_parts_doc_sens_del ON parts(doc_id, sensitivity, deleted_at)",
    "CREATE INDEX IF NOT EXISTS idx_parts_keep_longer ON parts(keep_longer, deleted_at)",
    "CREATE INDEX IF NOT EXISTS idx_part_cue_embeddings_model ON part_cue_embeddings(model_name, part_id)",
    "CREATE INDEX IF NOT EXISTS idx_recall_logs_created ON recall_logs(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_recall_logs_mode_created ON recall_logs(mode, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_summaries_lookup ON summaries(granularity, track, status, period_key)",
    "CREATE INDEX IF NOT EXISTS idx_bookmarks_active ON bookmarks(closed_at, scope, sensitivity)",
    "CREATE INDEX IF NOT EXISTS idx_bookmark_logs_bm_created ON bookmark_logs(bookmark_id, created_at, id)",
    "CREATE INDEX IF NOT EXISTS idx_bookmark_logs_source ON bookmark_logs(source_entry_id)",
    "CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(deleted_at, completed_at, due_at)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_reminders_last_complete_key ON reminders(last_complete_key) WHERE last_complete_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_postcards_channel ON postcards(channel, archived_at, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_conflicts_status ON conflicts(status, sensitivity)",
    "CREATE INDEX IF NOT EXISTS idx_sensitivity_links_source ON sensitivity_links(source_type, source_id)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_schedule ON jobs(status, priority, next_run_at)",
    "CREATE INDEX IF NOT EXISTS idx_topic_entry_links_entry ON topic_entry_links(entry_id)",
    "CREATE INDEX IF NOT EXISTS idx_topic_entry_links_topic ON topic_entry_links(topic_doc_id)",
)


@dataclass(frozen=True)
class DefaultBootDoc:
    slug: str
    title: str
    fixed_sensitivity: str
    boot_profiles: tuple[str, ...]


DEFAULT_BOOT_DOCS: tuple[DefaultBootDoc, ...] = (
    DefaultBootDoc(
        slug="boot:profile",
        title="基本资料",
        fixed_sensitivity="light",
        boot_profiles=("day", "night", "code"),
    ),
    DefaultBootDoc(
        slug="boot:rules",
        title="相处习惯与规矩",
        fixed_sensitivity="light",
        boot_profiles=("day", "night", "code"),
    ),
    DefaultBootDoc(
        slug="boot:code_rules",
        title="写代码规矩",
        fixed_sensitivity="light",
        boot_profiles=("code",),
    ),
    DefaultBootDoc(
        slug="boot:intimate",
        title="私密与亲密偏好",
        fixed_sensitivity="dark",
        boot_profiles=("night",),
    ),
)


class Database:
    """SQLite database wrapper enforcing WAL, foreign keys, and BEGIN IMMEDIATE write transactions."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        user_tz: str = DEFAULT_TZ,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path: str | Path = ":memory:" if self._is_memory else Path(db_path)
        self.user_tz = user_tz
        self.busy_timeout_ms = busy_timeout_ms
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock = threading.RLock()

        if not self._is_memory:
            assert isinstance(self.db_path, Path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _open_connection(self, *, read_only: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
        conn.execute("PRAGMA foreign_keys = ON")
        if read_only:
            conn.execute("PRAGMA query_only = ON")
        elif not self._is_memory:
            conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _get_memory_conn(self) -> sqlite3.Connection:
        if self._memory_conn is None:
            self._memory_conn = self._open_connection(read_only=False)
        return self._memory_conn

    def close(self) -> None:
        """Close any persistent in-memory connection."""
        with self._memory_lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection inside an explicit BEGIN IMMEDIATE transaction.

        Commits on normal exit and rolls back on exception.
        """
        if self._is_memory:
            with self._memory_lock:
                conn = self._get_memory_conn()
                conn.execute("PRAGMA query_only = OFF")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                else:
                    if conn.in_transaction:
                        conn.execute("COMMIT")
            return

        conn = self._open_connection(read_only=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT")
        finally:
            conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only SQLite connection (`PRAGMA query_only = ON`)."""
        if self._is_memory:
            with self._memory_lock:
                conn = self._get_memory_conn()
                conn.execute("PRAGMA query_only = ON")
                try:
                    yield conn
                finally:
                    conn.execute("PRAGMA query_only = OFF")
            return

        conn = self._open_connection(read_only=True)
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _check_fts5_available(conn: sqlite3.Connection) -> None:
        """Explicitly probe SQLite FTS5 availability; raise a clear RuntimeError if missing."""
        try:
            conn.execute("CREATE VIRTUAL TABLE temp._rosemary_fts5_probe USING fts5(x)")
            conn.execute("DROP TABLE temp._rosemary_fts5_probe")
        except sqlite3.Error as exc:
            raise RuntimeError(
                "SQLite FTS5 extension is required by Rosemary but is not available "
                "in this Python/SQLite runtime."
            ) from exc

    @staticmethod
    def _migrate_to_v2(conn: sqlite3.Connection, *, now_str: str) -> None:
        """Migrate legacy Phase-1 schema (v0/v1) to v2: bookmark_logs split + 1.5 idempotency_key."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bookmark_logs (
                id              TEXT PRIMARY KEY,
                bookmark_id     TEXT NOT NULL REFERENCES bookmarks(id),
                idempotency_key TEXT UNIQUE,
                content         TEXT NOT NULL,
                sensitivity     TEXT NOT NULL DEFAULT 'light' CHECK (sensitivity IN ('light', 'dark')),
                source_entry_id TEXT REFERENCES entries(id),
                window_id       TEXT,
                created_at      TEXT NOT NULL
            )
            """
        )

        bm_cols = {row["name"] for row in conn.execute("PRAGMA table_info(bookmarks)").fetchall()}
        if "logs_json" in bm_cols:
            bm_rows = conn.execute(
                """
                SELECT id, sensitivity, source_entry_id, logs_json, updated_at
                FROM bookmarks
                WHERE logs_json IS NOT NULL
                  AND TRIM(logs_json) != ''
                  AND TRIM(logs_json) != '[]'
                """
            ).fetchall()
            for row in bm_rows:
                try:
                    parsed = json.loads(row["logs_json"])
                except (TypeError, ValueError):
                    continue
                if not isinstance(parsed, list):
                    continue
                for item in parsed:
                    if isinstance(item, dict):
                        content = str(item.get("content") or item.get("text") or "").strip()
                        if not content:
                            continue
                        created_at = str(
                            item.get("created_at") or item.get("ts") or row["updated_at"] or now_str
                        )
                        raw_wid = item.get("window_id")
                        window_id = str(raw_wid).strip() if isinstance(raw_wid, str) and raw_wid.strip() else None
                        item_sens = item.get("sensitivity")
                        log_sens = "dark" if (row["sensitivity"] == "dark" or item_sens == "dark") else "light"
                    else:
                        content = str(item).strip()
                        if not content:
                            continue
                        created_at = str(row["updated_at"] or now_str)
                        window_id = None
                        log_sens = "dark" if row["sensitivity"] == "dark" else "light"

                    log_id = f"bml_{uuid.uuid4().hex[:16]}"
                    conn.execute(
                        """
                        INSERT INTO bookmark_logs (
                            id, bookmark_id, idempotency_key, content, sensitivity,
                            source_entry_id, window_id, created_at
                        )
                        VALUES (?, ?, NULL, ?, ?, ?, ?, ?)
                        """,
                        (
                            log_id,
                            row["id"],
                            content,
                            log_sens,
                            row["source_entry_id"],
                            window_id,
                            created_at,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO sensitivity_links (source_type, source_id, target_type, target_id)
                        VALUES ('bookmark', ?, 'bookmark_log', ?)
                        """,
                        (row["id"], log_id),
                    )
            conn.execute("ALTER TABLE bookmarks DROP COLUMN logs_json")

        for table in ("bookmarks", "reminders", "postcards"):
            cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if "idempotency_key" not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN idempotency_key TEXT")
                conn.execute(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{table}_idempotency_key "
                    f"ON {table}(idempotency_key) WHERE idempotency_key IS NOT NULL"
                )

    @staticmethod
    def _migrate_to_v3(conn: sqlite3.Connection) -> None:
        """Smoothly migrate schema v2 -> v3 with zero data loss.

        Only uses `ALTER TABLE ... ADD COLUMN ... DEFAULT ...` and `CREATE TABLE IF NOT EXISTS`.
        Never alters `part_embeddings` primary key.
        """
        entry_cols = {row["name"] for row in conn.execute("PRAGMA table_info(entries)").fetchall()}
        if "allow_resurface" not in entry_cols:
            conn.execute(
                "ALTER TABLE entries ADD COLUMN allow_resurface INTEGER NOT NULL DEFAULT 1 "
                "CHECK (allow_resurface IN (0, 1))"
            )

        part_cols = {row["name"] for row in conn.execute("PRAGMA table_info(parts)").fetchall()}
        if "allow_resurface" not in part_cols:
            conn.execute(
                "ALTER TABLE parts ADD COLUMN allow_resurface INTEGER NOT NULL DEFAULT 1 "
                "CHECK (allow_resurface IN (0, 1))"
            )
        if "cues_json" not in part_cols:
            conn.execute("ALTER TABLE parts ADD COLUMN cues_json TEXT")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS part_cue_embeddings (
                part_id    TEXT NOT NULL REFERENCES parts(id),
                cue_index  INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                dim        INTEGER NOT NULL,
                vector     BLOB NOT NULL,
                PRIMARY KEY (part_id, cue_index, model_name)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recall_logs (
                id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                mode                   TEXT NOT NULL CHECK (mode IN ('light', 'dark')),
                query_preview          TEXT NOT NULL,
                effective_query        TEXT,
                candidate_count        INTEGER NOT NULL DEFAULT 0,
                gate_used              INTEGER NOT NULL DEFAULT 0,
                gate_status            TEXT NOT NULL,
                pref_hits_count        INTEGER NOT NULL DEFAULT 0,
                selected_count         INTEGER NOT NULL DEFAULT 0,
                selected_part_ids_json TEXT,
                zero_reason            TEXT,
                latency_ms             INTEGER NOT NULL DEFAULT 0,
                created_at             TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def _migrate_to_v4(conn: sqlite3.Connection) -> None:
        """Smoothly migrate schema v3 -> v4 with zero data loss.

        Adds `anchor_due_at`, `last_complete_key`, and `last_complete_result_json` to `reminders`,
        backfills `anchor_due_at` for existing recurring reminders, and adds the partial unique index.
        """
        rem_cols = {row["name"] for row in conn.execute("PRAGMA table_info(reminders)").fetchall()}
        if "anchor_due_at" not in rem_cols:
            conn.execute("ALTER TABLE reminders ADD COLUMN anchor_due_at TEXT")
        if "last_complete_key" not in rem_cols:
            conn.execute("ALTER TABLE reminders ADD COLUMN last_complete_key TEXT")
        if "last_complete_result_json" not in rem_cols:
            conn.execute("ALTER TABLE reminders ADD COLUMN last_complete_result_json TEXT")

        conn.execute(
            """
            UPDATE reminders
            SET anchor_due_at = due_at
            WHERE recurrence IS NOT NULL
              AND anchor_due_at IS NULL
              AND due_at IS NOT NULL
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_reminders_last_complete_key
            ON reminders(last_complete_key)
            WHERE last_complete_key IS NOT NULL
            """
        )

    @staticmethod
    def _migrate_to_v5(conn: sqlite3.Connection) -> None:
        """Smoothly migrate schema v4 -> v5 with zero data loss.

        Adds `lead_days` to `reminders` for advance wake surfacing.
        """
        rem_cols = {row["name"] for row in conn.execute("PRAGMA table_info(reminders)").fetchall()}
        if "lead_days" not in rem_cols:
            conn.execute(
                "ALTER TABLE reminders ADD COLUMN lead_days INTEGER NOT NULL DEFAULT 0 "
                "CHECK (lead_days >= 0)"
            )

    @staticmethod
    def _migrate_to_v6(conn: sqlite3.Connection) -> None:
        """Smoothly migrate schema v5 -> v6 with zero data loss.

        Adds `topic_entry_links` table for manual diary-to-topic bucket links.
        """
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS topic_entry_links (
                topic_doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                entry_id     TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
                created_at   TEXT NOT NULL,
                PRIMARY KEY (topic_doc_id, entry_id)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_topic_entry_links_entry ON topic_entry_links(entry_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_topic_entry_links_topic ON topic_entry_links(topic_doc_id)"
        )

    def init_db(self) -> None:
        """Idempotently enable WAL once, probe FTS5, run PRAGMA user_version migrations, indexes, and default boot docs."""
        if not self._is_memory:
            wal_conn = self._open_connection(read_only=False)
            try:
                wal_conn.execute("PRAGMA journal_mode = WAL")
            finally:
                wal_conn.close()

        ts = now_iso(self.user_tz)
        with self.write_tx() as conn:
            self._check_fts5_available(conn)

            current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])

            if current_version < 1:
                for stmt in SCHEMA_STATEMENTS:
                    conn.execute(stmt)

                # Idempotent migration for existing databases missing documents.category
                doc_cols = {row["name"] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
                if "category" not in doc_cols:
                    conn.execute("ALTER TABLE documents ADD COLUMN category TEXT DEFAULT 'code'")
                    conn.execute("UPDATE documents SET category = NULL WHERE doc_type IN ('diary', 'boot')")

                conn.execute("PRAGMA user_version = 1")
                current_version = 1

            if current_version < 2:
                self._migrate_to_v2(conn, now_str=ts)
                conn.execute("PRAGMA user_version = 2")
                current_version = 2

            if current_version < 3:
                self._migrate_to_v3(conn)
                conn.execute("PRAGMA user_version = 3")
                current_version = 3

            if current_version < 4:
                self._migrate_to_v4(conn)
                conn.execute("PRAGMA user_version = 4")
                current_version = 4

            if current_version < 5:
                self._migrate_to_v5(conn)
                conn.execute("PRAGMA user_version = 5")
                current_version = 5

            if current_version < 6:
                self._migrate_to_v6(conn)
                conn.execute("PRAGMA user_version = 6")
                current_version = 6

            for idx_stmt in INDEX_STATEMENTS:
                conn.execute(idx_stmt)
            for boot_doc in DEFAULT_BOOT_DOCS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO documents (
                        id, doc_type, slug, title, summary_hint, category,
                        boot_profiles_json, fixed_sensitivity, diary_date,
                        status, deleted_at, purge_after, created_at, updated_at
                    )
                    VALUES (?, 'boot', ?, ?, NULL, NULL, ?, ?, NULL, 'active', NULL, NULL, ?, ?)
                    """,
                    (
                        boot_doc.slug,
                        boot_doc.slug,
                        boot_doc.title,
                        json.dumps(list(boot_doc.boot_profiles), ensure_ascii=False),
                        boot_doc.fixed_sensitivity,
                        ts,
                        ts,
                    ),
                )
