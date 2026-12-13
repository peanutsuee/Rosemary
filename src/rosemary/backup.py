"""Hot SQLite backup utilities strictly using VACUUM INTO + PRAGMA integrity_check."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from rosemary.db import Database
from rosemary.errors import RosemaryError

if TYPE_CHECKING:
    from rosemary.service import RosemaryService

_HASH_CHUNK_SIZE = 65536


class BackupError(RosemaryError):
    """Raised when SQLite hot snapshot creation or verification fails."""

    default_code = "backup_failed"
    default_status_code = 500


@dataclass(frozen=True)
class SnapshotArtifact:
    """Verified temporary SQLite snapshot metadata."""

    path: Path
    sha256: str
    size_bytes: int
    last_backup_at: str | None = None


def safe_unlink(path: Path | str | None) -> None:
    """Best-effort delete of a temporary file, ignoring missing files."""
    if path is None:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        return


def iter_snapshot_and_cleanup(
    artifact_path: Path | str,
    *,
    chunk_size: int = _HASH_CHUNK_SIZE,
    on_complete: Callable[[], None] | None = None,
) -> Iterator[bytes]:
    """Stream snapshot bytes from disk and guarantee cleanup in `finally`.

    `on_complete` (e.g. `service.record_backup_success`) is invoked ONLY when
    the entire snapshot stream reaches EOF cleanly. Aborted or interrupted
    transfers still unlink the temporary file but never trigger `on_complete`.
    """
    completed = False
    try:
        with open(artifact_path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        completed = True
    finally:
        safe_unlink(artifact_path)
        if completed and on_complete is not None:
            on_complete()


def compute_file_sha256(path: Path | str) -> tuple[str, int]:
    """Return (sha256_hex, size_bytes) by streaming the file from disk."""
    digest = hashlib.sha256()
    total_bytes = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def verify_sqlite_integrity(snapshot_path: Path | str) -> str:
    """Verify a SQLite file with `PRAGMA integrity_check`; must return exactly 'ok'."""
    conn = sqlite3.connect(
        str(snapshot_path),
        isolation_level=None,
        check_same_thread=False,
    )
    try:
        conn.execute("PRAGMA query_only = ON")
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    except sqlite3.Error as exc:
        raise BackupError(
            f"SQLite integrity check failed to execute: {exc}",
            code="backup_integrity_failed",
        ) from exc
    finally:
        conn.close()

    if len(rows) != 1 or str(rows[0][0]).strip().lower() != "ok":
        details = [str(row[0]) for row in rows[:10]]
        raise BackupError(
            f"SQLite integrity_check failed: {details}",
            code="backup_integrity_failed",
            details={"integrity_check": details},
        )
    return "ok"


def _run_vacuum_into(db: Database, target_path: Path) -> None:
    """Execute SQLite `VACUUM INTO` into a non-existent `target_path` (never raw file copy)."""
    if target_path.exists():
        raise BackupError(
            f"Snapshot destination already exists: {target_path}",
            code="backup_target_exists",
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_str = str(target_path)

    if db._is_memory:
        with db._memory_lock:
            conn = db._get_memory_conn()
            conn.execute("PRAGMA query_only = OFF")
            conn.execute("VACUUM INTO ?", (target_str,))
        return

    conn = sqlite3.connect(
        str(db.db_path),
        timeout=db.busy_timeout_ms / 1000.0,
        isolation_level=None,
        check_same_thread=False,
    )
    try:
        conn.execute(f"PRAGMA busy_timeout = {int(db.busy_timeout_ms)}")
        conn.execute("VACUUM INTO ?", (target_str,))
    except sqlite3.Error as exc:
        raise BackupError(
            f"SQLite VACUUM INTO failed: {exc}",
            code="backup_vacuum_failed",
        ) from exc
    finally:
        conn.close()


class HotBackupManager:
    """Single-concurrency SQLite hot snapshot manager using VACUUM INTO + integrity_check."""

    def __init__(
        self,
        *,
        temp_dir: str | Path | None = None,
        lock: threading.Lock | None = None,
    ) -> None:
        self._temp_dir: Path | None = Path(temp_dir) if temp_dir is not None else None
        self._lock: threading.Lock = lock if lock is not None else threading.Lock()

    @property
    def lock(self) -> threading.Lock:
        """Expose the single-concurrency generation lock."""
        return self._lock

    def _get_existing_temp_dir(self, db: Database) -> Path | None:
        """Return the dedicated snapshot temp directory without creating it, or None for `:memory:`."""
        if self._temp_dir is not None:
            return self._temp_dir
        if not db._is_memory and isinstance(db.db_path, Path):
            return db.db_path.parent / ".backup_tmp"
        return None

    def cleanup_stale_snapshots(self, db: Database) -> list[Path]:
        """Remove any leftover plaintext temporary snapshot files under `.backup_tmp/` (or `temp_dir`).

        Safe to run at server startup: skips non-existent directories and never
        touches the shared OS temp directory for `:memory:` databases.
        """
        target_dir = self._get_existing_temp_dir(db)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            return []

        removed: list[Path] = []
        with self._lock:
            for entry in sorted(target_dir.iterdir(), key=lambda p: p.name):
                try:
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    safe_unlink(entry)
                    removed.append(entry)
                except OSError:
                    continue
        return removed

    def _resolve_temp_dir(self, db: Database) -> Path:
        if self._temp_dir is not None:
            self._temp_dir.mkdir(parents=True, exist_ok=True)
            return self._temp_dir
        if not db._is_memory and isinstance(db.db_path, Path):
            fallback = db.db_path.parent / ".backup_tmp"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        return Path(tempfile.gettempdir())

    def create_snapshot_file(
        self,
        db: Database,
        *,
        target_path: str | Path | None = None,
        service: RosemaryService | None = None,
        record_success: bool = True,
        now: str | datetime | None = None,
    ) -> SnapshotArtifact:
        """Create a verified hot snapshot via `VACUUM INTO` under a single-concurrency lock.

        Caller is responsible for deleting `artifact.path` in a `finally` block when creating
        a temporary snapshot. If `VACUUM INTO`, `PRAGMA integrity_check`, or SHA-256 fails,
        the temporary file is deleted automatically before raising `BackupError`.
        """
        if target_path is not None:
            dest = Path(target_path)
        else:
            base_dir = self._resolve_temp_dir(db)
            dest = base_dir / f"rosemary-snapshot-{uuid.uuid4().hex}.sqlite3"

        with self._lock:
            try:
                _run_vacuum_into(db, dest)
                verify_sqlite_integrity(dest)
                sha256_hex, size_bytes = compute_file_sha256(dest)
            except BaseException:
                safe_unlink(dest)
                raise

        last_backup_at: str | None = None
        if service is not None and record_success:
            try:
                recorded = service.record_backup_success(now=now)
                last_backup_at = recorded.get("last_backup_at")
            except BaseException:
                safe_unlink(dest)
                raise

        return SnapshotArtifact(
            path=dest,
            sha256=sha256_hex,
            size_bytes=size_bytes,
            last_backup_at=last_backup_at,
        )

    @contextmanager
    def temporary_snapshot(
        self,
        db: Database,
        *,
        service: RosemaryService | None = None,
        record_success: bool = True,
        now: str | datetime | None = None,
    ) -> Iterator[SnapshotArtifact]:
        """Context manager yielding a verified temp snapshot and cleaning it up in `finally`."""
        artifact = self.create_snapshot_file(
            db,
            service=service,
            record_success=record_success,
            now=now,
        )
        try:
            yield artifact
        finally:
            safe_unlink(artifact.path)


_DEFAULT_MANAGER = HotBackupManager()


def cleanup_stale_temp_snapshots(
    db: Database,
    *,
    temp_dir: str | Path | None = None,
) -> list[Path]:
    """Convenience helper to remove residual temporary snapshot files from `.backup_tmp/`."""
    manager = _DEFAULT_MANAGER if temp_dir is None else HotBackupManager(temp_dir=temp_dir)
    return manager.cleanup_stale_snapshots(db)


def create_hot_snapshot(
    db: Database,
    *,
    target_path: str | Path | None = None,
    temp_dir: str | Path | None = None,
    service: RosemaryService | None = None,
    record_success: bool = True,
    now: str | datetime | None = None,
) -> SnapshotArtifact:
    """Convenience helper to create a verified hot snapshot via `VACUUM INTO`."""
    manager = _DEFAULT_MANAGER if temp_dir is None else HotBackupManager(temp_dir=temp_dir)
    return manager.create_snapshot_file(
        db,
        target_path=target_path,
        service=service,
        record_success=record_success,
        now=now,
    )
