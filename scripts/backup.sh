#!/usr/bin/env bash
# =============================================================================
# Rosemary Local VPS Hot-Backup Template (SQLite VACUUM INTO + age Encryption)
# =============================================================================
# SECURITY WARNING (READ BEFORE DEPLOYING):
#   1. Your Rosemary SQLite database contains BOTH light AND dark/private memories.
#   2. Plaintext backups MUST NEVER leave this server unencrypted.
#   3. ONLY the `age` PUBLIC key (AGE_RECIPIENT="age1...") lives on the server.
#   4. Your `age` PRIVATE key MUST NEVER be stored on this server! Keep it offline
#      in at least TWO separate physical/encrypted locations, and drill decryption
#      & recovery at least once a month:
#        age -d -i /offline/rosemary-backup.key rosemary-YYYYMMDDTHHMMSSZ.db.gz.age \
#          | gunzip > restored.db
#        sqlite3 restored.db "PRAGMA integrity_check;"
#   5. **IMPORTANT / 重要恢复警告：恢复前必须先停止 Rosemary 服务并删除旧 `.db-wal` 和 `.db-shm` 文件！**
#      NEVER overwrite the database while stale WAL/SHM sidecar files remain, or
#      SQLite may replay old WAL frames and corrupt the restored database:
#        # Stop the Rosemary service first, then remove stale WAL/SHM files:
#        rm -f rosemary.db-wal rosemary.db-shm
#        mv restored.db rosemary.db
#
# WORKFLOW:
#   VACUUM INTO -> PRAGMA integrity_check -> gzip -> age -r "$AGE_RECIPIENT"
#   -> upload (gh release / rclone / local archive) -> prune old archives
#   -> update system_meta['last_backup_at']
#
# REQUIRED TOOLS:
#   sqlite3, gzip, age, sha256sum (or shasum), plus gh / rclone if uploading remotely.
# =============================================================================

set -euo pipefail
umask 077

# --- Configuration (override via environment variables or cron wrapper) ------
DB_PATH="${ROSEMARY_DB_PATH:-/data/rosemary.db}"
AGE_RECIPIENT="${AGE_RECIPIENT:-}"
BACKUP_PREFIX="${BACKUP_PREFIX:-rosemary}"
BACKUP_UPLOAD_METHOD="${BACKUP_UPLOAD_METHOD:-local}" # local | gh_release | rclone
BACKUP_LOCAL_DIR="${BACKUP_LOCAL_DIR:-/var/backups/rosemary}"
BACKUP_KEEP_COUNT="${BACKUP_KEEP_COUNT:-30}"

# For BACKUP_UPLOAD_METHOD="gh_release":
#   Private repo + rolling release tag (e.g. "youruser/rosemary-backups", tag "nightly")
GH_BACKUP_REPO="${GH_BACKUP_REPO:-}"
GH_BACKUP_TAG="${GH_BACKUP_TAG:-backups}"

# For BACKUP_UPLOAD_METHOD="rclone":
#   Remote path (e.g. "r2:my-private-rosemary-backups")
RCLONE_REMOTE="${RCLONE_REMOTE:-}"

# Optional provider-agnostic failure alert webhook (Telegram / Discord / Feishu / Slack / custom)
# Sends JSON payload {"text": "...", "content": "..."} via HTTP POST on any error.
BACKUP_ALERT_WEBHOOK="${BACKUP_ALERT_WEBHOOK:-}"

# --- Temp workspace & guaranteed cleanup / failure alert ---------------------
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rosemary-backup.XXXXXX")"
LAST_STEP="initialization"

send_alert() {
  local message="$1"
  if [[ -n "$BACKUP_ALERT_WEBHOOK" ]] && command -v curl >/dev/null 2>&1; then
    local escaped="${message//\"/\\\"}"
    curl -fsS -m 10 -X POST \
      -H "Content-Type: application/json" \
      -d "{\"text\":\"${escaped}\",\"content\":\"${escaped}\"}" \
      "$BACKUP_ALERT_WEBHOOK" >/dev/null 2>&1 || true
  fi
}

cleanup() {
  rm -rf "$TMP_DIR"
}

on_error() {
  local exit_code=$?
  local msg="[Rosemary Backup FAILED] host=$(hostname) step=${LAST_STEP} exit=${exit_code} db=${DB_PATH}"
  echo "$msg" >&2
  send_alert "$msg"
  exit "$exit_code"
}

trap cleanup EXIT
trap on_error ERR

# --- Preflight checks --------------------------------------------------------
LAST_STEP="preflight"
if [[ ! -f "$DB_PATH" ]]; then
  echo "ERROR: SQLite database not found at DB_PATH=${DB_PATH}" >&2
  exit 1
fi

if [[ -z "$AGE_RECIPIENT" ]]; then
  echo "ERROR: AGE_RECIPIENT (age public key, e.g. age1...) is required. Plaintext upload is forbidden." >&2
  exit 1
fi

for cmd in sqlite3 gzip age; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Required command not found: ${cmd}" >&2
    exit 1
  fi
done

TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ISO_NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
ARCHIVE_NAME="${BACKUP_PREFIX}-${TIMESTAMP}.db.gz.age"
TMP_SNAPSHOT="${TMP_DIR}/snapshot.db"
TMP_GZIP="${TMP_DIR}/snapshot.db.gz"
TMP_ENCRYPTED="${TMP_DIR}/${ARCHIVE_NAME}"

# --- Step 1: Hot SQLite snapshot via VACUUM INTO (never raw `cp`) ------------
LAST_STEP="vacuum_into"
sqlite3 "$DB_PATH" "PRAGMA busy_timeout = 10000; VACUUM INTO '${TMP_SNAPSHOT}';"

# --- Step 2: Verify snapshot integrity ---------------------------------------
LAST_STEP="integrity_check"
INTEGRITY_RESULT="$(sqlite3 "$TMP_SNAPSHOT" "PRAGMA query_only = ON; PRAGMA integrity_check;")"
if [[ "$INTEGRITY_RESULT" != "ok" ]]; then
  echo "ERROR: PRAGMA integrity_check failed: ${INTEGRITY_RESULT}" >&2
  exit 1
fi

# --- Step 3: Compress + encrypt with age PUBLIC key --------------------------
LAST_STEP="compress_and_encrypt"
gzip -9 -c "$TMP_SNAPSHOT" > "$TMP_GZIP"
age -r "$AGE_RECIPIENT" -o "$TMP_ENCRYPTED" "$TMP_GZIP"

# Shred/remove plaintext temp files immediately before uploading
rm -f "$TMP_SNAPSHOT" "$TMP_GZIP"

if command -v sha256sum >/dev/null 2>&1; then
  ARCHIVE_SHA256="$(sha256sum "$TMP_ENCRYPTED" | awk '{print $1}')"
else
  ARCHIVE_SHA256="$(shasum -a 256 "$TMP_ENCRYPTED" | awk '{print $1}')"
fi

# --- Step 4: Upload encrypted archive to private storage & prune old ones ----
LAST_STEP="upload_and_prune"
case "$BACKUP_UPLOAD_METHOD" in
  local)
    mkdir -p "$BACKUP_LOCAL_DIR"
    cp "$TMP_ENCRYPTED" "${BACKUP_LOCAL_DIR}/${ARCHIVE_NAME}"
    # Prune old archives beyond BACKUP_KEEP_COUNT
    while IFS= read -r old_file; do
      [[ -n "$old_file" ]] || continue
      rm -f "$old_file"
    done < <(
      ls -1t "${BACKUP_LOCAL_DIR}/${BACKUP_PREFIX}"-*.db.gz.age 2>/dev/null | tail -n +$((BACKUP_KEEP_COUNT + 1)) || true
    )
    ;;

  gh_release)
    if [[ -z "$GH_BACKUP_REPO" ]]; then
      echo "ERROR: GH_BACKUP_REPO is required when BACKUP_UPLOAD_METHOD=gh_release" >&2
      exit 1
    fi
    command -v gh >/dev/null 2>&1 || { echo "ERROR: gh CLI not installed" >&2; exit 1; }
    gh release view "$GH_BACKUP_TAG" -R "$GH_BACKUP_REPO" >/dev/null 2>&1 \
      || gh release create "$GH_BACKUP_TAG" -R "$GH_BACKUP_REPO" --title "Rosemary Encrypted Backups" --notes "Encrypted with age public key."
    gh release upload "$GH_BACKUP_TAG" "$TMP_ENCRYPTED" -R "$GH_BACKUP_REPO" --clobber
    # Prune old assets on the release beyond BACKUP_KEEP_COUNT
    while IFS= read -r old_asset; do
      [[ -n "$old_asset" ]] || continue
      gh release delete-asset "$GH_BACKUP_TAG" "$old_asset" -R "$GH_BACKUP_REPO" -y >/dev/null 2>&1 || true
    done < <(
      gh release view "$GH_BACKUP_TAG" -R "$GH_BACKUP_REPO" --json assets --jq \
        ".assets | map(select(.name | startswith(\"${BACKUP_PREFIX}-\"))) | sort_by(.createdAt) | reverse | .[$BACKUP_KEEP_COUNT:] | .[].name" \
        2>/dev/null || true
    )
    ;;

  rclone)
    if [[ -z "$RCLONE_REMOTE" ]]; then
      echo "ERROR: RCLONE_REMOTE is required when BACKUP_UPLOAD_METHOD=rclone" >&2
      exit 1
    fi
    command -v rclone >/dev/null 2>&1 || { echo "ERROR: rclone not installed" >&2; exit 1; }
    rclone copyto "$TMP_ENCRYPTED" "${RCLONE_REMOTE}/${ARCHIVE_NAME}"
    while IFS= read -r old_item; do
      [[ -n "$old_item" ]] || continue
      rclone deletefile "${RCLONE_REMOTE}/${old_item}" >/dev/null 2>&1 || true
    done < <(
      rclone lsf --files-only "$RCLONE_REMOTE" | grep "^${BACKUP_PREFIX}-.*\.db\.gz\.age$" | sort -r | tail -n +$((BACKUP_KEEP_COUNT + 1)) || true
    )
    ;;

  *)
    echo "ERROR: Unsupported BACKUP_UPLOAD_METHOD=${BACKUP_UPLOAD_METHOD}" >&2
    exit 1
    ;;
esac

# --- Step 5: Update system_meta['last_backup_at'] for wake 48h monitor -------
LAST_STEP="update_last_backup_at"
sqlite3 "$DB_PATH" "
  PRAGMA busy_timeout = 10000;
  INSERT INTO system_meta (key, value, updated_at)
  VALUES ('last_backup_at', '${ISO_NOW}', '${ISO_NOW}')
  ON CONFLICT(key) DO UPDATE SET
    value = excluded.value,
    updated_at = excluded.updated_at;
"

echo "OK: archive=${ARCHIVE_NAME} sha256=${ARCHIVE_SHA256} method=${BACKUP_UPLOAD_METHOD} last_backup_at=${ISO_NOW}"
