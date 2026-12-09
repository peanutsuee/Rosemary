"""Timezone-aware ISO8601 and diary-date helpers for Rosemary."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ = "Asia/Shanghai"
DEFAULT_DAY_CUTOFF = "00:00"

_WEEKDAY_NAMES: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_CUTOFF_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def get_zoneinfo(tz_name: str) -> ZoneInfo:
    """Validate and return an IANA ZoneInfo instance."""
    if not tz_name or not isinstance(tz_name, str):
        raise ValueError(f"Invalid timezone name: {tz_name!r}")
    try:
        return ZoneInfo(tz_name.strip())
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(f"Unknown IANA timezone: {tz_name!r}") from exc


def parse_day_cutoff(day_cutoff: str) -> timedelta:
    """Parse HH:MM (00:00..23:59) day cutoff into a timedelta."""
    if not isinstance(day_cutoff, str):
        raise ValueError(f"day_cutoff must be a string in HH:MM format, got {type(day_cutoff).__name__}")
    match = _CUTOFF_RE.match(day_cutoff.strip())
    if not match:
        raise ValueError(f"Invalid day_cutoff {day_cutoff!r}: expected HH:MM between 00:00 and 23:59")
    hours, minutes = int(match.group(1)), int(match.group(2))
    return timedelta(hours=hours, minutes=minutes)


def now_iso(user_tz: str = DEFAULT_TZ, *, now: datetime | None = None) -> str:
    """Return current (or given) timestamp as timezone-aware ISO8601 string in user_tz."""
    tz = get_zoneinfo(user_tz)
    dt = datetime.now(tz) if now is None else to_user_tz(now, user_tz)
    return dt.isoformat(timespec="seconds")


def parse_iso(ts: str | datetime, default_tz: str = DEFAULT_TZ) -> datetime:
    """Parse an ISO8601 timestamp string (or datetime) into a timezone-aware datetime.

    If the input has no timezone offset (naive), `default_tz` is attached.
    If the input already carries an offset (including 'Z'), that offset is preserved.
    """
    tz = get_zoneinfo(default_tz)
    if isinstance(ts, datetime):
        dt = ts
    elif isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            raise ValueError("Timestamp string cannot be empty")
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO8601 timestamp: {ts!r}") from exc
    else:
        raise TypeError(f"Expected str or datetime, got {type(ts).__name__}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt


def to_user_tz(dt: datetime | str, user_tz: str = DEFAULT_TZ) -> datetime:
    """Convert a datetime or ISO8601 string into `user_tz`."""
    tz = get_zoneinfo(user_tz)
    aware = parse_iso(dt, default_tz=user_tz)
    return aware.astimezone(tz)


def compute_diary_date(
    occurred_start: str | datetime | None,
    user_tz: str = DEFAULT_TZ,
    day_cutoff: str = DEFAULT_DAY_CUTOFF,
    *,
    server_received_at: str | datetime | None = None,
) -> str:
    """Compute business diary date YYYY-MM-DD using DESIGN.md formula:

        diary_date = (to_user_tz(occurred_start or server_received_at) - DAY_CUTOFF).date()
    """
    cutoff_delta = parse_day_cutoff(day_cutoff)
    source_ts = occurred_start if occurred_start not in (None, "") else server_received_at
    if source_ts in (None, ""):
        local_dt = datetime.now(get_zoneinfo(user_tz))
    else:
        local_dt = to_user_tz(source_ts, user_tz)
    return (local_dt - cutoff_delta).date().isoformat()


def _coerce_date(value: str | date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise TypeError(f"Expected date or YYYY-MM-DD str, got {type(value).__name__}")


def format_absolute_date(date_str: str | date) -> str:
    """Format a date as 'YYYY-MM-DD (Dow)' with locale-independent English 3-letter weekday."""
    d = _coerce_date(date_str)
    return f"{d.isoformat()} ({_WEEKDAY_NAMES[d.weekday()]})"


def monday_of(d: str | date) -> date:
    """Return the Monday of the ISO natural week containing `d`."""
    coerced = _coerce_date(d)
    return coerced - timedelta(days=coerced.weekday())


def iso_week_key(d: str | date) -> str:
    """Return the ISO week period key 'YYYY-Www' for date `d`."""
    coerced = _coerce_date(d)
    iso_year, iso_week, _ = coerced.isocalendar()
    return f"{iso_year:04d}-W{iso_week:02d}"
