"""Minimal pure-regex explicit past-date hint extractor for /recall-hook."""

from __future__ import annotations

import re
from datetime import date, timedelta

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_CN_MD_RE = re.compile(r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
_LAST_WEEK_RE = re.compile(r"上周([一二三四五六日天])")
_CN_WEEKDAY = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def extract_explicit_past_date(
    text: str,
    *,
    reference_date: date | str,
    cutoff_date: date | str | None = None,
) -> str | None:
    """Return first explicit past date (YYYY-MM-DD) strictly earlier than cutoff_date."""
    if not text:
        return None
    ref = reference_date if isinstance(reference_date, date) else date.fromisoformat(reference_date)
    cut = cutoff_date if isinstance(cutoff_date, date) else (date.fromisoformat(cutoff_date) if cutoff_date else ref)
    limit = min(ref, cut)
    candidates: list[tuple[int, date]] = []

    for m in _ISO_DATE_RE.finditer(text):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is not None:
            candidates.append((m.start(), d))

    for m in _CN_MD_RE.finditer(text):
        yr_s, mo, dy = m.group(1), int(m.group(2)), int(m.group(3))
        d = _safe_date(int(yr_s), mo, dy) if yr_s else _safe_date(ref.year, mo, dy)
        if not yr_s and d is not None and d > ref:
            d = _safe_date(ref.year - 1, mo, dy)
        if d is not None:
            candidates.append((m.start(), d))

    last_mon = ref - timedelta(days=ref.weekday() + 7)
    for m in _LAST_WEEK_RE.finditer(text):
        candidates.append((m.start(), last_mon + timedelta(days=_CN_WEEKDAY[m.group(1)])))

    for _, d in sorted(candidates, key=lambda item: item[0]):
        if d <= limit and d < ref:
            return d.isoformat()
    return None
