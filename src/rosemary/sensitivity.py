"""Conservative explicit/intimate sensitivity scanner for Rosemary."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

DEFAULT_WORDLIST_PATH = Path(__file__).with_name("default_wordlist.json")

_ASCII_WORD_CHAR = re.compile(r"[A-Za-z0-9_]")


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    prefix = r"(?<![A-Za-z0-9_])" if _ASCII_WORD_CHAR.match(term[0]) else ""
    suffix = r"(?![A-Za-z0-9_])" if _ASCII_WORD_CHAR.match(term[-1]) else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _normalize_terms(items: Iterable[str] | None) -> list[str]:
    if not items:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


class SensitivityScanner:
    """Scans text for high-confidence explicit terms using a conservative wordlist.

    Supports loading the packaged default wordlist plus optional user JSON overrides
    (add/remove/replace/whitelist) and programmatic overrides.
    """

    def __init__(
        self,
        wordlist_path: str | Path | None = None,
        *,
        extra_terms: Iterable[str] | None = None,
        remove_terms: Iterable[str] | None = None,
        whitelist: Iterable[str] | None = None,
        use_defaults: bool = True,
    ) -> None:
        base_terms: list[str] = []
        base_whitelist: list[str] = []

        if use_defaults:
            default_data = self._load_json(DEFAULT_WORDLIST_PATH)
            base_terms.extend(_normalize_terms(default_data.get("terms")))
            base_whitelist.extend(_normalize_terms(default_data.get("whitelist")))

        removed_keys: set[str] = set()

        if wordlist_path is not None:
            custom_data = self._load_json(Path(wordlist_path))
            if custom_data.get("replace", False):
                base_terms = []
                base_whitelist = []
            base_terms.extend(_normalize_terms(custom_data.get("terms")))
            base_terms.extend(_normalize_terms(custom_data.get("add")))
            for item in _normalize_terms(custom_data.get("remove")):
                removed_keys.add(item.casefold())
            base_whitelist.extend(_normalize_terms(custom_data.get("whitelist")))

        base_terms.extend(_normalize_terms(extra_terms))
        for item in _normalize_terms(remove_terms):
            removed_keys.add(item.casefold())
        base_whitelist.extend(_normalize_terms(whitelist))

        self._whitelist: list[str] = _normalize_terms(base_whitelist)
        whitelist_keys = {w.casefold() for w in self._whitelist}

        active_terms: list[str] = []
        seen_active: set[str] = set()
        for term in _normalize_terms(base_terms):
            key = term.casefold()
            if key in removed_keys or key in whitelist_keys:
                continue
            if key not in seen_active:
                seen_active.add(key)
                active_terms.append(term)

        self._terms: tuple[str, ...] = tuple(active_terms)
        self._compiled_terms: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
            (term, _compile_term_pattern(term)) for term in self._terms
        )
        # Sort whitelist patterns longest-first so longer whitelisted phrases mask cleanly.
        self._compiled_whitelist: tuple[re.Pattern[str], ...] = tuple(
            _compile_term_pattern(phrase)
            for phrase in sorted(self._whitelist, key=len, reverse=True)
        )

    @staticmethod
    def _load_json(path: Path) -> dict[str, object]:
        if not path.exists():
            raise FileNotFoundError(f"Sensitivity wordlist not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Sensitivity wordlist must be a JSON object: {path}")
        return data

    @property
    def terms(self) -> tuple[str, ...]:
        """Return active sensitivity terms."""
        return self._terms

    @property
    def whitelist(self) -> tuple[str, ...]:
        """Return active whitelisted terms/phrases."""
        return tuple(self._whitelist)

    def _mask_whitelisted(self, text: str) -> str:
        if not self._compiled_whitelist:
            return text
        masked = text
        for pattern in self._compiled_whitelist:
            masked = pattern.sub(lambda m: " " * (m.end() - m.start()), masked)
        return masked

    def scan(self, text: str) -> list[str]:
        """Return matched explicit terms in order of first appearance (deduplicated)."""
        if not text or not self._compiled_terms:
            return []

        scanned = self._mask_whitelisted(text)
        hits: list[tuple[int, str]] = []
        for term, pattern in self._compiled_terms:
            match = pattern.search(scanned)
            if match is not None:
                hits.append((match.start(), term))

        hits.sort(key=lambda item: (item[0], item[1]))
        return [term for _, term in hits]

    def is_sensitive(self, text: str) -> bool:
        """Return True if `text` matches at least one active explicit term."""
        return bool(self.scan(text))
