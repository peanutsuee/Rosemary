"""Pure-Python Chinese tokenizer and safe FTS5 query builder for Rosemary."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

import jieba

# Suppress jieba's noisy stdout/stderr initialization banner (important for MCP stdio).
jieba.setLogLevel(logging.ERROR)

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_TOKEN_VALID_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_]+")
_NON_WORD_SPLIT_RE = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_]+")


def _extract_cjk_bigrams(text: str) -> list[str]:
    """Return contiguous 2-grams from every CJK character run of length >= 2."""
    bigrams: list[str] = []
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        if len(run) >= 2:
            for idx in range(len(run) - 1):
                bigrams.append(run[idx : idx + 2])
    return bigrams


class ChineseTokenizer:
    """Pure-Python Chinese tokenizer combining jieba search mode with CJK 2-grams.

    Supports loading custom dictionary terms (e.g., proper nouns from boot docs)
    without requiring any native C++ SQLite FTS5 extensions.
    """

    def __init__(self, custom_terms: Iterable[str] | None = None, *, isolated: bool = False) -> None:
        self._tokenizer: jieba.Tokenizer = jieba.Tokenizer() if isolated else jieba.dt
        self._custom_terms: set[str] = set()
        if custom_terms:
            self.add_terms(custom_terms)

    @property
    def custom_terms(self) -> frozenset[str]:
        """Return custom dictionary terms loaded into this tokenizer."""
        return frozenset(self._custom_terms)

    def add_terms(self, terms: Iterable[str]) -> int:
        """Load custom dictionary terms cleanly into jieba. Returns count of added terms."""
        added = 0
        for raw in terms:
            if not isinstance(raw, str):
                continue
            cleaned = raw.strip()
            if not cleaned or cleaned in self._custom_terms:
                continue
            self._tokenizer.add_word(cleaned)
            self._custom_terms.add(cleaned)
            added += 1
        return added

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text using jieba.cut_for_search + contiguous CJK 2-gram supplement."""
        if not text:
            return []

        tokens: list[str] = []
        seen: set[str] = set()

        for raw_tok in self._tokenizer.cut_for_search(text):
            for piece in _TOKEN_VALID_RE.findall(raw_tok):
                normalized = piece.lower() if piece.isascii() else piece
                if normalized:
                    tokens.append(normalized)
                    seen.add(normalized)

        # Supplement with contiguous CJK 2-grams not already present in the token stream
        # so short or cross-boundary Chinese substrings remain searchable in FTS5 unicode61.
        for bigram in _extract_cjk_bigrams(text):
            if bigram not in seen:
                tokens.append(bigram)
                seen.add(bigram)

        return tokens

    def tokenize_for_fts(self, text: str) -> str:
        """Return a space-delimited token string ready for FTS5 `unicode61` indexing."""
        return " ".join(self.tokenize(text))

    def escape_fts_query(self, query: str) -> str:
        """Convert an arbitrary user query into a safe FTS5 MATCH expression.

        Strips FTS5 syntax/operators (quotes, colons, wildcards, boolean operators,
        parentheses, negation) and wraps each search term in double quotes so FTS5
        never throws syntax errors or misinterprets operators like AND/OR/NOT/NEAR.
        Returns an empty string if no searchable terms remain.
        """
        if not query or not query.strip():
            return ""

        terms: list[str] = []
        seen: set[str] = set()

        for chunk in _NON_WORD_SPLIT_RE.split(query.strip()):
            if not chunk:
                continue
            if _CJK_RUN_RE.search(chunk):
                for seg in self._tokenizer.cut(chunk):
                    for piece in _TOKEN_VALID_RE.findall(seg):
                        norm = piece.lower() if piece.isascii() else piece
                        if norm and norm not in seen:
                            seen.add(norm)
                            terms.append(norm)
            else:
                norm = chunk.lower() if chunk.isascii() else chunk
                if norm and norm not in seen:
                    seen.add(norm)
                    terms.append(norm)

        if not terms:
            return ""

        return " ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


_DEFAULT_TOKENIZER = ChineseTokenizer()


def tokenize_for_fts(text: str, *, custom_terms: Iterable[str] | None = None) -> str:
    """Convenience wrapper around the default ChineseTokenizer for FTS5 indexing."""
    if custom_terms:
        _DEFAULT_TOKENIZER.add_terms(custom_terms)
    return _DEFAULT_TOKENIZER.tokenize_for_fts(text)


def escape_fts_query(query: str, *, custom_terms: Iterable[str] | None = None) -> str:
    """Convenience wrapper around the default ChineseTokenizer for safe FTS5 MATCH queries."""
    if custom_terms:
        _DEFAULT_TOKENIZER.add_terms(custom_terms)
    return _DEFAULT_TOKENIZER.escape_fts_query(query)
