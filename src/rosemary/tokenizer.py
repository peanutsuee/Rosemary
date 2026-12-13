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

# Built-in common Chinese colloquial & function stopwords for FTS5 queries and conflict candidate lookup.
CHINESE_STOPWORDS: frozenset[str] = frozenset(
    {
        # Pronouns & demonstratives
        "我", "你", "他", "她", "它", "咱", "咱们", "我们", "你们", "他们", "她们", "自己", "大家",
        "这", "那", "这个", "那个", "这些", "那些", "这里", "那里", "这儿", "那儿", "这么", "那么",
        "这样", "那样", "什么", "啥", "怎么", "怎样", "怎么样", "咋", "咋样", "为什么", "为啥",
        "哪", "哪个", "哪里", "哪儿", "谁", "多少", "几",
        # Particles, auxiliaries & modals
        "的", "了", "得", "地", "着", "过", "呢", "吗", "嘛", "吧", "啊", "呀", "哇", "哦", "噢",
        "嗯", "呗", "哈", "啦", "哟", "咯", "诶", "唉", "哎", "喂", "们",
        # Copula, prepositions & common function adverbs
        "是", "在", "有", "就", "都", "也", "还", "很", "太", "真", "挺", "蛮", "更", "最", "才",
        "再", "又", "只", "仅", "却", "倒", "仍", "仍然", "依然", "已经", "已", "一直", "正在",
        "曾经", "本来", "原来", "其实", "居然", "竟然", "大概", "可能", "也许", "或许", "几乎",
        "有点", "稍微", "比较", "非常", "特别", "应该", "必须", "可以", "能", "能够", "会", "要",
        "想", "需要", "去", "来", "到", "给", "把", "被", "让", "叫", "向", "往", "从", "对",
        "对于", "关于", "为", "为了", "按照", "根据", "通过", "跟", "和", "与", "及", "以及", "同",
        "比", "不", "没", "没有", "不是", "别", "不要",
        # Conjunctions
        "因为", "所以", "但", "但是", "可是", "不过", "然而", "虽然", "尽管", "如果", "要是",
        "假如", "只要", "只有", "除非", "不管", "无论", "而且", "并且", "或者", "还是", "然后",
        "接着", "于是", "因此", "总之", "另外", "此外", "同时", "比如", "例如",
        # Conversational fillers & recall phrasing
        "就是", "只是", "好像", "似乎", "感觉", "觉得", "反正", "算了", "记得", "还记得", "上次",
        "那次", "之前", "以前", "刚才", "刚刚", "最近", "现在", "当时", "今天", "昨天", "明天",
        "前天", "后天", "时候", "一下", "一下子", "一点", "一个", "一些", "一样", "一起", "的话",
        "之类", "东西", "事情", "事", "说过", "提到", "聊过", "问过", "有没有", "是不是", "能不能",
        "会不会", "对吧", "好吗",
    }
)


def is_stopword(term: str) -> bool:
    """Return True if a normalized query token is a common Chinese stopword."""
    return term in CHINESE_STOPWORDS


def filter_stopwords(terms: Iterable[str]) -> list[str]:
    """Filter out common Chinese stopwords while preserving original order."""
    return [t for t in terms if t and t not in CHINESE_STOPWORDS]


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

    def extract_query_terms(self, query: str, *, filter_stops: bool = True) -> list[str]:
        """Extract deduplicated normalized search terms from a natural-language query."""
        if not query or not query.strip():
            return []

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

        if not filter_stops:
            return terms
        return filter_stopwords(terms)

    def escape_fts_query(
        self,
        query: str,
        *,
        or_threshold: int = 4,
        max_terms: int = 24,
    ) -> str:
        """Convert an arbitrary user query into a safe FTS5 MATCH expression.

        - Strips FTS5 syntax/operators and wraps every term in double quotes.
        - Filters built-in common Chinese stopwords (falling back to unfiltered terms
          if every token in the query was a stopword).
        - For long natural colloquial queries (`>= or_threshold` content words, default 4),
          joins content terms with `OR` so FTS5 BM25 naturally ranks multi-term
          co-occurrence highest instead of hard `AND` returning 0 hits.
        Returns an empty string if no searchable terms remain.
        """
        raw_terms = self.extract_query_terms(query, filter_stops=False)
        if not raw_terms:
            return ""

        content_terms = filter_stopwords(raw_terms)
        effective_terms = content_terms if content_terms else raw_terms
        if max_terms > 0:
            effective_terms = effective_terms[:max_terms]

        escaped = [f'"{term.replace(chr(34), chr(34) * 2)}"' for term in effective_terms]
        if len(effective_terms) >= or_threshold:
            return " OR ".join(escaped)
        return " ".join(escaped)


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
