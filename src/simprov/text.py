"""Text helpers shared by the simulator: an approximate tokenizer, words and sentences."""

from __future__ import annotations

import hashlib
import re

_TOKEN = re.compile(r"\w{1,4}|[^\w\s]")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
        "me",
        "my",
        "your",
        "our",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "when",
        "where",
        "why",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "not",
        "no",
        "yes",
        "so",
        "than",
        "then",
        "there",
        "here",
        "about",
        "into",
        "over",
        "under",
        "please",
        "thanks",
        "thank",
        "hi",
        "hello",
        "any",
        "all",
        "some",
        "each",
        "per",
    ]
)


def count_tokens(text: str) -> int:
    """Approximate token count: words are split into pieces of up to four characters, punctuation counts one."""
    return len(_TOKEN.findall(text))


def split_tokens(text: str) -> list[str]:
    """Split text into the pieces `count_tokens` counts, keeping the whitespace so they join back."""
    return re.findall(r"\s*(?:\w{1,4}|[^\w\s])", text)


def words(text: str) -> list[str]:
    """Lower-case words."""
    return _WORD.findall(text.lower())


def stem(word: str) -> str:
    """A crude stem: common English suffixes removed, then the first five letters."""
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:5]


def content_words(text: str) -> set[str]:
    """Stems of the lower-case words that are not stop words."""
    return {stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1}


def sentences(text: str) -> list[str]:
    """Split text into sentences."""
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def unit(*parts: str) -> float:
    """A deterministic number in [0, 1) derived from the parts."""
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
