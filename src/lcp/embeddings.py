"""Local embeddings for the semantic cache: feature hashing of words, word pairs and character trigrams.

No model download and no network: it runs in the gateway in well under a millisecond. It finds rewordings that
share most of their vocabulary ("How do I reset my password?" / "how can I reset my password"), not paraphrases
with different words; the cache's similarity threshold is set high for that reason.

Similarity alone is not safe for reuse: "approve the refund" and "deny the refund", or 10,000 and 90,000 USD,
score above any useful threshold. A semantic hit therefore also needs the same `meaning_key`: the set of content
words must be equal (order, case, punctuation, greetings, articles and a plural "s" may differ; numbers,
negations, pronouns and every other word may not). A neural embedding model
behind the same interface is a drop-in replacement (see ARCHITECTURE.md, trade-offs).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re

_WORD = re.compile(r"[a-z0-9]+")
_FILLER = frozenset(
    [
        "a",
        "an",
        "the",
        "please",
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank",
        "you",
        "can",
        "could",
        "would",
        "i",
        "my",
        "me",
        "do",
        "does",
        "how",
    ]
)


_IGNORABLE = frozenset(["a", "an", "the", "please", "hi", "hello", "hey", "thanks", "thank", "pls"])


def meaning_key(text: str) -> str:
    """A hash of the text's content words as a set; two prompts may share a cached answer only if it is equal."""
    words = {
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in _WORD.findall(text.lower())
    }
    return hashlib.sha256(" ".join(sorted(words - _IGNORABLE)).encode()).hexdigest()


def embed(text: str, dimensions: int = 384) -> list[float]:
    """A unit vector for the text."""
    lowered = text.lower()
    words = [w for w in _WORD.findall(lowered) if w not in _FILLER]
    features: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
    features += [(f"b:{a} {b}", 0.7) for a, b in itertools.pairwise(words)]
    squashed = " ".join(words)
    features += [(f"c:{squashed[i : i + 3]}", 0.3) for i in range(max(0, len(squashed) - 2))]
    vector = [0.0] * dimensions
    for feature, weight in features:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += weight if digest[4] & 1 else -weight
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def to_pgvector(vector: list[float]) -> str:
    """Pgvector's text form."""
    return "[" + ",".join(f"{v:.6f}" for v in vector) + "]"
