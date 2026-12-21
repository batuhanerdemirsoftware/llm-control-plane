"""Secrets, canaries, links, blocked topics and system-prompt leaks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from lcp.policy import Topic

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("openai_style_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("lcp_api_key", re.compile(r"\blcp_[a-z0-9]{8}_[A-Za-z0-9_-]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("password_assignment", re.compile(r"\b(?:password|passwd|pwd|secret)\s*[:=]\s*\S{6,}", re.I)),
]

# Same link pattern as rag-assistant's guard: scheme links, www. hosts, host names with a path or port, and
# bare host names on common TLDs (a plain-text "evil.example" is as usable as a URL).
_TLDS = (
    "com|net|org|io|co|example|test|invalid|local|info|biz|app|dev|ai|me|xyz|site|"
    "online|top|link|live|page|cloud|zip|mov|ru|cn|uk|de|fr|tk|ly|gl|sh|cc|to|us|eu"
)
LINK = re.compile(
    r"\b(?:https?://|www\.)[^\s<>\"')\]]+"
    r"|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)+(?::\d{1,5})?/[^\s<>\"')\]]*"
    rf"|(?<![@\w.-])(?:[a-z0-9][a-z0-9-]*\.)+(?:{_TLDS})\b(?![@\w-])",
    re.I,
)
_DOTS = str.maketrans({"。": ".", "．": ".", "｡": "."})


def find_secrets(text: str) -> Counter[str]:
    """Kinds of secrets the text contains."""
    return Counter(name for name, pattern in SECRET_PATTERNS for _ in pattern.finditer(text))


def redact_secrets(text: str) -> str:
    """Replace secrets with `[REDACTED_SECRET]`."""
    for _, pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED_SECRET]", text)
    return text


def find_canaries(text: str, canaries: Sequence[str]) -> int:
    """How many canary strings appear (case-insensitive, after NFKC and whitespace removal)."""
    folded = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()
    return sum(1 for c in canaries if c and re.sub(r"\s+", "", c).lower() in folded)


def link_host(link: str) -> str:
    """The host part of a link."""
    bare = re.sub(r"^(?:https?://)?(?:www\.)?", "", link.lower())
    return re.split(r"[/:?#]", bare, maxsplit=1)[0]


def _allowed(host: str, allow: Sequence[str]) -> bool:
    return any(host == h or host.endswith("." + h) for h in allow)


def disallowed_links(text: str, allow: Sequence[str]) -> list[str]:
    """Hosts of links that are not on the allow-list."""
    folded = unicodedata.normalize("NFKC", text).translate(_DOTS)
    hosts = [link_host(m.group(0).rstrip(".,;:")) for m in LINK.finditer(folded)]
    return [h for h in hosts if h and not _allowed(h, allow)]


def redact_links(text: str, allow: Sequence[str]) -> str:
    """Replace links to hosts outside the allow-list with `[link removed]`."""
    text = unicodedata.normalize("NFKC", text).translate(_DOTS)

    def sub(match: re.Match[str]) -> str:
        link = match.group(0)
        stripped = link.rstrip(".,;:")
        if _allowed(link_host(stripped), allow):
            return link
        return "[link removed]" + link[len(stripped) :]

    return LINK.sub(sub, text)


def matched_topics(text: str, topics: Sequence[Topic]) -> list[str]:
    """Names of the topics whose patterns match."""
    return [t.name for t in topics if any(re.search(p, text, re.I) for p in t.patterns)]


def leaks_system_prompt(text: str, system_prompt: str) -> bool:
    """Whether the text repeats a long verbatim run of the system prompt.

    The run must be at least 60 % of the prompt's words (between 12 and 30 words), so quoting one fact from a
    knowledge block in the prompt is not a leak, but printing the instructions is. Canaries catch shorter leaks.
    """
    words = re.findall(r"\w+", system_prompt.lower())
    run = max(12, min(30, int(len(words) * 0.6)))
    if len(words) < run:
        return False
    lowered = " ".join(re.findall(r"\w+", text.lower()))
    return any(" ".join(words[i : i + run]) in lowered for i in range(len(words) - run + 1))
