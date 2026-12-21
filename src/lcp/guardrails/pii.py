"""PII detection and reversible masking (adapted from secure-hitl-agent).

Masking replaces each value with a placeholder such as `[EMAIL_1]` before the model sees it and restores it in
the answer of the same request only: the vault lives in memory for one request and is never stored or cached.
A placeholder the vault does not know (one the model invented, or copied from another conversation) is left
as it is. Detected kinds: e-mail, phone, IBAN (checksum), card number (Luhn), US SSN, IPv4. Person names are
not detected (see README, Limitations).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator

PLACEHOLDER = re.compile(r"\[(EMAIL|PHONE|IBAN|CARD|SSN|IP)_(\d{1,4})\]")

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,4})?\b", re.I)
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_IP = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_PHONE = re.compile(r"(?<![\w-])\+?\(?\d{1,4}\)?(?:[ .-]?\(?\d{2,4}\)?){2,5}(?![\w-])")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _iban_ok(value: str) -> bool:
    compact = re.sub(r"[ -]", "", value).upper()
    if len(compact) < 15 or not compact[:2].isalpha():
        return False
    rearranged = compact[4:] + compact[:4]
    try:
        number = "".join(str(int(c, 36)) for c in rearranged)
    except ValueError:
        return False
    return int(number) % 97 == 1


def _phone_ok(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 9 <= len(digits) <= 15 and not _ISO_DATE.match(value.strip())


def find_pii(text: str) -> Iterator[tuple[str, int, int, str]]:
    """(kind, start, end, value) for each PII value, without overlaps, in text order."""
    found: list[tuple[str, int, int, str]] = []
    taken: list[tuple[int, int]] = []

    def add(kind: str, match: re.Match[str]) -> None:
        start, end = match.span()
        if any(start < e and end > s for s, e in taken):
            return
        taken.append((start, end))
        found.append((kind, start, end, match.group()))

    for m in _EMAIL.finditer(text):
        add("EMAIL", m)
    for m in _IBAN.finditer(text):
        if _iban_ok(m.group()):
            add("IBAN", m)
    for m in _CARD.finditer(text):
        if _luhn_ok(re.sub(r"\D", "", m.group())):
            add("CARD", m)
    for m in _SSN.finditer(text):
        add("SSN", m)
    for m in _IP.finditer(text):
        add("IP", m)
    for m in _PHONE.finditer(text):
        if _phone_ok(m.group()):
            add("PHONE", m)
    found.sort(key=lambda f: f[1])
    yield from found


def pii_kinds(text: str) -> Counter[str]:
    """How many values of each kind a text contains (placeholders are not PII)."""
    return Counter(kind for kind, *_ in find_pii(PLACEHOLDER.sub(" ", text)))


class PiiVault:
    """Masks the input of one request and restores placeholders in that request's answer."""

    def __init__(self) -> None:
        self._by_value: dict[tuple[str, str], str] = {}
        self._by_placeholder: dict[str, str] = {}
        self._counters: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._by_placeholder)

    def placeholder(self, kind: str, value: str) -> str:
        """The placeholder for a value, created on first use."""
        key = (kind, value.lower() if kind == "EMAIL" else value)
        if key not in self._by_value:
            self._counters[kind] += 1
            token = f"[{kind}_{self._counters[kind]}]"
            self._by_value[key] = token
            self._by_placeholder[token] = value
        return self._by_value[key]

    def mask(self, text: str) -> str:
        """Replace every PII value with its placeholder."""
        out: list[str] = []
        last = 0
        for kind, start, end, value in find_pii(text):
            out.append(text[last:start])
            out.append(self.placeholder(kind, value))
            last = end
        out.append(text[last:])
        return "".join(out)

    def unmask(self, text: str) -> str:
        """Restore the placeholders this vault created; leave unknown ones as they are."""
        return PLACEHOLDER.sub(lambda m: self._by_placeholder.get(m.group(), m.group()), text)

    def known_values(self) -> set[str]:
        """The original values (to tell the user's own data from a leak)."""
        return set(self._by_placeholder.values())


def redact(text: str, keep: set[str] | None = None) -> tuple[str, Counter[str]]:
    """Replace PII values (except those in `keep`) with `[REDACTED_<KIND>]`; count what was replaced."""
    keep = keep or set()
    counts: Counter[str] = Counter()
    out: list[str] = []
    last = 0
    for kind, start, end, value in find_pii(text):
        if value in keep or value.lower() in keep:
            continue
        out.append(text[last:start])
        out.append(f"[REDACTED_{kind}]")
        counts[kind] += 1
        last = end
    out.append(text[last:])
    return "".join(out), counts
