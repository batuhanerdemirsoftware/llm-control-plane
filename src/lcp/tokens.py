"""An approximate token counter, used before a call (limits, budget reservations, token-optimization savings).

Billing uses the token counts the provider returns; this estimate is only for decisions made before the call.
Words are split into pieces of up to four characters and punctuation counts as one token, which is close to
BPE tokenizers on English prose and overcounts code and numbers a little.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"\w{1,4}|[^\w\s]")
MESSAGE_OVERHEAD = 4  # role and separators per message


def count_tokens(text: str) -> int:
    """Approximate number of tokens in a text."""
    return len(_TOKEN.findall(text))


def count_message_tokens(texts: list[str]) -> int:
    """Approximate tokens of a list of message texts, with the per-message overhead."""
    return sum(count_tokens(t) + MESSAGE_OVERHEAD for t in texts)
