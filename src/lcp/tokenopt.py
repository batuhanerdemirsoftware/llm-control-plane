"""Token optimization: template de-duplication, context trimming, output caps. Each step's saving is measured.

* dedupe - apps often resend the same instructions or knowledge block in every turn. A paragraph of 30+ tokens
  that already appeared verbatim earlier in the conversation (system prompt or an earlier user message) is
  replaced with a one-line reference. Duplicate system messages are dropped.
* trim   - (opt-in) keep the system prompt and the last `max_turns` messages, then drop the oldest until the
  estimate fits `max_tokens`; the last user message is always kept and a tool result never loses its call.
  With `summary`, the dropped user turns are replaced with a short extractive note (no model call).
* max_output_tokens - caps the answer length the caller asked for (or sets one when none was given).

Savings are counted with the gateway's token estimate (`lcp.tokens`) on the request before and after each step,
so they are measured, not assumed; the cost saving uses the input price of the model that served the request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from lcp.chat import ChatMessage, ChatRequest
from lcp.policy import OptimizeConfig
from lcp.tokens import count_tokens

MIN_DEDUPE_TOKENS = 30


@dataclass
class OptimizeReport:
    """Tokens removed per technique, and output caps applied."""

    saved_tokens: dict[str, int] = field(default_factory=dict)
    max_tokens_before: int | None = None
    max_tokens_after: int | None = None

    def total(self) -> int:
        """All input tokens removed."""
        return sum(self.saved_tokens.values())


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def dedupe(request: ChatRequest) -> tuple[ChatRequest, int]:
    """Remove repeated system messages and repeated long paragraphs; return the request and tokens saved."""
    before = request.prompt_tokens()
    seen: dict[str, int] = {}
    seen_system: set[str] = set()
    out: list[ChatMessage] = []
    for index, message in enumerate(request.messages):
        if message.role in ("system", "developer"):
            if message.content in seen_system:
                continue
            seen_system.add(message.content)
        if message.role not in ("system", "developer", "user"):
            out.append(message)
            continue
        kept: list[str] = []
        for paragraph in _paragraphs(message.content):
            key = " ".join(paragraph.split())
            if count_tokens(key) >= MIN_DEDUPE_TOKENS and key in seen:
                kept.append(f"[repeated block omitted: same as in message {seen[key] + 1}]")
            else:
                seen.setdefault(key, index)
                kept.append(paragraph)
        text = "\n\n".join(kept) if kept else message.content
        out.append(replace(message, content=text))
    result = request.with_messages(tuple(out))
    return result, max(0, before - result.prompt_tokens())


def _first_sentence(text: str, max_words: int = 30) -> str:
    sentence = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    words = sentence.split()
    return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")


def trim(request: ChatRequest, max_turns: int, max_tokens: int, summary: bool) -> tuple[ChatRequest, int]:
    """Drop the oldest conversation messages; return the request and tokens saved."""
    before = request.prompt_tokens()
    system = [m for m in request.messages if m.role in ("system", "developer")]
    convo = list(request.conversation)
    keep = convo[-max_turns:]

    def estimate(messages: list[ChatMessage]) -> int:
        return request.with_messages(tuple(system + messages)).prompt_tokens()

    while len(keep) > 1 and estimate(keep) > max_tokens:
        keep = keep[1:]
    while keep and keep[0].role == "tool":  # a tool result without its call is invalid for most providers
        keep = keep[1:]
    if not keep and convo:
        keep = [convo[-1]]
    dropped = convo[: len(convo) - len(keep)]
    if not dropped:
        return request, 0
    notes: list[ChatMessage] = []
    if summary:
        asked = [_first_sentence(m.content) for m in dropped if m.role == "user" and m.content.strip()]
        if asked:
            text = f"Earlier in this conversation ({len(dropped)} messages omitted), the user asked: " + " | ".join(
                asked[-6:]
            )
            notes.append(ChatMessage("system", text))
    result = request.with_messages(tuple(system + notes + keep))
    return result, max(0, before - result.prompt_tokens())


def optimize(request: ChatRequest, config: OptimizeConfig) -> tuple[ChatRequest, OptimizeReport]:
    """Apply the route's techniques in order and measure each one."""
    report = OptimizeReport()
    if config.dedupe:
        request, saved = dedupe(request)
        if saved:
            report.saved_tokens["dedupe"] = saved
    if config.trim is not None:
        request, saved = trim(request, config.trim.max_turns, config.trim.max_tokens, config.trim.summary)
        if saved:
            report.saved_tokens["trim"] = saved
    cap = config.max_output_tokens
    if cap is not None and (request.max_tokens is None or request.max_tokens > cap):
        report.max_tokens_before = request.max_tokens
        report.max_tokens_after = cap
        request = replace(request, max_tokens=cap)
    return request, report
