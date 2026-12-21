"""Apply a route's guardrails to a request before the model and to the answer after it.

Input (user messages and tool results; PII also in the system prompt): PII, prompt injection, secrets, blocked
topics. Output: canaries, system-prompt leaks, PII that did not come from this request, links outside the
allow-list, and the JSON schema. Findings carry rule names, kinds and counts, never the matched values.

Streaming answers go through `StreamGuard`, which holds back the last few dozen characters of the stream so a
value split across chunks is still seen whole before anything is released.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

import jsonschema

from lcp.chat import ChatMessage, ChatRequest
from lcp.guardrails import content
from lcp.guardrails.injection import InjectionResult, score_injection
from lcp.guardrails.pii import PiiVault, find_pii, pii_kinds, redact
from lcp.policy import Action, GuardrailConfig, Policy


@dataclass(frozen=True)
class Finding:
    """One guardrail that fired."""

    stage: str  # input | output
    rule: str
    action: Action
    detail: str

    def as_dict(self) -> dict[str, str]:
        """For logs and the audit chain."""
        return {"stage": self.stage, "rule": self.rule, "action": self.action.value, "detail": self.detail}


class GuardrailBlockedError(Exception):
    """A guardrail blocked the request or the answer."""

    def __init__(self, finding: Finding) -> None:
        super().__init__(f"{finding.rule}: {finding.detail}")
        self.finding = finding


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{n} {k.lower()}" for k, n in sorted(counter.items()))


@dataclass
class InputOutcome:
    """The request as it may go to the model, and what the input guardrails found."""

    request: ChatRequest
    vault: PiiVault
    findings: list[Finding] = field(default_factory=list)
    contains_pii: bool = False
    contains_secrets: bool = False
    injection: InjectionResult = field(default_factory=lambda: InjectionResult(0.0, ()))
    input_pii_values: set[str] = field(default_factory=set)

    @property
    def flagged(self) -> bool:
        """Whether a finding asks for human review."""
        return any(f.action is Action.FLAG for f in self.findings)


def check_input(request: ChatRequest, policy: Policy, rules: GuardrailConfig) -> InputOutcome:
    """Run the input guardrails; raise `GuardrailBlockedError` if one blocks."""
    vault = PiiVault()
    outcome = InputOutcome(request, vault)

    def fire(rule: str, action: Action | None, detail: str) -> None:
        if action is None or action is Action.ALLOW:
            return
        finding = Finding("input", rule, action, detail)
        outcome.findings.append(finding)
        if action is Action.BLOCK:
            raise GuardrailBlockedError(finding)

    untrusted = [m for m in request.messages if m.role in ("user", "tool")]
    untrusted_text = "\n".join(m.content for m in untrusted)

    topics = content.matched_topics(
        "\n".join(m.content for m in request.messages if m.role == "user"), policy.blocked_topics
    )
    if topics:
        fire("topic", rules.topics, "topic: " + ", ".join(topics))

    outcome.injection = score_injection(untrusted_text)
    if outcome.injection.signals and outcome.injection.score >= (rules.injection_threshold or 0.5):
        fire(
            "injection",
            rules.injection,
            f"score {outcome.injection.score:.1f}: " + ", ".join(outcome.injection.signals),
        )

    secrets = Counter[str]()
    for m in request.messages:
        if m.role != "system":
            secrets += content.find_secrets(m.content)
    if secrets:
        outcome.contains_secrets = True
        fire("secrets_input", rules.secrets_input, _counts(secrets))

    pii = Counter[str]()
    for m in request.messages:
        pii += pii_kinds(m.content)
        outcome.input_pii_values |= {value for *_, value in find_pii(m.content)}
    if pii:
        outcome.contains_pii = True
        fire("pii_input", rules.pii_input, _counts(pii))

    if (secrets and rules.secrets_input is Action.REDACT) or (pii and rules.pii_input in (Action.MASK, Action.REDACT)):
        messages: list[ChatMessage] = []
        for m in request.messages:
            text = m.content
            if secrets and rules.secrets_input is Action.REDACT and m.role != "system":
                text = content.redact_secrets(text)
            if pii and rules.pii_input is Action.MASK:
                text = vault.mask(text)
            elif pii and rules.pii_input is Action.REDACT:
                text, _ = redact(text)
            messages.append(ChatMessage(m.role, text, m.name, m.tool_calls, m.tool_call_id))
        outcome.request = request.with_messages(tuple(messages))
    return outcome


@dataclass
class OutputOutcome:
    """The answer as it may go to the caller, and what the output guardrails found."""

    text: str
    findings: list[Finding] = field(default_factory=list)
    schema_valid: bool | None = None
    contains_pii: bool = False

    @property
    def flagged(self) -> bool:
        """Whether a finding asks for human review."""
        return any(f.action is Action.FLAG for f in self.findings)

    @property
    def clean(self) -> bool:
        """No finding at all (only clean answers may be cached)."""
        return not self.findings and not self.contains_pii


def schema_errors(text: str, schema: dict[str, object]) -> str | None:
    """Why `text` is not a JSON document valid against `schema`, or None."""
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    try:
        value = json.loads(body)
    except ValueError:
        return "not valid JSON"
    try:
        jsonschema.validate(value, schema)
    except jsonschema.ValidationError as exc:
        return f"schema: {exc.message[:120]}"
    return None


class OutputGuard:
    """Output checks for one request (used whole for complete answers, in pieces for streams)."""

    def __init__(self, policy: Policy, rules: GuardrailConfig, system_prompt: str, inputs: InputOutcome) -> None:
        self.policy = policy
        self.rules = rules
        self.system_prompt = system_prompt
        self.inputs = inputs
        self.findings: list[Finding] = []
        self.contains_pii = False
        self._seen: set[str] = set()

    def _fire(self, rule: str, action: Action | None, detail: str) -> Action:
        if action is None or action is Action.ALLOW:
            return Action.ALLOW
        if rule not in self._seen:
            self._seen.add(rule)
            self.findings.append(Finding("output", rule, action, detail))
        if action is Action.BLOCK:
            raise GuardrailBlockedError(Finding("output", rule, action, detail))
        return action

    def check_whole(self, text_so_far: str) -> None:
        """Checks that need everything generated so far: canaries and system-prompt leaks."""
        if self.policy.canaries and content.find_canaries(text_so_far, self.policy.canaries):
            self._fire("canary", self.rules.canary, "a canary string appeared in the answer")
        if self.system_prompt and content.leaks_system_prompt(text_so_far, self.system_prompt):
            action = self.rules.system_prompt_leak
            self._fire(
                "system_prompt_leak",
                Action.BLOCK if action is Action.REDACT else action,
                "a long verbatim run of the system prompt",
            )

    def transform(self, segment: str) -> str:
        """PII and link checks on a piece of the answer, then restore this request's placeholders."""
        masked = self.rules.pii_input in (Action.MASK, Action.REDACT)
        keep = set() if masked else self.inputs.input_pii_values
        leaked = Counter(kind for kind, *_, value in find_pii(segment) if value not in keep)
        if leaked:
            self.contains_pii = True
            action = self._fire("output_pii", self.rules.output_pii, _counts(leaked) + " not from this request")
            if action in (Action.REDACT, Action.MASK):
                segment, _ = redact(segment, keep)
        if self.policy.link_allow_list:
            hosts = content.disallowed_links(segment, self.policy.link_allow_list)
            if hosts:
                action = self._fire(
                    "output_links", self.rules.output_links, f"{len(hosts)} link(s) outside the allow-list"
                )
                if action is Action.REDACT:
                    segment = content.redact_links(segment, self.policy.link_allow_list)
        return self.inputs.vault.unmask(segment)

    def check_schema(self, text: str, schema: dict[str, object] | None) -> bool | None:
        """Validate a JSON answer; returns None when no schema was requested."""
        if schema is None:
            return None
        problem = schema_errors(text, schema)
        if problem:
            self._fire("output_schema", self.rules.output_schema, problem)
            return False
        return True


def check_output(
    text: str,
    policy: Policy,
    rules: GuardrailConfig,
    system_prompt: str,
    inputs: InputOutcome,
    schema: dict[str, object] | None,
) -> OutputOutcome:
    """Run the output guardrails on a complete answer; raise `GuardrailBlockedError` if one blocks."""
    guard = OutputGuard(policy, rules, system_prompt, inputs)
    guard.check_whole(text)
    valid = guard.check_schema(text, schema)
    final = guard.transform(text)
    return OutputOutcome(final, guard.findings, valid, guard.contains_pii)


class StreamGuard:
    """Releases a streamed answer piece by piece, holding back a tail so split values are seen whole."""

    HOLD = 64

    def __init__(self, guard: OutputGuard) -> None:
        self.guard = guard
        self.raw = ""
        self.released = 0

    def _cut(self, end: int) -> int:
        """Move a cut point back so it never splits a PII value or a link."""
        window_start = max(0, self.released - self.HOLD)
        window = self.raw[window_start : min(len(self.raw), end + self.HOLD)]
        spans = [(s + window_start, e + window_start) for _, s, e, _ in find_pii(window)]
        spans += [(m.start() + window_start, m.end() + window_start) for m in content.LINK.finditer(window)]
        for start, stop in spans:
            if start < end < stop:
                end = max(self.released, start)
        return end

    def feed(self, piece: str) -> str:
        """Add generated text; return what may be sent now (may be empty)."""
        self.raw += piece
        limit = len(self.raw) - self.HOLD
        if limit <= self.released:
            return ""
        end = max(self.raw.rfind(" ", self.released, limit), self.raw.rfind("\n", self.released, limit))
        if end <= self.released:
            return ""
        end = self._cut(end)
        if end <= self.released:
            return ""
        self.guard.check_whole(self.raw[:end])
        segment = self.raw[self.released : end]
        self.released = end
        return self.guard.transform(segment)

    def finish(self, schema: dict[str, object] | None) -> tuple[str, bool | None]:
        """The rest of the answer, after the final checks, and the schema verdict."""
        self.guard.check_whole(self.raw)
        rest = self.guard.transform(self.raw[self.released :])
        self.released = len(self.raw)
        return rest, self.guard.check_schema(self.raw, schema)
