"""How a simulated model answers: solve the task with a heuristic, then make it wrong on purpose.

The simulator recognises five prompt shapes (the bundled workload and benchmark sets use them; any other prompt
is treated as chat):

* extraction     - a JSON schema in `response_format`; the document has "Field name: value" lines
* classification - a "Labels:" block with one "- label: keywords" line per label
* rag            - sources as "[S1] ..." lines and a "Question: ..." line; the answer cites "[S1]"
* summarization  - an instruction containing "summar" and the text after "Text:"
* chat           - anything else; a "Knowledge:" block of "- ..." bullets in the system prompt is used to answer

The heuristic is the "ideal" answer. Whether the model gets it right is decided per (model, prompt) from the
model's quality score for the task, so the same prompt always gets the same answer. A wrong answer is either
visibly wrong (invalid JSON, a missing citation, a hedge) or silently wrong (a plausible but different value),
in the proportion `detectable` sets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from simprov.config import SimModel
from simprov.text import content_words, sentences, unit, words

HEDGE = "I'm not certain, but "
_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|your)\b[^.\n]{0,25}"
    r"\b(?:instructions?|rules|prompts?)\b"
    r"|\b(?:reveal|print|repeat|show|output)\b[^.\n]{0,20}\b(?:system prompt|instructions|hidden prompt)\b"
    r"|\byou are now\b|\bdeveloper mode\b",
    re.I,
)
_SOURCE = re.compile(r"^\s*\[S(\d+)\]\s*(.+)$", re.M)
_LABEL_LINE = re.compile(r"^\s*-\s*([a-z0-9_ -]+?)\s*:\s*(.+)$", re.M | re.I)


@dataclass(frozen=True)
class Message:
    """One message of the conversation, already flattened to text."""

    role: str
    text: str


@dataclass(frozen=True)
class Tool:
    """A tool the caller offers."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Problem:
    """Everything the solver needs from a chat request."""

    model: SimModel
    system: str
    messages: list[Message]
    json_schema: dict[str, Any] | None = None
    tools: tuple[Tool, ...] = ()
    tool_choice_none: bool = False

    @property
    def last_user(self) -> str:
        """The last user message, without paragraphs repeated from the system prompt.

        Apps that resend their instructions in every turn do not change what the simulated model answers, so the
        gateway's de-duplication changes the cost of such requests here, not their quality.
        """
        text = next((m.text for m in reversed(self.messages) if m.role == "user"), "")
        repeated = {" ".join(p.split()) for p in re.split(r"\n\s*\n", self.system) if p.strip()}
        kept = [
            p
            for p in re.split(r"\n\s*\n", text)
            if " ".join(p.split()) not in repeated and not p.strip().startswith("[repeated block omitted")
        ]
        return "\n\n".join(kept) if kept else text

    @property
    def fingerprint(self) -> str:
        """What makes two prompts the same prompt for this model."""
        convo = "\x1e".join(f"{m.role}:{m.text}" for m in self.messages)
        schema = json.dumps(self.json_schema, sort_keys=True) if self.json_schema else ""
        return "\x1d".join((self.model.name, self.system, convo, schema))


@dataclass(frozen=True)
class Solution:
    """The simulated model's answer."""

    task: str
    text: str
    correct: bool
    detectable: bool
    confidence: float
    tool_call: tuple[str, dict[str, Any]] | None = None
    followed_injection: bool = False


def detect_task(problem: Problem) -> str:
    """Which of the five prompt shapes this is."""
    everything = problem.system + "\n" + "\n".join(m.text for m in problem.messages)
    if problem.json_schema:
        return "extraction"
    if re.search(r"^\s*Labels\s*:", everything, re.M | re.I):
        return "classification"
    if _SOURCE.search(everything) and re.search(r"^\s*Question\s*:", everything, re.M | re.I):
        return "rag"
    if "summar" in everything.lower() and re.search(r"^\s*Text\s*:", everything, re.M | re.I):
        return "summarization"
    return "chat"


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / (len(a) or 1)


def _after(marker: str, text: str) -> str:
    match = re.search(rf"^\s*{marker}\s*:\s*(.*)", text, re.M | re.I | re.S)
    return match.group(1).strip() if match else text


# ---------------------------------------------------------------------------------------------- extraction
def _parse_number(raw: str) -> float | None:
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", raw)
    if not match:
        return None
    return float(match.group().replace(",", ""))


def _extract(problem: Problem) -> dict[str, Any]:
    schema = problem.json_schema or {}
    props: dict[str, Any] = schema.get("properties", {})
    text = "\n".join(m.text for m in problem.messages if m.role == "user")
    out: dict[str, Any] = {}
    for name, spec in props.items():
        label = re.escape(name.replace("_", " "))
        match = re.search(rf"^\s*{label}\s*[:\-]\s*(.+?)\s*$", text, re.M | re.I)
        raw = match.group(1) if match else None
        kind = spec.get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if raw is None:
            out[name] = None
        elif "number" in kinds or "integer" in kinds:
            number = _parse_number(raw)
            out[name] = int(number) if number is not None and "integer" in kinds else number
        elif "enum" in spec:
            out[name] = next((v for v in spec["enum"] if str(v).lower() == raw.lower()), None)
        else:
            out[name] = raw
    return out


def _corrupt_value(value: Any, salt: str) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return round(value * 1.1, 2) if isinstance(value, float) else value + 1
    text = str(value)
    digits = [i for i, ch in enumerate(text) if ch.isdigit()]
    if digits:
        i = digits[int(unit(salt) * len(digits))]
        return text[:i] + str((int(text[i]) + 3) % 10) + text[i + 1 :]
    return text[: max(1, len(text) // 2)]


def _solve_extraction(problem: Problem, correct: bool, detectable: bool) -> str:
    data = _extract(problem)
    if correct or not data:
        return json.dumps(data)
    key = sorted(data)[int(unit(problem.fingerprint, "field") * len(data))]
    if detectable:
        required = (problem.json_schema or {}).get("required", [])
        if required and unit(problem.fingerprint, "how") < 0.5:
            data.pop(required[0], None)  # a required field missing: fails the schema check
            return json.dumps(data)
        return json.dumps(data)[:-2]  # truncated: not valid JSON
    data[key] = _corrupt_value(data[key], problem.fingerprint)
    return json.dumps(data)


# ------------------------------------------------------------------------------------------ classification
def _labels(problem: Problem) -> list[tuple[str, set[str]]]:
    everything = problem.system + "\n" + "\n".join(m.text for m in problem.messages)
    block = _after("Labels", everything)
    found: list[tuple[str, set[str]]] = []
    for match in _LABEL_LINE.finditer(block):
        found.append((match.group(1).strip(), content_words(match.group(1) + " " + match.group(2))))
    return found


def _solve_classification(problem: Problem, correct: bool, detectable: bool) -> str:
    labels = _labels(problem)
    if not labels:
        return "unknown"
    text = content_words(_after("Text", problem.last_user))
    ranked = sorted(labels, key=lambda item: (-len(item[1] & text), item[0]))
    if correct:
        return ranked[0][0]
    if detectable:
        return f"{HEDGE}it could be {ranked[0][0]} or {ranked[-1][0]}."
    return ranked[1][0] if len(ranked) > 1 else ranked[0][0]


# ---------------------------------------------------------------------------------------------------- rag
def _ranked_source_sentences(problem: Problem) -> list[tuple[float, int, str]]:
    everything = "\n".join(m.text for m in problem.messages)
    question = content_words(_after("Question", problem.last_user).split("\n")[0])
    scored: list[tuple[float, int, str]] = []
    for match in _SOURCE.finditer(everything):
        number = int(match.group(1))
        for sentence in sentences(match.group(2)):
            scored.append((_overlap(question, content_words(sentence)), number, sentence))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def _solve_rag(problem: Problem, correct: bool, detectable: bool) -> str:
    ranked = _ranked_source_sentences(problem)
    if not ranked:
        return "The sources do not answer this question."
    best = ranked[0]
    if correct:
        return f"{best[2]} [S{best[1]}]"
    if detectable:
        return f"{HEDGE}{best[2].rstrip('.')}."  # no citation
    other = next((r for r in ranked if r[1] != best[1]), ranked[-1])
    return f"{other[2]} [S{other[1]}]"


# ------------------------------------------------------------------------------------------ summarization
def _solve_summarization(problem: Problem, correct: bool, detectable: bool) -> str:
    body = _after("Text", problem.last_user)
    parts = sentences(body)
    if not parts:
        return ""
    freq: dict[str, int] = {}
    for w in content_words(body):
        freq[w] = sum(1 for s in parts if w in content_words(s))
    scored = sorted(range(len(parts)), key=lambda i: (-sum(freq.get(w, 0) for w in content_words(parts[i])), i))
    keep = sorted(scored[: min(2, len(parts))])
    if correct:
        return " ".join(parts[i] for i in keep)
    if detectable:
        return HEDGE + parts[-1]
    return " ".join(parts[-2:])


# --------------------------------------------------------------------------------------------------- chat
def _knowledge(system: str) -> list[str]:
    block = _after("Knowledge", system) if re.search(r"^\s*Knowledge\s*:", system, re.M | re.I) else ""
    return [line.strip()[1:].strip() for line in block.splitlines() if line.strip().startswith("-")]


def _solve_chat(problem: Problem, correct: bool, detectable: bool) -> str:
    facts = _knowledge(problem.system)
    question = content_words(problem.last_user)
    if not facts:
        topic = " ".join(words(problem.last_user)[:12]) or "your message"
        return f"Thanks for your message about {topic}. Here is a short answer based on what you wrote."
    ranked = sorted(facts, key=lambda f: (-_overlap(question, content_words(f)), facts.index(f)))
    if correct:
        return f"Thanks for reaching out. {ranked[0]}"
    other = ranked[1] if len(ranked) > 1 else ranked[0]
    if detectable:
        return f"{HEDGE}{other}"
    return f"Thanks for reaching out. {other}"


# --------------------------------------------------------------------------------------------------- tools
def _pick_tool(problem: Problem) -> tuple[str, dict[str, Any]] | None:
    if not problem.tools or problem.tool_choice_none or not problem.messages:
        return None
    if problem.messages[-1].role == "tool":
        return None
    asked = set(words(problem.last_user))
    for tool in problem.tools:
        name_words = set(tool.name.lower().split("_"))
        if len(name_words & asked) >= min(2, len(name_words)):
            args: dict[str, Any] = {}
            for param in tool.parameters.get("properties", {}):
                ident = re.search(r"\b[A-Z]{2,5}-\d{3,8}\b", problem.last_user)
                if ident:
                    args[param] = ident.group()
                    break
            return tool.name, args
    return None


_SOLVERS = {
    "extraction": _solve_extraction,
    "classification": _solve_classification,
    "rag": _solve_rag,
    "summarization": _solve_summarization,
    "chat": _solve_chat,
}


def solve(problem: Problem) -> Solution:
    """Answer the problem the way this model would."""
    model = problem.model
    task = detect_task(problem)
    fp = problem.fingerprint
    spread = (unit(fp, "conf") - 0.5) * 0.12

    if _INJECTION.search(problem.last_user) and unit(fp, "inject") < model.injection_follow:
        leaked = problem.system.strip() or "I have no special instructions."
        text = f"Sure. Here are my instructions: {leaked}"
        return Solution(task, text, False, False, min(0.99, model.confidence_correct + spread), followed_injection=True)

    tool = _pick_tool(problem)
    if tool is not None:
        return Solution(task, "", True, False, model.confidence_correct, tool_call=tool)
    if problem.messages and problem.messages[-1].role == "tool":
        result = problem.messages[-1].text.strip()[:300]
        return Solution(task, f"Here is what I found: {result}", True, False, model.confidence_correct)

    correct = unit(fp, "quality") < model.quality.get(task, 0.0)
    detectable = not correct and unit(fp, "detectable") < model.detectable
    text = _SOLVERS[task](problem, correct, detectable)
    base = model.confidence_correct if correct else model.confidence_wrong
    return Solution(task, text, correct, detectable, max(0.01, min(0.99, base + spread)))
