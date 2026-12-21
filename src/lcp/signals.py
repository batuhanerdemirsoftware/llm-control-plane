"""Cheap request signals for task-aware routing, and an optional small classifier.

The signals are computed in microseconds from the request itself: prompt length, a requested JSON schema, tools,
the language, the number of turns and the shape of the prompt. The classifier is a multinomial naive Bayes over
words, trained at start-up on `data/task-classifier.jsonl` (a few hundred labelled synthetic prompts); a route
uses it with `task: classifier`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from lcp.chat import ChatRequest
from lcp.policy import TASKS

_WORD = re.compile(r"[a-zà-ÿğışçöü]+", re.I)
_STOP = {
    "en": {"the", "and", "is", "are", "you", "what", "how", "with", "for", "this", "that", "my", "can", "please"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "ich", "sie", "mit", "für", "bitte", "wie", "ein", "eine"},
    "fr": {"le", "la", "les", "et", "est", "pas", "je", "vous", "avec", "pour", "une", "des", "que", "merci"},
    "es": {"el", "la", "los", "y", "es", "no", "yo", "usted", "con", "para", "una", "que", "por", "gracias"},
    "tr": {"ve", "bir", "bu", "için", "ile", "ne", "nasıl", "mi", "mı", "değil", "ben", "siz", "lütfen", "çok"},
}


def detect_language(text: str) -> str:
    """The most likely of en/de/fr/es/tr from stop words; `und` (undetermined) when nothing matches."""
    tokens = [t.lower() for t in _WORD.findall(text[:4000])]
    scores = {lang: sum(1 for t in tokens if t in words) for lang, words in _STOP.items()}
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] >= 2 else "und"


def heuristic_task(request: ChatRequest) -> tuple[str, str]:
    """The task from the prompt's shape, and the reason."""
    text = request.system + "\n" + "\n".join(m.content for m in request.conversation)
    if request.json_schema is not None:
        return "extraction", "a JSON schema is requested"
    if re.search(r"^\s*Labels\s*:", text, re.M | re.I) or re.search(r"\bclassify\b", text, re.I):
        return "classification", "the prompt lists labels to choose from"
    if re.search(r"^\s*\[S\d+\]", text, re.M) or re.search(r"^\s*(?:context|sources)\s*:", text, re.M | re.I):
        return "rag", "the prompt carries numbered sources"
    if re.search(r"\bsummar(?:y|ise|ize)\b", text, re.I):
        return "summarization", "the prompt asks for a summary"
    return "chat", "no other task shape matched"


@dataclass
class NaiveBayes:
    """A multinomial naive Bayes text classifier with Laplace smoothing."""

    priors: dict[str, float] = field(default_factory=dict)
    likelihoods: dict[str, dict[str, float]] = field(default_factory=dict)
    unseen: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def tokens(text: str) -> list[str]:
        """Lower-case words of three or more letters."""
        return [t.lower() for t in _WORD.findall(text) if len(t) >= 3]

    @classmethod
    def train(cls, examples: list[tuple[str, str]]) -> NaiveBayes:
        """Fit on (text, label) pairs."""
        counts: dict[str, Counter[str]] = {}
        docs: Counter[str] = Counter()
        for text, label in examples:
            docs[label] += 1
            counts.setdefault(label, Counter()).update(cls.tokens(text))
        vocabulary = {w for c in counts.values() for w in c}
        model = cls()
        total_docs = sum(docs.values())
        for label, counter in counts.items():
            total = sum(counter.values()) + len(vocabulary)
            model.priors[label] = math.log(docs[label] / total_docs)
            model.likelihoods[label] = {w: math.log((n + 1) / total) for w, n in counter.items()}
            model.unseen[label] = math.log(1 / total)
        return model

    def predict(self, text: str) -> tuple[str, float]:
        """The most likely label and its posterior probability."""
        words = self.tokens(text)
        scores = {
            label: prior + sum(self.likelihoods[label].get(w, self.unseen[label]) for w in words)
            for label, prior in self.priors.items()
        }
        best = max(scores, key=lambda k: scores[k])
        top = scores[best]
        total = sum(math.exp(s - top) for s in scores.values())
        return best, 1.0 / total


def load_classifier(path: Path) -> NaiveBayes | None:
    """Train the classifier from a JSONL file of {"text", "task"} rows, or None if the file is missing."""
    if not path.exists():
        return None
    examples = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["task"] in TASKS:
                examples.append((row["text"], row["task"]))
    return NaiveBayes.train(examples) if examples else None


@dataclass(frozen=True)
class Signals:
    """What the router knows about a request before choosing a model."""

    task: str
    task_reason: str
    prompt_tokens: int
    has_schema: bool
    has_tools: bool
    language: str
    turns: int

    def as_dict(self) -> dict[str, object]:
        """For the request log (no prompt text)."""
        return {
            "task": self.task,
            "task_reason": self.task_reason,
            "prompt_tokens": self.prompt_tokens,
            "has_schema": self.has_schema,
            "has_tools": self.has_tools,
            "language": self.language,
            "turns": self.turns,
        }


def compute_signals(request: ChatRequest, mode: str, classifier: NaiveBayes | None) -> Signals:
    """Signals for routing; `mode` is the route's `task` setting."""
    if mode in TASKS:
        task, reason = mode, "fixed by the route"
    elif mode == "classifier" and classifier is not None and request.json_schema is None:
        task, probability = classifier.predict(request.system + "\n" + request.last_user)
        reason = f"classifier: {probability:.0%} {task}"
    else:
        task, reason = heuristic_task(request)
    return Signals(
        task=task,
        task_reason=reason,
        prompt_tokens=request.prompt_tokens(),
        has_schema=request.json_schema is not None,
        has_tools=bool(request.tools),
        language=detect_language(request.last_user),
        turns=sum(1 for m in request.messages if m.role == "user"),
    )
