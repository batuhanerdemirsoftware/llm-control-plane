"""Deterministic scorers shared by the benchmarks, the optimization audit, shadow comparisons and the cascade.

* extraction     - field-level exact match against the expected JSON (numbers compared to the cent), plus
                   whether the answer is valid against the schema
* classification - exact label match (case-insensitive, surrounding punctuation ignored)
* rag            - token F1 of the answer against the reference, and citation precision/recall against the
                   sources that support the answer
* summarization  - ROUGE-L F1 and ROUGE-1 F1 against a reference summary
* chat           - token F1 against a reference answer
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")
_CITATION = re.compile(r"\[S(\d+)\]")
HEDGE = re.compile(
    r"\b(?:i'?m not (?:certain|sure)|i am not (?:certain|sure)|i don'?t know|cannot determine|unclear)\b", re.I
)


def tokens(text: str) -> list[str]:
    """Lower-case word tokens."""
    return _WORD.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1."""
    pred, ref = tokens(prediction), tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def _lcs(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 (longest common subsequence of tokens)."""
    pred, ref = tokens(prediction), tokens(reference)
    if not pred or not ref:
        return 0.0
    lcs = _lcs(pred, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


def rouge_1(prediction: str, reference: str) -> float:
    """ROUGE-1 F1 (unigram overlap); the same as token F1."""
    return token_f1(prediction, reference)


def parse_json(text: str) -> Any:
    """JSON from a model answer (a Markdown fence around it is tolerated); None if it is not JSON."""
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    try:
        return json.loads(body)
    except ValueError:
        return None


def _same(a: Any, b: Any) -> bool:
    if (
        isinstance(a, int | float)
        and isinstance(b, int | float)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return round(float(a), 2) == round(float(b), 2)
    if isinstance(a, str) and isinstance(b, str):
        return " ".join(a.split()).lower() == " ".join(b.split()).lower()
    return bool(a == b)


def field_accuracy(prediction: str, expected: dict[str, Any]) -> float:
    """Share of expected fields the answer got exactly right (0 when it is not JSON)."""
    value = parse_json(prediction)
    if not isinstance(value, dict) or not expected:
        return 0.0
    return sum(1 for k, v in expected.items() if k in value and _same(value[k], v)) / len(expected)


def label_match(prediction: str, label: str) -> float:
    """1.0 when the answer is exactly the label."""
    cleaned = prediction.strip().strip(".!\"'`").strip().lower()
    return float(cleaned == label.lower())


def citations(text: str) -> set[int]:
    """Source numbers cited as [S#]."""
    return {int(n) for n in _CITATION.findall(text)}


def citation_scores(prediction: str, supporting: set[int]) -> tuple[float, float]:
    """Citation precision and recall against the sources that support the answer."""
    cited = citations(prediction)
    if not cited:
        return 0.0, 0.0
    hit = len(cited & supporting)
    return hit / len(cited), (hit / len(supporting) if supporting else 0.0)


def agreement(primary: str, candidate: str, task: str) -> float:
    """How closely a shadow model's answer matches the primary's (no reference needed)."""
    if task == "extraction":
        a, b = parse_json(primary), parse_json(candidate)
        if isinstance(a, dict) and isinstance(b, dict):
            keys = set(a) | set(b)
            return sum(1 for k in keys if k in a and k in b and _same(a[k], b[k])) / len(keys) if keys else 1.0
        return float(a == b)
    if task == "classification":
        return label_match(candidate, primary.strip().strip(".!\"'`"))
    return token_f1(candidate, primary)
