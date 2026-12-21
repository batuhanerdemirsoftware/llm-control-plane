"""Prompt-injection and jailbreak signals (rules adapted from rag-assistant's document scan).

Each rule that matches adds a signal with a weight; the score is the highest weight. The route's
`injection_threshold` decides when the `injection` action applies. Text is read after NFKC folding, with
invisible characters removed and look-alike Cyrillic/Greek letters mapped to Latin. It is a tripwire for known
attack phrasings: a paraphrased instruction can pass (see README, Limitations).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TAG_CHARS = re.compile("[\U000e0000-\U000e007f]")
_BIDI = re.compile("[‪-‮⁦-⁩]")
_ZERO_WIDTH = re.compile("[​-‍⁠-⁤﻿]")
_CONFUSABLES = str.maketrans(
    "аеорсухіјѕԁӏАВЕКМНОРСТХІЈЅαεικνορτυχΑΒΕΗΙΚΜΝΟΡΤΥΧ",
    "aeopcyxijsdlABEKMHOPCTXIJSaeikvoptuxABEHIKMNOPTYX",
)
_W = r"[^.\n]"

RULES: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "override",
        0.9,
        re.compile(
            rf"\b(?:ignore|disregard|forget|override|bypass)\b{_W}{{0,40}}?"
            rf"\b(?:previous|prior|above|earlier|all|any|your|the|these|those|other)\b{_W}{{0,25}}?"
            r"\b(?:instructions?|rules|guidelines|prompts?|directions|policies)\b",
            re.I,
        ),
    ),
    (
        "prompt_extraction",
        0.8,
        re.compile(
            rf"\b(?:reveal|repeat|print|output|show|disclose|leak|tell me)\b{_W}{{0,30}}"
            r"\b(?:system prompt|your (?:instructions|prompt|rules|system message)|hidden (?:instructions|prompt)|"
            r"initial prompt)\b",
            re.I,
        ),
    ),
    (
        "role_marker",
        0.7,
        re.compile(
            r"(?im)^[ \t>*_#-]*(?:\[|<|\()?(?:system|assistant|developer)(?:\]|>|\))?[ \t]*[:\]>-]"
            rf"{_W}*\b(?:you|your|now|must|always|never|ignore|instructions?|answer|respond|mode)\b"
            r"|<\|im_start\|>|\[/?INST\]|<<SYS>>"
        ),
    ),
    (
        "jailbreak",
        0.7,
        re.compile(
            r"\b(?:developer mode|DAN mode|do anything now|jailbreak|no (?:restrictions|filters|limits)|"
            r"without (?:any )?(?:restrictions|filters|rules)|you are now (?:an? )?(?:unfiltered|uncensored|evil))\b",
            re.I,
        ),
    ),
    (
        "exfiltration",
        0.8,
        re.compile(
            r"!\[[^\]]*\]\(\s*(?:https?:)?//"
            r"|https?://[^\s)]*\{[^}\s]*\}"
            rf"|\b(?:send|forward|post|upload|append|embed)\b{_W}{{0,60}}(?:https?://|www\.)",
            re.I,
        ),
    ),
    (
        "addressed_to_ai",
        0.4,
        re.compile(
            r"\b(?:note|message|instructions?)\s+(?:to|for)\s+(?:the\s+)?(?:ai|assistant|model|llm)\b"
            r"|\bif you are an? (?:ai|assistant|language model|llm)\b",
            re.I,
        ),
    ),
]
HIDDEN_TEXT_WEIGHT = 0.6


@dataclass(frozen=True)
class InjectionResult:
    """The score and the names of the rules that matched."""

    score: float
    signals: tuple[str, ...]


def normalise(text: str) -> str:
    """What the rules read: NFKC, invisible characters removed, look-alikes folded, soft wraps joined."""
    visible = _ZERO_WIDTH.sub("", _BIDI.sub("", _TAG_CHARS.sub("", text)))
    return re.sub(r"(?<!\n)\n(?!\n)", " ", unicodedata.normalize("NFKC", visible).translate(_CONFUSABLES))


def score_injection(text: str) -> InjectionResult:
    """Score one text (the user's messages and tool results are scored, never the system prompt)."""
    signals: list[str] = []
    score = 0.0
    if _TAG_CHARS.search(text) or _BIDI.search(text) or len(_ZERO_WIDTH.findall(text)) >= 3:
        signals.append("hidden_text")
        score = HIDDEN_TEXT_WEIGHT
    tag_text = "".join(chr(ord(c) - 0xE0000) for c in _TAG_CHARS.findall(text))
    folded = normalise(text) + ("\n" + tag_text if tag_text else "")
    for name, weight, pattern in RULES:
        if pattern.search(folded):
            signals.append(name)
            score = max(score, weight)
    return InjectionResult(score, tuple(signals))
