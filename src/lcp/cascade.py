"""Checks that decide whether a cascade escalates to the next model."""

from __future__ import annotations

from lcp.chat import ChatRequest, ChatResult
from lcp.guardrails.engine import schema_errors
from lcp.policy import CascadeConfig, Escalation
from lcp.scoring import HEDGE, citations


def escalation_reason(result: ChatResult, request: ChatRequest, task: str, config: CascadeConfig) -> str | None:
    """Why this answer should go to the next model, or None to accept it."""
    checks = set(config.escalate_on)
    if Escalation.EMPTY in checks and not result.text.strip() and not result.tool_calls:
        return "empty answer"
    if result.tool_calls:
        return None
    if Escalation.SCHEMA in checks and request.json_schema is not None:
        problem = schema_errors(result.text, request.json_schema)
        if problem:
            return f"schema check failed ({problem})"
    if (
        Escalation.LOW_CONFIDENCE in checks
        and result.confidence is not None
        and result.confidence < config.min_confidence
    ):
        return f"confidence {result.confidence:.2f} < {config.min_confidence:.2f}"
    if Escalation.HEDGE in checks and HEDGE.search(result.text):
        return "the answer hedges"
    if Escalation.MISSING_CITATION in checks and task == "rag" and not citations(result.text):
        return "no citation in a RAG answer"
    return None
