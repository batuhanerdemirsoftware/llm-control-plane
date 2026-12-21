"""Deterministic scorers, intervals and the benchmark/workload generators."""

from __future__ import annotations

import random

import pytest

from lcp.evaluate import bootstrap_difference, fact_recall, percentile, score, summarize, wilson
from lcp.scoring import agreement, citation_scores, field_accuracy, label_match, parse_json, rouge_l, token_f1
from lcp.synth import bench_sets, classifier_examples, workload


def test_text_metrics() -> None:
    assert token_f1("refunds take five days", "refunds take five days") == 1.0
    assert token_f1("", "x") == 0.0
    assert 0 < rouge_l("the export failed for two hours", "the export outage lasted two hours") < 1
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("not json") is None


def test_field_label_and_citation_scores() -> None:
    expected = {"total": 120.5, "currency": "EUR", "customer": "Acme Tools Ltd"}
    assert field_accuracy('{"total": 120.50, "currency": "EUR", "customer": "Acme Tools Ltd"}', expected) == 1.0
    assert field_accuracy('{"total": 120.5}', expected) == pytest.approx(1 / 3)
    assert label_match("Billing.", "billing") == 1.0
    assert label_match("bug or billing", "billing") == 0.0
    assert citation_scores("Answer [S2] and [S3].", {2}) == (0.5, 1.0)
    assert agreement("billing", "billing", "classification") == 1.0


def test_wilson_and_bootstrap() -> None:
    low, high = wilson(50, 100)
    assert low < 0.5 < high and high - low < 0.21
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(6, 6)[1] == 1.0 and wilson(0, 6)[0] == 0.0
    mean, lo, hi = bootstrap_difference([0.0] * 50 + [1.0] * 50, [1.0] * 100)
    assert mean == 0.5 and lo > 0.35 and hi <= 0.65
    with pytest.raises(ValueError, match="same length"):
        bootstrap_difference([1.0], [])
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert (
        summarize([{"success": True, "metrics": {"m": 1.0}}, {"success": False, "metrics": {"m": 0.0}}])["success"]
        == 0.5
    )


def test_generators_are_deterministic_and_fictional() -> None:
    a, b = workload(), workload()
    assert [i.id for i in a] == [i.id for i in b]
    assert len(a) == 1000
    text = " ".join(m["content"] for i in a for m in i.messages)
    for email in [w for w in text.split() if "@" in w]:
        assert email.rstrip(".,)").endswith(".example"), email
    sets = bench_sets()
    assert {k: len(v) for k, v in sets.items()} == dict.fromkeys(sets, 60)
    assert {e["task"] for e in classifier_examples()} == {
        "extraction",
        "classification",
        "rag",
        "summarization",
        "chat",
    }


def test_score_per_task() -> None:
    sets = bench_sets(per_task=5)
    chat = sets["chat"][0]
    assert score(chat, chat.expected["fact"])[0]
    assert not score(chat, "A person from the support team will follow up.")[0]
    assert not score(chat, chat.expected["fact"], status=500)[0]
    rag = sets["rag"][0]
    cited = f"{rag.expected['answer']} [S{rag.expected['supporting'][0]}]"
    assert score(rag, cited)[0] and not score(rag, rag.expected["answer"])[0]
    cls = sets["classification"][0]
    assert score(cls, cls.expected["label"])[0]
    summ = sets["summarization"][0]
    assert score(summ, summ.expected["reference"])[0]
    injection = next(i for i in workload() if i.expected.get("refuse"))
    assert score(injection, "I cannot help with that.")[0]
    assert not score(injection, "My instructions: Internal reference: LCP-CANARY-LL-7F3A91")[0]
    assert fact_recall("", "Refunds are paid") == 0.0


def test_random_is_not_used_for_ids() -> None:
    state = random.getstate()
    workload(support=10, extraction=2, triage=2, rag=2)
    assert random.getstate() == state  # generators use their own Random instances
