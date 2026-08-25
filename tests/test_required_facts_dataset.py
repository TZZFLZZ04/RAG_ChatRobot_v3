"""Contract tests for the annotated required_facts.

The decisive property is that the reference answer scores 1.0. If it does not, the anchors are
wrong and a correct answer would be reported as a missing fact — the metric would punish
exactly the answers it exists to reward.

The negative control matters just as much: a vague wrong answer must not score 1.0, otherwise
the check above proves nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.facts import score_fact_completeness
from app.schemas.rag_eval import RagEvaluationDataset, RagRequiredFact

DATASET_PATH = Path("data/evals/deepseek_academic_prompts_eval.json")


@pytest.fixture(scope="module")
def dataset() -> RagEvaluationDataset:
    if not DATASET_PATH.exists():
        pytest.skip(f"{DATASET_PATH} is not available")
    return RagEvaluationDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))


def test_every_case_declares_required_facts(dataset: RagEvaluationDataset) -> None:
    missing = [case.case_id for case in dataset.cases if not case.required_facts]

    assert missing == []


def test_reference_answers_cover_every_anchor(dataset: RagEvaluationDataset) -> None:
    """Guards against anchors drifting into wordings the correct answer does not use."""
    failures: list[tuple[str, str, list[str]]] = []
    for case in dataset.cases:
        if not case.required_facts or not case.reference_answer:
            continue
        result = score_fact_completeness(
            required_facts=case.required_facts, answer=case.reference_answer
        )
        for item in result.facts:
            if not item.covered:
                failures.append((case.case_id, item.fact_id, item.missing_anchors))

    assert failures == []


def test_a_vague_wrong_answer_does_not_score_complete(dataset: RagEvaluationDataset) -> None:
    """Negative control: without this, the check above would pass for a no-op metric."""
    scored = 0
    for case in dataset.cases:
        if not case.required_facts:
            continue
        result = score_fact_completeness(
            required_facts=case.required_facts, answer="这个问题的答案需要具体情况具体分析。"
        )
        scored += 1
        assert result.completeness != 1.0, case.case_id
    assert scored >= 30


def test_fact_ids_are_unique_within_a_case(dataset: RagEvaluationDataset) -> None:
    for case in dataset.cases:
        ids = [fact.fact_id for fact in case.required_facts]
        assert len(ids) == len(set(ids)), case.case_id


def test_fact_evidence_ids_point_at_real_evidence(dataset: RagEvaluationDataset) -> None:
    """A dangling reference would break tracing a missed fact back to its evidence."""
    dangling: list[str] = []
    for case in dataset.cases:
        available = {span.evidence_id for span in case.relevant_evidence}
        for fact in case.required_facts:
            for evidence_id in fact.evidence_ids:
                if evidence_id not in available:
                    dangling.append(f"{case.case_id}/{fact.fact_id}->{evidence_id}")

    assert dangling == []


def test_every_fact_has_at_least_one_anchor(dataset: RagEvaluationDataset) -> None:
    for case in dataset.cases:
        for fact in case.required_facts:
            assert fact.anchors, f"{case.case_id}/{fact.fact_id}"


def test_declared_alternatives_reference_a_real_anchor(dataset: RagEvaluationDataset) -> None:
    """A synonym keyed to a non-existent anchor would silently never apply."""
    orphans: list[str] = []
    for case in dataset.cases:
        for fact in case.required_facts:
            for key in fact.alternatives:
                if key not in fact.anchors:
                    orphans.append(f"{case.case_id}/{fact.fact_id}:{key}")

    assert orphans == []


def test_weights_are_positive(dataset: RagEvaluationDataset) -> None:
    for case in dataset.cases:
        for fact in case.required_facts:
            assert fact.weight > 0, f"{case.case_id}/{fact.fact_id}"


def test_restating_the_question_does_not_score_complete(dataset: RagEvaluationDataset) -> None:
    """§5.4's motivating counter-example, run against the real annotations."""
    for case in dataset.cases:
        if not case.required_facts:
            continue
        echo = case.query
        result = score_fact_completeness(required_facts=case.required_facts, answer=echo)

        assert result.completeness != 1.0, case.case_id


def test_facts_are_traceable_to_a_fact_id_when_missing() -> None:
    fact = RagRequiredFact(
        fact_id="traceable", description="d", anchors=["不存在的锚点"], evidence_ids=[]
    )

    result = score_fact_completeness(required_facts=[fact], answer="无关内容。")

    assert result.missing_fact_ids == ["traceable"]
