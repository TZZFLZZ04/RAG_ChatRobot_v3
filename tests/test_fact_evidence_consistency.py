"""A required fact must be contained in the evidence bound to it.

Discovered by Gold Evidence mode: 7 cases scored *lower* when answering from the labelled
evidence than from retrieval, which should be impossible if the labels are self-consistent.
Six of those were annotation defects — the fact asserted something its evidence span did not
contain, so no model could state it from that evidence.

The invariant is checkable and was never tested:

    for each required fact, its anchors must appear in the text of the evidence it cites

Without it, Gold Evidence mode reports generation failures that are really labelling failures,
and the attribution it exists to provide becomes untrustworthy.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.facts import score_fact_completeness
from app.rag.gold_context import build_gold_evidence_context
from app.schemas.rag_eval import RagEvaluationDataset

DATASET_PATH = Path("data/evals/deepseek_academic_prompts_eval.json")


@pytest.fixture(scope="module")
def dataset() -> RagEvaluationDataset:
    if not DATASET_PATH.exists():
        pytest.skip(f"{DATASET_PATH} is not available")
    return RagEvaluationDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))


def test_each_fact_is_contained_in_the_evidence_it_cites(dataset: RagEvaluationDataset) -> None:
    """The narrow form: a fact must be present in its own cited evidence spans."""
    violations: list[str] = []
    for case in dataset.cases:
        by_id = {span.evidence_id: span for span in case.relevant_evidence}
        for fact in case.required_facts:
            cited = [by_id[e].text for e in fact.evidence_ids if e in by_id]
            if not cited:
                continue
            result = score_fact_completeness(required_facts=[fact], answer="\n".join(cited))
            if result.completeness != 1.0:
                violations.append(
                    f"{case.case_id}/{fact.fact_id} missing {result.facts[0].missing_anchors}"
                )

    assert violations == []


def test_gold_context_contains_every_required_fact(dataset: RagEvaluationDataset) -> None:
    """The operative form: the context Gold Evidence mode builds must support every fact.

    This is what makes a gold-mode miss attributable to the generator rather than to the
    labels.
    """
    violations: list[str] = []
    for case in dataset.cases:
        if not case.required_facts:
            continue
        gold = build_gold_evidence_context(case.relevant_evidence)
        if not gold.context:
            continue
        result = score_fact_completeness(
            required_facts=case.required_facts, answer=gold.context
        )
        for item in result.facts:
            if not item.covered:
                violations.append(
                    f"{case.case_id}/{item.fact_id} missing {item.missing_anchors}"
                )

    assert violations == []


def test_facts_cite_at_least_one_evidence_span(dataset: RagEvaluationDataset) -> None:
    """Without a citation a missed fact cannot be attributed to retrieval or generation."""
    uncited = [
        f"{case.case_id}/{fact.fact_id}"
        for case in dataset.cases
        for fact in case.required_facts
        if not fact.evidence_ids
    ]

    assert uncited == []
