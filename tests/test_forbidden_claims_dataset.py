"""Contract tests for the annotated forbidden_claims.

The decisive property is that every reference answer scores claim_correctness 1.0. A claim
that fires on the correct answer is not detecting a falsehood — it is detecting vocabulary,
and it would penalise exactly the answers it exists to clear. This is the mirror of the
required_facts contract, where the reference answer must score completeness 1.0.

The negative control matters equally: an answer built from each annotated falsehood must be
caught, otherwise the test above would also pass for a claim set that never fires at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.claims import score_claim_correctness
from app.schemas.rag_eval import RagEvaluationDataset

DATASET_PATH = Path("data/evals/deepseek_academic_prompts_eval.json")


@pytest.fixture(scope="module")
def dataset() -> RagEvaluationDataset:
    if not DATASET_PATH.exists():
        pytest.skip(f"{DATASET_PATH} is not available")
    return RagEvaluationDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))


def test_the_dataset_annotates_forbidden_claims(dataset: RagEvaluationDataset) -> None:
    total = sum(len(case.forbidden_claims) for case in dataset.cases)

    assert total >= 15, f"only {total} forbidden claims annotated"


def test_no_reference_answer_trips_a_forbidden_claim(dataset: RagEvaluationDataset) -> None:
    """The load-bearing check: a correct answer must score 1.0."""
    failures: list[str] = []
    for case in dataset.cases:
        if not case.forbidden_claims or not case.reference_answer:
            continue
        result = score_claim_correctness(
            forbidden_claims=case.forbidden_claims, answer=case.reference_answer
        )
        for item in result.claims:
            if item.violated:
                failures.append(
                    f"{case.case_id}/{item.claim_id} fired on the reference answer "
                    f"via {item.matched_anchors}"
                )

    assert failures == []


def test_no_evidence_text_trips_a_forbidden_claim(dataset: RagEvaluationDataset) -> None:
    """A claim must not fire on the document's own wording.

    Stronger than the reference-answer check: the evidence is what the claim is supposed to
    contradict, so a claim matching it would be asserting the document contradicts itself.
    """
    failures: list[str] = []
    for case in dataset.cases:
        if not case.forbidden_claims:
            continue
        evidence_text = "\n".join(span.text for span in case.relevant_evidence)
        result = score_claim_correctness(
            forbidden_claims=case.forbidden_claims, answer=evidence_text
        )
        for item in result.claims:
            if item.violated:
                failures.append(
                    f"{case.case_id}/{item.claim_id} fired on its own evidence "
                    f"via {item.matched_anchors}"
                )

    assert failures == []


def test_each_annotated_falsehood_is_actually_detectable(dataset: RagEvaluationDataset) -> None:
    """Negative control: an answer asserting the falsehood must be caught.

    Without this, a claim whose anchors never match anything would satisfy every test above.
    """
    undetectable: list[str] = []
    for case in dataset.cases:
        for claim in case.forbidden_claims:
            # Build the minimal answer that asserts this claim: all its anchors together.
            asserted = "，".join(claim.anchors) + "。"
            result = score_claim_correctness(forbidden_claims=[claim], answer=asserted)
            if result.correctness != 0.0:
                undetectable.append(f"{case.case_id}/{claim.claim_id}")

    assert undetectable == []


def test_claim_ids_are_unique_within_a_case(dataset: RagEvaluationDataset) -> None:
    for case in dataset.cases:
        ids = [claim.claim_id for claim in case.forbidden_claims]

        assert len(ids) == len(set(ids)), case.case_id


def test_contradicting_evidence_points_at_real_evidence(dataset: RagEvaluationDataset) -> None:
    """A dangling reference would break checking a violation against the span ruling it out."""
    dangling: list[str] = []
    for case in dataset.cases:
        available = {span.evidence_id for span in case.relevant_evidence}
        for claim in case.forbidden_claims:
            for evidence_id in claim.contradicted_by:
                if evidence_id not in available:
                    dangling.append(f"{case.case_id}/{claim.claim_id}->{evidence_id}")

    assert dangling == []


def test_every_claim_names_the_evidence_that_rules_it_out(dataset: RagEvaluationDataset) -> None:
    """Without a citation, a violation cannot be checked against the document."""
    uncited = [
        f"{case.case_id}/{claim.claim_id}"
        for case in dataset.cases
        for claim in case.forbidden_claims
        if not claim.contradicted_by
    ]

    assert uncited == []


def test_declared_alternatives_reference_a_real_anchor(dataset: RagEvaluationDataset) -> None:
    orphans: list[str] = []
    for case in dataset.cases:
        for claim in case.forbidden_claims:
            for key in claim.alternatives:
                if key not in claim.anchors:
                    orphans.append(f"{case.case_id}/{claim.claim_id}:{key}")

    assert orphans == []


def test_no_anchor_is_markup_or_too_short_to_be_prose(dataset: RagEvaluationDataset) -> None:
    """Guards a defect class found in the first real gold-mode run.

    The claim `h2-headings` declared `##` as an alternative for 二级标题. It fired on an answer
    whose own markdown headings contained `##` — the answer never claimed anything about
    heading levels. A falsehood asserted in prose has to be detected in prose: punctuation and
    markup are structure, not assertions.
    """
    import re

    offenders: list[str] = []
    for case in dataset.cases:
        for claim in case.forbidden_claims:
            for anchor in claim.anchors:
                for variant in [anchor, *claim.alternatives.get(anchor, [])]:
                    stripped = re.sub(r"\s+", "", variant)
                    if re.fullmatch(r"[^\w一-鿿]+", stripped) or len(stripped) < 2:
                        offenders.append(f"{case.case_id}/{claim.claim_id}: {variant!r}")

    assert offenders == []


def test_no_claim_fires_on_another_cases_reference_answer(
    dataset: RagEvaluationDataset,
) -> None:
    """Every reference answer is a true statement about the corpus, whichever case it belongs to.

    So a claim firing on *another* case's reference answer is detecting shared vocabulary, not
    a falsehood. This caught the real defect that a bare count cannot be a claim: the corpus
    contains a correct two-column instruction, so `两列` alone would punish an answer for
    correctly mentioning it — which is exactly how `abstract-components/includes-limitations`
    slipped through review (the corpus does ask for 局限性, in a different abstract instruction).

    Counts must therefore be bound to what they count: 表格有两列, not 两列.
    """
    collisions: list[str] = []
    for case in dataset.cases:
        for claim in case.forbidden_claims:
            for other in dataset.cases:
                if other.case_id == case.case_id or not other.reference_answer:
                    continue
                result = score_claim_correctness(
                    forbidden_claims=[claim], answer=other.reference_answer
                )
                if result.correctness == 0.0:
                    collisions.append(
                        f"{case.case_id}/{claim.claim_id} fires on {other.case_id} "
                        f"via {result.claims[0].matched_variants}"
                    )

    assert collisions == []


def test_a_markdown_formatted_answer_does_not_trip_any_claim(
    dataset: RagEvaluationDataset,
) -> None:
    """Regression for the same defect, from the answer side.

    Real answers are markdown: headings, bold, list markers. None of that is an assertion, so
    wrapping each reference answer in markdown scaffolding must not create a violation.
    """
    failures: list[str] = []
    for case in dataset.cases:
        if not case.forbidden_claims or not case.reference_answer:
            continue
        decorated = (
            f"## 一、要求\n\n- **{case.reference_answer}**\n\n"
            f"## 二、补充\n\n1. 以上为文档要求。\n> 引用原文\n"
        )
        result = score_claim_correctness(
            forbidden_claims=case.forbidden_claims, answer=decorated
        )
        for item in result.claims:
            if item.violated:
                failures.append(
                    f"{case.case_id}/{item.claim_id} fired via {item.matched_variants}"
                )

    assert failures == []


def test_completeness_and_correctness_are_independent_on_real_data(
    dataset: RagEvaluationDataset,
) -> None:
    """§5.4: the two directions must be able to disagree.

    Demonstrated on a real case: an answer that states every required fact *and* appends an
    annotated falsehood scores completeness 1.0 with correctness below 1.0. If one metric
    could be derived from the other, this combination would be impossible.
    """
    from app.rag.facts import score_fact_completeness

    checked = 0
    for case in dataset.cases:
        if not case.forbidden_claims or not case.reference_answer or not case.required_facts:
            continue
        claim = case.forbidden_claims[0]
        poisoned = case.reference_answer + "".join(claim.anchors) + "。"

        completeness = score_fact_completeness(
            required_facts=case.required_facts, answer=poisoned
        )
        correctness = score_claim_correctness(
            forbidden_claims=case.forbidden_claims, answer=poisoned
        )

        assert completeness.completeness == 1.0, f"{case.case_id}: {completeness.missing_fact_ids}"
        assert correctness.correctness is not None and correctness.correctness < 1.0, case.case_id
        checked += 1

    assert checked >= 10, f"only {checked} cases exercised this"
