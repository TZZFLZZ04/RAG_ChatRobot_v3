"""Alternative evidence: OR within a group, AND across groups.

The corpus contains genuinely interchangeable passages — pages 8 and 9 each carry a
near-identical 英文润色 instruction, and either one fully answers "which aspects does it
improve, and how must changes be reported". Before grouping, none of the three ways to
label that pair was honest (proces.md §5.5):

  label only one          the other counts as a recall miss when it was retrieved
  label both as grade 2   sufficiency demands redundant evidence
  label the second as 1   distorts ground truth; it is genuinely sufficient

Grouping resolves it: a group is satisfied when ANY member is sufficiently covered, and a
case is sufficient when EVERY required group is satisfied.
"""

from __future__ import annotations

from app.rag.evidence_groups import evaluate_group_sufficiency
from app.rag.evidence import EvidenceMatch
from app.schemas.rag_eval import RagEvidenceLabel


def label(evidence_id: str, *, grade: int = 2, group: str | None = None) -> RagEvidenceLabel:
    return RagEvidenceLabel(
        evidence_id=evidence_id,
        document_key="sha256:" + "a" * 64,
        source_name="p.pdf",
        page_start=1,
        page_end=1,
        text="占位证据文本，长度足够用于匹配。",
        relevance_grade=grade,
        alternative_group=group,
    )


def match(evidence_id: str, *, effective_grade: int) -> EvidenceMatch:
    return EvidenceMatch(
        evidence_id=evidence_id,
        labeled_grade=2,
        matched=effective_grade > 0,
        effective_grade=effective_grade,
        coverage_ratio=1.0 if effective_grade >= 2 else 0.4,
        document_match_basis="document_key",
        page_verified=True,
    )


def test_ungrouped_spans_each_form_their_own_required_group() -> None:
    """Keeps pre-grouping datasets scoring exactly as before."""
    labels = [label("a"), label("b")]
    matches = [match("a", effective_grade=2), match("b", effective_grade=2)]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.required_group_count == 2
    assert result.satisfied_group_count == 2
    assert result.sufficiency == 1.0


def test_one_missing_ungrouped_span_makes_the_case_insufficient() -> None:
    labels = [label("a"), label("b")]
    matches = [match("a", effective_grade=2), match("b", effective_grade=0)]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.sufficiency == 0.0
    assert result.unsatisfied_groups == ["b"]


def test_a_group_is_satisfied_by_any_single_member() -> None:
    """The whole point: recalling either alternative is enough."""
    labels = [label("a", group="polish"), label("b", group="polish")]
    matches = [match("a", effective_grade=2), match("b", effective_grade=0)]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.required_group_count == 1
    assert result.satisfied_group_count == 1
    assert result.sufficiency == 1.0


def test_the_other_member_alone_also_satisfies_the_group() -> None:
    labels = [label("a", group="polish"), label("b", group="polish")]
    matches = [match("a", effective_grade=0), match("b", effective_grade=2)]

    assert evaluate_group_sufficiency(labels=labels, matches=matches).sufficiency == 1.0


def test_a_group_with_no_member_covered_is_unsatisfied() -> None:
    labels = [label("a", group="polish"), label("b", group="polish")]
    matches = [match("a", effective_grade=0), match("b", effective_grade=1)]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.sufficiency == 0.0
    assert result.unsatisfied_groups == ["polish"]


def test_groups_are_conjunctive_across_different_group_names() -> None:
    labels = [
        label("a1", group="g1"),
        label("a2", group="g1"),
        label("b1", group="g2"),
    ]
    matches = [
        match("a1", effective_grade=2),
        match("a2", effective_grade=0),
        match("b1", effective_grade=0),
    ]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.required_group_count == 2
    assert result.satisfied_group_count == 1
    assert result.sufficiency == 0.0
    assert result.unsatisfied_groups == ["g2"]


def test_grade_one_members_do_not_make_a_group_required() -> None:
    """Partial evidence is supporting material, never a sufficiency requirement."""
    labels = [label("p", grade=1, group="extra")]
    matches = [match("p", effective_grade=1)]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.required_group_count == 0
    assert result.sufficiency is None


def test_a_grade_one_member_cannot_satisfy_a_group_that_needs_grade_two() -> None:
    """Mixing grades in one group must not let the weaker span stand in."""
    labels = [label("strong", grade=2, group="mixed"), label("weak", grade=1, group="mixed")]
    matches = [match("strong", effective_grade=0), match("weak", effective_grade=1)]

    result = evaluate_group_sufficiency(labels=labels, matches=matches)

    assert result.required_group_count == 1
    assert result.sufficiency == 0.0


def test_case_with_no_grade_two_evidence_reports_unmeasurable_sufficiency() -> None:
    result = evaluate_group_sufficiency(labels=[], matches=[])

    assert result.required_group_count == 0
    assert result.sufficiency is None


def test_result_is_serialisable_for_reports() -> None:
    labels = [label("a", group="g")]
    matches = [match("a", effective_grade=2)]

    payload = evaluate_group_sufficiency(labels=labels, matches=matches).to_dict()

    assert payload["required_group_count"] == 1
    assert payload["satisfied_group_count"] == 1
    assert payload["sufficiency"] == 1.0
