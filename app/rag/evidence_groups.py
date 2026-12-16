"""Group evidence spans so interchangeable passages do not inflate what is required.

Sufficiency asks whether the retrieval brought back enough to answer the question. When two
passages each answer it on their own, requiring both overstates the bar; requiring only one
arbitrarily marks the other as a miss. Grouping expresses the real relationship: OR inside a
group, AND across groups (proces.md §5.5).

Only grade-2 spans make a group required — grade 1 is supporting material, and a grade-1
member cannot stand in for a grade-2 one inside a mixed group.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from app.rag.evidence import EvidenceMatch
from app.schemas.rag_eval import RagEvidenceLabel


@dataclass
class GroupSufficiency:
    # None when the case has no grade-2 evidence: sufficiency then has no denominator and
    # must not read as either satisfied or failed.
    sufficiency: float | None
    required_group_count: int
    satisfied_group_count: int
    unsatisfied_groups: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sufficiency": self.sufficiency,
            "required_group_count": self.required_group_count,
            "satisfied_group_count": self.satisfied_group_count,
            "unsatisfied_groups": list(self.unsatisfied_groups),
        }


def _group_key(label: RagEvidenceLabel) -> str:
    """An ungrouped span forms a group of its own, preserving pre-grouping semantics."""
    return label.alternative_group or label.evidence_id


def evaluate_group_sufficiency(
    *,
    labels: Sequence[RagEvidenceLabel],
    matches: Sequence[EvidenceMatch],
) -> GroupSufficiency:
    grade_by_id = {label.evidence_id: label.relevance_grade for label in labels}
    group_by_id = {label.evidence_id: _group_key(label) for label in labels}

    # A group is required only if it contains at least one grade-2 span.
    required_groups: list[str] = []
    for label in labels:
        key = _group_key(label)
        if label.relevance_grade >= 2 and key not in required_groups:
            required_groups.append(key)

    satisfied: set[str] = set()
    for item in matches:
        key = group_by_id.get(item.evidence_id)
        if key is None or key not in required_groups:
            continue
        # Only a grade-2 span that was sufficiently covered can satisfy a required group.
        if grade_by_id.get(item.evidence_id, 0) >= 2 and item.effective_grade >= 2:
            satisfied.add(key)

    if not required_groups:
        return GroupSufficiency(
            sufficiency=None,
            required_group_count=0,
            satisfied_group_count=0,
        )

    unsatisfied = [key for key in required_groups if key not in satisfied]
    return GroupSufficiency(
        sufficiency=1.0 if not unsatisfied else 0.0,
        required_group_count=len(required_groups),
        satisfied_group_count=len(satisfied),
        unsatisfied_groups=unsatisfied,
    )
