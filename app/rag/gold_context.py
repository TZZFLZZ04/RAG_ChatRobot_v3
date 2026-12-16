"""Build an answer context from labelled evidence, bypassing retrieval.

Exists to make one distinction possible (§5.3): when fact_completeness is low, is retrieval
losing the evidence, or is the generator failing to use evidence it was handed? Answering the
same question from the gold evidence separates those, and nothing else does.

This is a diagnostic. It must never be reachable from a serving path — handing the model the
labelled evidence is handing it the answer, and any metric measured that way says nothing
about the deployed system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from app.schemas.rag_eval import RagEvidenceLabel


@dataclass
class GoldContext:
    context: str
    included_evidence_ids: list[str] = field(default_factory=list)
    # Recorded rather than dropped silently: a reader can see the group was represented once.
    skipped_alternative_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "included_evidence_ids": list(self.included_evidence_ids),
            "skipped_alternative_ids": list(self.skipped_alternative_ids),
            "context_chars": len(self.context),
        }


def build_gold_evidence_context(
    labels: Sequence[RagEvidenceLabel],
    *,
    separator: str = "\n\n",
) -> GoldContext:
    """Assemble the sufficient evidence for a case, one member per alternative group.

    Only grade-2 spans are used: gold context means *sufficient* evidence, and grade 1 is
    supporting material the sufficiency definition never claimed was enough. Alternative
    groups contribute one member, since either alternative is sufficient on its own and
    including both would test a richer context than the labels assert is required.
    """
    result = GoldContext(context="")
    parts: list[str] = []
    seen_groups: set[str] = set()

    for item in labels:
        if item.relevance_grade < 2:
            continue
        group = item.alternative_group
        if group:
            if group in seen_groups:
                result.skipped_alternative_ids.append(item.evidence_id)
                continue
            seen_groups.add(group)

        parts.append(f"[{len(parts) + 1}] {item.source_name}\n{item.text}")
        result.included_evidence_ids.append(item.evidence_id)

    result.context = separator.join(parts)
    return result
