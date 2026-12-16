"""Score how many required facts an answer actually states.

Independent of retrieval scoring by construction: this module shares no function with the
keyword scorer that decides what gets recalled. Reusing it would make the metric confirm
itself — a chunk recalled for sharing query terms would automatically "support" any answer
sharing those terms (§5.4).

The LLM judge is also not used: it failed calibration and must not gate anything (§7.3.2).

Detection is anchor-based. Anchors are short phrases the annotator picks when writing the
fact, chosen to survive paraphrase, with synonyms declared per anchor. Anchors inside one fact
are conjunctive, because together they are what that fact asserts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence

from app.schemas.rag_eval import RagRequiredFact

_WHITESPACE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Drop whitespace entirely: both PDF text and model output insert stray spaces in CJK."""
    return _WHITESPACE.sub("", str(text or "")).lower()


@dataclass
class FactCoverage:
    fact_id: str
    covered: bool
    weight: float
    matched_anchors: list[str] = field(default_factory=list)
    missing_anchors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "covered": self.covered,
            "weight": self.weight,
            "matched_anchors": list(self.matched_anchors),
            "missing_anchors": list(self.missing_anchors),
        }


@dataclass
class FactCompletenessResult:
    # None when the case declares no required facts: unmeasurable, not failed.
    completeness: float | None
    facts: list[FactCoverage] = field(default_factory=list)
    missing_fact_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "completeness": self.completeness,
            "missing_fact_ids": list(self.missing_fact_ids),
            "facts": [item.to_dict() for item in self.facts],
        }


def _anchor_present(anchor: str, normalized_answer: str, alternatives: Sequence[str]) -> bool:
    for candidate in (anchor, *alternatives):
        normalized = _normalize(candidate)
        if normalized and normalized in normalized_answer:
            return True
    return False


def score_fact_completeness(
    *,
    required_facts: Sequence[RagRequiredFact],
    answer: str | None,
) -> FactCompletenessResult:
    """Weighted share of required facts the answer states."""
    if not required_facts:
        return FactCompletenessResult(completeness=None)

    normalized_answer = _normalize(answer or "")
    coverages: list[FactCoverage] = []

    for item in required_facts:
        matched: list[str] = []
        missing: list[str] = []
        for anchor in item.anchors:
            if _anchor_present(anchor, normalized_answer, item.alternatives.get(anchor, [])):
                matched.append(anchor)
            else:
                missing.append(anchor)
        coverages.append(
            FactCoverage(
                fact_id=item.fact_id,
                # Conjunctive: a fact asserting two things is not stated by asserting one.
                covered=not missing,
                weight=item.weight,
                matched_anchors=matched,
                missing_anchors=missing,
            )
        )

    total_weight = sum(item.weight for item in required_facts)
    covered_weight = sum(item.weight for item in coverages if item.covered)
    return FactCompletenessResult(
        completeness=round(covered_weight / total_weight, 6) if total_weight else None,
        facts=coverages,
        missing_fact_ids=[item.fact_id for item in coverages if not item.covered],
    )
