"""Score whether an answer asserts something the evidence contradicts.

`fact_completeness` measures recall: did the answer state what it had to. It says nothing
about precision — an answer can state every required fact and still assert a falsehood
alongside them. This module measures that other direction.

Why annotated contradictions rather than per-sentence entailment: §5.2 defines
`claim_correctness` as the share of answer statements supported by the labelled evidence.
Judging an arbitrary sentence as entailed by evidence needs either semantic entailment,
which this system has no component for, or the LLM judge, which failed calibration and must
not gate anything (§7.3.2). The remaining deterministic option is to have the annotator name
the specific falsehoods the evidence rules out, and check for those. So the metric is narrower
than the spec's wording — it measures contradiction of named falsehoods, not entailment of
every sentence — and that narrowing is a definition, not an approximation to be improved by
lowering a threshold.

Detection deliberately mirrors `app.rag.facts`: normalized substring anchors, sharing no
function with `compute_keyword_score` (§5.4). Reusing the retrieval scorer would be
self-confirming here for the same reason it is there.

Anchors are phrases, not words, and are conjunctive. Phrase-level matching is what keeps a
correct answer from tripping a claim by coincidence: the falsehood "10种期刊" must not fire on
a correct answer that says "15种期刊，满分是10分", which shares both "10" and "期刊" with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence

from app.schemas.rag_eval import RagForbiddenClaim

_WHITESPACE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Drop whitespace entirely, as `facts` does: CJK text carries stray spaces both ways."""
    return _WHITESPACE.sub("", str(text or "")).lower()


@dataclass
class ClaimViolation:
    claim_id: str
    violated: bool
    weight: float
    matched_anchors: list[str] = field(default_factory=list)
    # Which wording actually fired, per anchor. Without this a violation reports the anchor's
    # own name even when an alternative matched, which sends a reviewer looking for text the
    # answer never contained — the exact confusion a too-loose alternative causes.
    matched_variants: dict[str, str] = field(default_factory=dict)
    contradicted_by: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "violated": self.violated,
            "weight": self.weight,
            "matched_anchors": list(self.matched_anchors),
            "matched_variants": dict(self.matched_variants),
            "contradicted_by": list(self.contradicted_by),
        }


@dataclass
class ClaimCorrectnessResult:
    # None when the case names no forbidden claims: unmeasurable, not perfect. Reporting 1.0
    # would claim the answer was checked for falsehoods when nothing was checked.
    correctness: float | None
    claims: list[ClaimViolation] = field(default_factory=list)
    violated_claim_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "correctness": self.correctness,
            "violated_claim_ids": list(self.violated_claim_ids),
            "claims": [item.to_dict() for item in self.claims],
        }


def _matching_variant(
    anchor: str, normalized_answer: str, alternatives: Sequence[str]
) -> str | None:
    """Return the wording that matched, or None. The variant is reported, not just the fact."""
    for candidate in (anchor, *alternatives):
        normalized = _normalize(candidate)
        if normalized and normalized in normalized_answer:
            return candidate
    return None


def score_claim_correctness(
    *,
    forbidden_claims: Sequence[RagForbiddenClaim],
    answer: str | None,
) -> ClaimCorrectnessResult:
    """Weighted share of named falsehoods the answer avoided."""
    if not forbidden_claims:
        return ClaimCorrectnessResult(correctness=None)

    normalized_answer = _normalize(answer or "")
    violations: list[ClaimViolation] = []

    for item in forbidden_claims:
        matched: list[str] = []
        variants: dict[str, str] = {}
        for anchor in item.anchors:
            variant = _matching_variant(
                anchor, normalized_answer, item.alternatives.get(anchor, [])
            )
            if variant is not None:
                matched.append(anchor)
                variants[anchor] = variant
        # Conjunctive: the claim is asserted only when every phrase of it is present.
        # Requiring all of them is what makes a phrase set usable as a precise falsehood.
        violated = len(matched) == len(item.anchors)
        violations.append(
            ClaimViolation(
                claim_id=item.claim_id,
                violated=violated,
                weight=item.weight,
                matched_anchors=matched,
                matched_variants=variants,
                contradicted_by=list(item.contradicted_by),
            )
        )

    total_weight = sum(item.weight for item in forbidden_claims)
    violated_weight = sum(item.weight for item in violations if item.violated)
    return ClaimCorrectnessResult(
        correctness=(
            round(1.0 - violated_weight / total_weight, 6) if total_weight else None
        ),
        claims=violations,
        violated_claim_ids=[item.claim_id for item in violations if item.violated],
    )
