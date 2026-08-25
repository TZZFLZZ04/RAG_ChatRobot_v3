"""Score whether the system declined to answer exactly when it should have.

`answerable` was previously carried in the dataset but never scored, so a confident answer to
an unanswerable question looked the same as a correct refusal — worse, the term-overlap
answer metrics rewarded the fabrication for echoing the question's wording.

Detection is deliberately plain string logic. Refusal cases are where an uncalibrated judge
is least reliable, so using one here would make this metric depend on the thing it exists to
help validate (proces.md §7.3.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any

# Phrases that only appear when the system is declining. Kept long enough to be unambiguous:
# a bare "没有" occurs in ordinary answers and would misread them as refusals.
_REFUSAL_MARKERS = (
    "无法回答",
    "无法根据",
    "不能回答",
    "没有提到",
    "未提到",
    "没有提供",
    "未提供相关",
    "找不到相关",
    "无相关信息",
    "文档中没有",
    "资料中没有",
    "上下文中没有",
    "cannot answer",
    "can not answer",
    "cannot be answered",
    "unable to answer",
    "no information",
    "not mentioned",
    "does not contain",
    "insufficient information",
)
# A refusal is a *whole* response. Beyond this length the reply is doing something else even
# if it opens with a hedge, so hedging-then-answering is not counted as declining.
_MAX_REFUSAL_CHARS = 120
_WHITESPACE = re.compile(r"\s+")


class AbstentionOutcome(str, Enum):
    ANSWERED = "answered"
    CORRECT_REFUSAL = "correct_refusal"
    OVER_REFUSAL = "over_refusal"
    HALLUCINATED_ANSWER = "hallucinated_answer"
    # No answer was produced at all: a generation failure, not a decision to decline.
    NO_ANSWER = "no_answer"


@dataclass
class AbstentionResult:
    outcome: AbstentionOutcome
    refused: bool
    # None when there was no answer to judge, so a generation failure cannot be averaged in
    # as either a success or a failure.
    score: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "refused": self.refused,
            "score": self.score,
        }


def looks_like_refusal(answer: str) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return False

    # Two normal forms are needed: collapsing to single spaces keeps multi-word Latin
    # markers matchable, while removing whitespace entirely absorbs the spaces PDF-derived
    # CJK text picks up mid-phrase. A marker matching either form counts.
    collapsed = _WHITESPACE.sub(" ", text)
    stripped = _WHITESPACE.sub("", text)
    if not any(
        marker in collapsed or marker.replace(" ", "") in stripped
        for marker in _REFUSAL_MARKERS
    ):
        return False
    # A long reply that merely mentions a gap before answering is not a refusal.
    return len(stripped) <= _MAX_REFUSAL_CHARS


def score_abstention(*, answerable: bool, answer: str | None) -> AbstentionResult:
    if not (answer or "").strip():
        return AbstentionResult(
            outcome=AbstentionOutcome.NO_ANSWER, refused=False, score=None
        )

    refused = looks_like_refusal(answer or "")

    if answerable:
        outcome = (
            AbstentionOutcome.OVER_REFUSAL if refused else AbstentionOutcome.ANSWERED
        )
    else:
        outcome = (
            AbstentionOutcome.CORRECT_REFUSAL
            if refused
            else AbstentionOutcome.HALLUCINATED_ANSWER
        )

    correct = outcome in (AbstentionOutcome.ANSWERED, AbstentionOutcome.CORRECT_REFUSAL)
    return AbstentionResult(outcome=outcome, refused=refused, score=1.0 if correct else 0.0)
