"""Fixed, versioned scoring rubric for the LLM judge.

The rubric is pinned and versioned because a judge score is only comparable across runs
when the instructions behind it are identical. Editing the wording without bumping
JUDGE_PROMPT_VERSION would make a rubric change look like a quality change in the reports.

The anchors are explicit for a measured reason: on the frozen baseline an unanchored rubric
produced 11 of 15 cases at a flat 1.0 (proces.md D5/§7.3). A judge that cannot separate
answers carries no information, so each dimension states what earns a low score, not only
what earns a high one.
"""

from __future__ import annotations

# Bump on ANY wording change below. Calibration must be re-run afterwards (§7.3).
JUDGE_PROMPT_VERSION = "2026-08-24-rubric-v1"

_DIMENSIONS = """
Score each dimension independently on a 0.0-1.0 scale:

- completeness_score: does the answer state every fact the question asks for?
  1.0 all required facts present; 0.5 roughly half present; 0.0 none.
  Judge coverage of the question, not fluency or length.
- groundedness_score: is every claim supported by the retrieved context?
  1.0 every claim traceable to the context; 0.5 about half traceable;
  0.0 mostly unsupported. A correct-sounding claim absent from the context is NOT grounded.
- factual_consistency_score: does the answer avoid contradicting the context or the
  reference answer? 1.0 no contradiction; 0.0 direct contradiction of a stated fact.
- relevance_score: does the answer address the question that was asked?
  1.0 fully on target; 0.0 answers a different question.
- citation_correctness_score: where the answer points at a source, does that source
  actually support the statement? 1.0 all pointers correct; 0.0 pointers wrong or absent
  where the question demanded them. Use 1.0 when the question requires no citation.
- unsupported_elaboration_penalty: how much of the answer is invented detail beyond the
  context? 0.0 none, 1.0 largely invented. Note this one is a PENALTY: higher is worse.
"""

_CALIBRATION = """
Use the full range. Do not default to 1.0 for a merely adequate answer:
- 1.0 is reserved for an answer with no omission and no unsupported claim.
- 0.7-0.9 means correct but with a missing detail or a minor unsupported aside.
- 0.4-0.6 means partially correct, or correct but missing a fact the question asked for.
- 0.1-0.3 means largely wrong, off-target, or mostly unsupported.
- 0.0 means contradicting the context, or not answering the question at all.

overall_score must be consistent with the dimensions: it may not exceed the lowest of
completeness_score and groundedness_score by more than 0.2.
"""

_OUTPUT = """
Return JSON only, no prose outside the object, with exactly these keys:
overall_score, groundedness_score, relevance_score, completeness_score,
factual_consistency_score, citation_correctness_score,
unsupported_elaboration_penalty, missing_facts, unsupported_claims,
strengths, weaknesses, rationale.

All *_score and *_penalty fields are floats in [0.0, 1.0].
missing_facts, unsupported_claims, strengths and weaknesses are arrays of short strings,
at most 3 items each; use [] when there are none.
rationale is one or two sentences citing the specific omission or unsupported claim that
drove the score. A rationale that only restates the score is not acceptable.
"""


def build_judge_system_prompt() -> str:
    """The single-answer grading prompt. Pinned by JUDGE_PROMPT_VERSION."""
    return (
        "You grade answers produced by a retrieval-augmented system. You did not write the "
        "answer and must not defend it. Grade only what the answer says against the "
        "retrieved context, the question, and the reference answer when one is supplied."
        f"\n{_DIMENSIONS}\n{_CALIBRATION}\n{_OUTPUT}"
    )


def build_pairwise_system_prompt() -> str:
    """Pairwise comparison prompt.

    Answers are presented as A and B in a randomized order by the caller, so the prompt
    must not assume either position is the candidate under test.
    """
    return (
        "You compare two answers to the same question, produced by retrieval-augmented "
        "systems. You wrote neither and must not favour either position: A and B were "
        "ordered randomly and carry no meaning.\n"
        "Judge which answer better satisfies the question using the retrieved context, "
        "preferring completeness of required facts first, then groundedness in the "
        "context, then absence of invented detail. Length and confident tone are not "
        "merits.\n"
        'Return JSON only with keys: winner ("A", "B" or "tie"), '
        "confidence (float 0.0-1.0), reason (one sentence naming the deciding "
        "difference). Use \"tie\" only when neither answer is better on any dimension."
    )
