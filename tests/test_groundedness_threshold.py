"""The groundedness threshold is a named, explicitly uncalibrated setting.

0.35 was hardcoded and applied to a CJK bigram bag-of-words score. §5.4 requires such a
threshold to be named and to record how it was calibrated; until it is, it must not gate
anything. Naming it makes that visible instead of burying it in a comparison.

Separately, markdown markers were being counted as sentences, so a line containing only `**`
became an "unsupported statement" and inflated the denominator of grounded_sentence_ratio.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.chat import RetrievedChunk
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


def service(threshold: float | None = None) -> RagEvaluationService:
    settings = SimpleNamespace(
        rag_top_k=5,
        rag_score_threshold=0.0,
        rag_use_hybrid_search=False,
        rag_use_rerank=False,
        rag_hybrid_candidate_multiplier=1,
        rag_hybrid_rrf_k=60,
        rag_keyword_score_threshold=0.2,
    )
    if threshold is not None:
        settings.rag_eval_groundedness_threshold = threshold
    return RagEvaluationService(
        retrieval_service=RetrievalService(vector_store_service=None, settings=settings),
        settings=settings,
    )


def chunk(content: str) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="d",
        chunk_id="d-0",
        source_name="p.pdf",
        source_path="raw/p.pdf",
        chunk_index=0,
        score=0.9,
        content=content,
        metadata={},
    )


def test_markdown_only_lines_are_not_counted_as_sentences() -> None:
    """`**` was becoming an unsupported statement and inflating the denominator.

    Terminators are consumed by the split pattern, so sentences never carry their own 。 —
    long-standing behaviour that groundedness scoring already depends on.
    """
    sentences = service()._split_answer_sentences("**\n摘要应概括研究目标。\n**")

    assert sentences == ["摘要应概括研究目标"]


def test_bullet_and_rule_markers_are_dropped() -> None:
    sentences = service()._split_answer_sentences("- \n---\n真实内容。\n***")

    assert sentences == ["真实内容"]


def test_markdown_prefixes_do_not_remove_the_sentence_itself() -> None:
    """Only marker-only fragments go; a bulleted sentence is still a sentence."""
    sentences = service()._split_answer_sentences("- 摘要应概括研究目标。\n## 标题内容")

    assert len(sentences) == 2


def test_threshold_comes_from_settings() -> None:
    lenient = service(threshold=0.0)
    strict = service(threshold=0.99)
    chunks = [chunk("摘要应概括研究目标、研究方法与主要发现。")]
    answer = "摘要应概括研究目标。"

    lenient_score, lenient_ratio, lenient_unsupported = lenient._score_groundedness(
        answer=answer, retrieved_chunks=chunks
    )
    strict_score, strict_ratio, strict_unsupported = strict._score_groundedness(
        answer=answer, retrieved_chunks=chunks
    )

    # The support score itself is threshold-independent; only the pass/fail split moves.
    assert lenient_score == strict_score
    assert lenient_ratio == 1.0
    assert strict_ratio == 0.0
    assert lenient_unsupported == []
    assert strict_unsupported


def test_threshold_falls_back_to_the_documented_default() -> None:
    """Settings objects predating the field must keep working."""
    from app.services.rag_evaluation_service import DEFAULT_GROUNDEDNESS_THRESHOLD

    plain = service()
    chunks = [chunk("摘要应概括研究目标。")]

    _, ratio, _ = plain._score_groundedness(answer="摘要应概括研究目标。", retrieved_chunks=chunks)

    assert DEFAULT_GROUNDEDNESS_THRESHOLD == 0.35
    assert ratio == 1.0


def test_markdown_noise_no_longer_lowers_the_grounded_ratio() -> None:
    """The observed symptom: a 2-'sentence' answer where one was `**` scored 0.5."""
    chunks = [chunk("摘要应概括研究目标、研究方法与主要发现。")]
    grounded = "摘要应概括研究目标。"

    _, clean_ratio, _ = service()._score_groundedness(answer=grounded, retrieved_chunks=chunks)
    _, noisy_ratio, _ = service()._score_groundedness(
        answer=f"**\n{grounded}\n**", retrieved_chunks=chunks
    )

    assert clean_ratio == noisy_ratio


def test_empty_answer_after_marker_removal_scores_zero() -> None:
    score, ratio, unsupported = service()._score_groundedness(
        answer="**\n---\n", retrieved_chunks=[chunk("任意内容。")]
    )

    assert score == 0.0
    assert ratio == 0.0
    assert unsupported == []
