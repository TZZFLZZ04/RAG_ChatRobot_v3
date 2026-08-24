"""Context assembly: budget-aware whole-chunk selection instead of blind truncation.

The previous behaviour joined every retrieved chunk and sliced the result at
rag_max_context_chars. That cut the last chunk mid-sentence with no marker, so the answer
model could not tell it was reading a fragment. It also spent budget on the overlap that
chunk_overlap deliberately introduces between adjacent chunks.

Selection may only use signals available at serving time — score, rank, duplication.
Using evidence/gold labels here would leak evaluation ground truth into the product path
(proces.md §8.3 B item 5).
"""

from __future__ import annotations

from app.rag.context import build_answer_context
from app.schemas.chat import RetrievedChunk


def chunk(
    chunk_id: str,
    content: str,
    *,
    score: float = 0.9,
    document_id: str = "doc-1",
    chunk_index: int = 0,
    source_name: str = "handbook.pdf",
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        source_name=source_name,
        source_path=f"raw/{source_name}",
        chunk_index=chunk_index,
        score=score,
        content=content,
        metadata={},
    )


def test_all_chunks_are_included_when_the_budget_allows() -> None:
    chunks = [chunk("c0", "第一段内容。"), chunk("c1", "第二段内容。", chunk_index=1)]

    result = build_answer_context(chunks, max_chars=8000)

    assert "第一段内容。" in result.context
    assert "第二段内容。" in result.context
    assert result.included_chunk_ids == ["c0", "c1"]
    assert result.dropped_chunk_ids == []


def test_chunks_are_numbered_and_labelled_with_their_source() -> None:
    chunks = [chunk("c0", "内容甲。"), chunk("c1", "内容乙。", chunk_index=1)]

    result = build_answer_context(chunks, max_chars=8000)

    assert "[1] handbook.pdf" in result.context
    assert "[2] handbook.pdf" in result.context


def test_a_chunk_that_does_not_fit_is_dropped_whole_rather_than_truncated() -> None:
    keep = "短内容。"
    too_big = "很长的内容。" * 200

    result = build_answer_context([chunk("c0", keep), chunk("c1", too_big, chunk_index=1)], max_chars=100)

    assert "c0" in result.included_chunk_ids
    assert "c1" in result.dropped_chunk_ids
    # No fragment of the oversized chunk may appear.
    assert "很长的内容。" not in result.context
    assert len(result.context) <= 100


def test_context_never_exceeds_the_budget() -> None:
    chunks = [chunk(f"c{i}", f"内容{i}。" * 30, chunk_index=i) for i in range(10)]

    for budget in (50, 120, 400, 1000):
        result = build_answer_context(chunks, max_chars=budget)
        assert len(result.context) <= budget, budget


def test_lower_ranked_chunks_still_fill_remaining_budget() -> None:
    """Dropping one oversized chunk must not stop later, smaller chunks from fitting."""
    chunks = [
        chunk("small-1", "甲。"),
        chunk("huge", "乙。" * 300, chunk_index=1),
        chunk("small-2", "丙。", chunk_index=2),
    ]

    result = build_answer_context(chunks, max_chars=120)

    assert result.included_chunk_ids == ["small-1", "small-2"]
    assert result.dropped_chunk_ids == ["huge"]


def test_exact_duplicate_content_is_not_repeated() -> None:
    body = "完全相同的一段内容。"
    chunks = [chunk("c0", body), chunk("c1", body, chunk_index=1)]

    result = build_answer_context(chunks, max_chars=8000)

    assert result.context.count(body) == 1
    assert result.included_chunk_ids == ["c0"]
    assert result.duplicate_chunk_ids == ["c1"]


def test_content_already_contained_in_an_included_chunk_is_skipped() -> None:
    chunks = [
        chunk("c0", "前半部分内容以及后半部分内容。"),
        chunk("c1", "后半部分内容。", chunk_index=1),
    ]

    result = build_answer_context(chunks, max_chars=8000)

    assert result.included_chunk_ids == ["c0"]
    assert result.duplicate_chunk_ids == ["c1"]


def test_adjacent_chunk_overlap_is_trimmed_but_new_text_is_kept() -> None:
    """chunk_overlap repeats the tail of the previous chunk; that repeat wastes budget."""
    overlap = "重叠的尾部内容。"
    first = f"第一段独有内容。{overlap}"
    second = f"{overlap}第二段独有内容。"

    result = build_answer_context(
        [chunk("c0", first), chunk("c1", second, chunk_index=1)],
        max_chars=8000,
    )

    assert result.included_chunk_ids == ["c0", "c1"]
    assert result.context.count(overlap) == 1
    assert "第一段独有内容。" in result.context
    assert "第二段独有内容。" in result.context


def test_overlap_is_only_trimmed_between_adjacent_chunks_of_the_same_document() -> None:
    shared = "两个文档共有的句子。"
    result = build_answer_context(
        [
            chunk("a0", f"文档甲内容。{shared}", document_id="doc-a", source_name="a.pdf"),
            chunk("b0", f"{shared}文档乙内容。", document_id="doc-b", source_name="b.pdf"),
        ],
        max_chars=8000,
    )

    # Different documents: the repeat is genuine content, not splitter overlap.
    assert result.included_chunk_ids == ["a0", "b0"]
    assert result.context.count(shared) == 2


def test_empty_input_yields_empty_context() -> None:
    result = build_answer_context([], max_chars=8000)

    assert result.context == ""
    assert result.included_chunk_ids == []


def test_chunks_with_blank_content_are_ignored() -> None:
    result = build_answer_context(
        [chunk("c0", "   "), chunk("c1", "真实内容。", chunk_index=1)],
        max_chars=8000,
    )

    assert result.included_chunk_ids == ["c1"]


def test_selection_uses_no_evidence_or_gold_signal() -> None:
    """§8.3 B item 5: trimming must not consult evaluation ground truth.

    Checks executable code rather than raw text: prose explaining *why* labels are not
    used would otherwise fail, which says nothing about what the code actually reads.
    """
    import ast
    import inspect

    import app.rag.context as context_module

    tree = ast.parse(inspect.getsource(context_module))
    forbidden = {"evidence", "relevant_evidence", "gold", "relevance_grade", "evidence_id"}

    referenced: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            referenced.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr.lower())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Docstrings are Constant nodes too, so only flag short string literals that
            # could plausibly be a metadata key lookup.
            if len(node.value) <= 64:
                referenced.add(node.value.lower())
        elif isinstance(node, ast.arg):
            referenced.add(node.arg.lower())

    assert not (referenced & forbidden), referenced & forbidden


def test_result_reports_used_chars_for_measurement() -> None:
    result = build_answer_context([chunk("c0", "内容。")], max_chars=8000)

    assert result.used_chars == len(result.context)
    assert result.used_chars > 0


def test_max_chunks_caps_how_many_chunks_enter_the_context() -> None:
    """Wide recall retrieves many chunks; only the best few belong in the prompt."""
    chunks = [chunk(f"c{i}", f"内容{i}。", chunk_index=i) for i in range(20)]

    result = build_answer_context(chunks, max_chars=8000, max_chunks=12)

    assert len(result.included_chunk_ids) == 12
    assert result.included_chunk_ids == [f"c{i}" for i in range(12)]
    assert result.dropped_chunk_ids == [f"c{i}" for i in range(12, 20)]


def test_max_chunks_keeps_the_highest_ranked_chunks() -> None:
    """Retrieval order is the ranking, so the cap must take a prefix, not a sample."""
    chunks = [chunk("best", "最相关。"), chunk("mid", "次相关。", chunk_index=1), chunk("worst", "最不相关。", chunk_index=2)]

    result = build_answer_context(chunks, max_chars=8000, max_chunks=2)

    assert result.included_chunk_ids == ["best", "mid"]
    assert result.dropped_chunk_ids == ["worst"]


def test_max_chunks_none_means_only_the_char_budget_applies() -> None:
    chunks = [chunk(f"c{i}", f"内容{i}。", chunk_index=i) for i in range(20)]

    result = build_answer_context(chunks, max_chars=8000, max_chunks=None)

    assert len(result.included_chunk_ids) == 20


def test_duplicates_do_not_consume_the_chunk_budget() -> None:
    """A skipped duplicate adds nothing to the prompt, so it must not cost a slot."""
    body = "重复内容。"
    chunks = [
        chunk("c0", body),
        chunk("c1", body, chunk_index=1),
        chunk("c2", "新内容。", chunk_index=2),
    ]

    result = build_answer_context(chunks, max_chars=8000, max_chunks=2)

    assert result.included_chunk_ids == ["c0", "c2"]
    assert result.duplicate_chunk_ids == ["c1"]


def test_char_budget_still_applies_under_the_chunk_cap() -> None:
    chunks = [chunk(f"c{i}", f"很长的内容{i}。" * 20, chunk_index=i) for i in range(10)]

    result = build_answer_context(chunks, max_chars=300, max_chunks=8)

    assert len(result.context) <= 300
    assert len(result.included_chunk_ids) < 8
