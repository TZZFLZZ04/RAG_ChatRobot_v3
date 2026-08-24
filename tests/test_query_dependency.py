"""Deciding whether a follow-up question needs the history resolved into it.

Rewriting costs an extra LLM round-trip on every turn. Skipping it when the question is
already self-contained removes that cost, but the two error directions are not equally
bad: failing to rewrite a dependent question degrades retrieval quality, while rewriting a
self-contained one only wastes latency. The detector is therefore biased toward rewriting
and skips only when no dependency signal is present.

The check must stay deterministic — asking a model whether rewriting is needed would spend
the round-trip this optimisation exists to avoid.
"""

from __future__ import annotations

import pytest

from app.rag.query_dependency import needs_context_resolution

HISTORY = [
    {"role": "user", "content": "什么是混合检索？"},
    {"role": "assistant", "content": "混合检索结合稠密向量与关键词检索。"},
]


@pytest.mark.parametrize(
    "query",
    [
        "它的优点是什么？",
        "这个方法有什么缺点？",
        "那种做法适合什么场景？",
        "他们是怎么实现的？",
        "该方案需要多少资源？",
        "此外还有什么注意事项？",
        "其性能如何？",
        "What are its drawbacks?",
        "How does that compare?",
        "Can they be combined?",
    ],
)
def test_anaphoric_queries_require_resolution(query: str) -> None:
    assert needs_context_resolution(query, history=HISTORY) is True


@pytest.mark.parametrize(
    "query",
    [
        "呢？",
        "为什么？",
        "还有呢",
        "然后呢",
        "继续",
        "再详细一点",
        "举个例子",
    ],
)
def test_elliptical_and_very_short_queries_require_resolution(query: str) -> None:
    assert needs_context_resolution(query, history=HISTORY) is True


@pytest.mark.parametrize(
    "query",
    [
        "文档建议研究论文摘要概括哪些核心内容？",
        "论文评审专家指令要求怎样提出修改意见？",
        "APA 格式校正参考文献时有哪些输出要求？",
        "How should the abstract summarise the research objectives?",
    ],
)
def test_self_contained_queries_skip_resolution(query: str) -> None:
    assert needs_context_resolution(query, history=HISTORY) is False


def test_first_turn_never_needs_resolution() -> None:
    """With no history there is nothing to resolve, whatever the wording."""
    assert needs_context_resolution("它的优点是什么？", history=[]) is False
    assert needs_context_resolution("为什么？", history=[]) is False


def test_blank_query_does_not_need_resolution() -> None:
    assert needs_context_resolution("   ", history=HISTORY) is False


def test_long_query_containing_an_anaphor_still_needs_resolution() -> None:
    """Length alone must not override an explicit dependency signal."""
    query = "根据你刚才的说明，这个方法在中文语料上的检索表现是否会明显下降，需要注意什么？"

    assert needs_context_resolution(query, history=HISTORY) is True


def test_threshold_is_configurable() -> None:
    query = "混合检索的原理"  # 7 chars, no anaphor

    assert needs_context_resolution(query, history=HISTORY, min_self_contained_chars=6) is False
    assert needs_context_resolution(query, history=HISTORY, min_self_contained_chars=20) is True


def test_detection_makes_no_model_call() -> None:
    """The detector must be pure string logic; an LLM call would defeat the purpose."""
    import inspect

    import app.rag.query_dependency as module

    source = inspect.getsource(module)
    for forbidden in ("invoke", "ChatOpenAI", "openai", "requests", "httpx"):
        assert forbidden not in source, forbidden
