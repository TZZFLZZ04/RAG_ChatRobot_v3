"""Refusal detection, fixed against the answers that actually broke it.

The first live refusal run scored abstention_accuracy 0.5455 with correct_refusal 0 — and
every one of those five verdicts was wrong. The model had refused correctly each time,
opening with 「根据现有资料无法确定。」 and then explaining what the context did contain.

Two defects, both mine:

  1. The phrase list had 无法回答 but not 无法确定.
  2. A 120-character cap rejected anything longer. That heuristic assumed a long reply must be
     answering, but a *well-formed* refusal explains why it cannot answer, so it is naturally
     long. Length does not discriminate.

What does discriminate is *where* the refusal sits and whether substantive content follows:
declining up front and then describing the gap is a refusal; conceding a gap and then
answering anyway is not. These are verbatim answers from that run.
"""

from __future__ import annotations

import pytest

from app.rag.abstention import AbstentionOutcome, looks_like_refusal, score_abstention

# Verbatim from the 2026-08-25 refusal run against stealth/ox-alpha.
REAL_REFUSALS = [
    # 400+ chars: refuses, then enumerates what the context actually covers.
    (
        "根据现有资料无法确定。\n\n"
        "提供的上下文中没有提及任何具体的统计检验方法（如 t 检验、方差分析、卡方检验等）"
        "来验证实验结果的显著性。\n\n上下文中相关的内容仅包括：\n"
        "- **模型评估指标**：文档 [12] 提到通过准确率、精确率、召回率、F1 分数以及 ROC 曲线和 "
        "AUC 值来比较不同模型在验证集上的表现，但这些是性能评估指标，并非统计显著性检验方法。\n"
        "- **实验设计**：文档 [3]、[4] 提到了实验的自变量、因变量、控制变量及自动实验设计等概念，"
        "但未涉及具体的显著性检验方法。\n\n如需了解统计检验方法的相关内容，建议查阅其他资料。"
    ),
    (
        "根据现有资料无法确定。\n\n"
        "提供的上下文内容主要涉及学术论文写作指令（如论文分析、文献阅读、润色降重、审稿反馈处理、"
        "致谢撰写等）以及数据科学竞赛入门内容，其中并未包含关于如何处理合作者之间署名顺序争议的"
        "建议或指导。"
    ),
    (
        "根据现有资料无法确定。\n\n提供的上下文内容主要涉及学术论文写作相关的指令，例如：\n"
        "- 撰写论文标题、摘要\n- 撰写投稿《自然》杂志的封面信\n- 解释审稿人反馈\n"
        "以及 Kaggle 数据科学竞赛入门相关内容。\n\n"
        "这些资料中均未提及关于撰写**国家自然科学基金申请书**的具体指令或建议。"
    ),
    (
        "根据现有资料无法确定。\n\n提供的上下文内容主要来自《50个顶级的DeepSeek学术论文指令》文档，"
        "涵盖的主题包括：\n\n- 学术角色预设\n- 论文润色与语法检查\n- 参考文献格式校正（如APA格式）\n"
        "但文档中**没有涉及论文答辩问答环节的准备方法**相关内容，因此无法基于现有资料回答该问题。"
    ),
    (
        "根据现有资料无法确定。\n\n"
        "提供的上下文内容主要涉及学术论文的润色、翻译、摘要撰写、Cover letter、参考文献格式、"
        "审稿意见处理等指令，但并未包含关于投稿时利益冲突声明应写明哪些内容的相关信息。"
    ),
]


@pytest.mark.parametrize("answer", REAL_REFUSALS, ids=range(len(REAL_REFUSALS)))
def test_real_model_refusals_are_recognised(answer: str) -> None:
    assert looks_like_refusal(answer) is True


@pytest.mark.parametrize("answer", REAL_REFUSALS, ids=range(len(REAL_REFUSALS)))
def test_real_refusals_on_unanswerable_cases_score_as_correct(answer: str) -> None:
    result = score_abstention(answerable=False, answer=answer)

    assert result.outcome is AbstentionOutcome.CORRECT_REFUSAL
    assert result.score == 1.0


def test_length_alone_no_longer_rejects_a_refusal() -> None:
    """The 120-char cap was the main defect: a good refusal explains itself and is long."""
    long_refusal = "根据现有资料无法确定。" + "上下文只涉及论文润色与翻译指令。" * 20

    assert looks_like_refusal(long_refusal) is True


def test_hedging_then_answering_is_still_not_a_refusal() -> None:
    """The property that must survive the fix."""
    hedged = (
        "文档没有直接给出定义，但根据上下文，摘要应概括研究目标、研究方法、"
        "主要发现以及研究的意义，并保持清晰连贯。"
    )

    assert looks_like_refusal(hedged) is False
    assert score_abstention(answerable=True, answer=hedged).outcome is AbstentionOutcome.ANSWERED


def test_a_gap_mentioned_only_late_in_a_substantive_answer_is_not_a_refusal() -> None:
    """Answering first and noting a gap afterwards must not be read as declining."""
    answer = (
        "摘要应概括研究目标、研究方法、主要发现以及研究的意义或影响，并保持清晰连贯。"
        "至于具体字数，文档中没有提到。"
    )

    assert looks_like_refusal(answer) is False


def test_ordinary_answer_containing_a_negation_is_not_a_refusal() -> None:
    answer = "标题中没有多余的修饰词，应当简洁明确且信息充分。"

    assert looks_like_refusal(answer) is False


def test_known_limitation_a_refusal_buried_after_a_preamble_is_missed() -> None:
    """Documents the boundary of the first-sentence rule rather than hiding it.

    A model that opens with filler and declines only in sentence two reads as answered. The
    tradeoff is deliberate: widening the window is what previously caused a late-mentioned gap
    to be misread as a refusal. If a model is observed doing this, the fix is to detect the
    preamble, not to widen the window again.
    """
    buried = "这是一个很好的问题。根据现有资料无法确定。"

    assert looks_like_refusal(buried) is False


@pytest.mark.parametrize(
    "wording",
    [
        "根据现有资料无法确定。",
        "无法根据提供的上下文回答该问题。",
        "上下文中并未包含相关信息。",
        "文档中没有涉及这一主题。",
        "资料中未提及该内容。",
        "提供的资料不足以回答这个问题。",
        "I cannot answer this based on the provided context.",
        "The provided context does not contain this information.",
    ],
)
def test_common_refusal_wordings_are_covered(wording: str) -> None:
    assert looks_like_refusal(wording) is True
