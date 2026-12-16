"""Detect whether a follow-up question must be rewritten against conversation history.

Rewriting costs an LLM round-trip per turn, so it is worth skipping for questions that
already stand on their own. The detection is pure string logic on purpose: asking a model
whether rewriting is needed would spend exactly the call this is meant to save.

The two error directions are not symmetric. Missing a dependent question sends an ambiguous
query to retrieval and costs recall; rewriting a self-contained question only costs
latency. The rules below therefore look for reasons to rewrite and skip only when none is
found — a false "needs rewriting" is the cheap mistake.
"""

from __future__ import annotations

import re

# Pronouns and demonstratives that only resolve against something said earlier. Matched as
# substrings for CJK (no word boundaries) and as whole words for Latin script.
_CJK_ANAPHORA = (
    "它",
    "他",
    "她",
    "这",
    "那",
    "其",
    "此",
    "该",
    "上述",
    "前面",
    "刚才",
    "以上",
    "同样",
)
_LATIN_ANAPHORA_PATTERN = re.compile(
    r"\b(it|its|it's|this|that|these|those|they|them|their|the former|the latter|"
    r"above|aforementioned|same)\b",
    re.IGNORECASE,
)
# Openers that continue a previous turn rather than starting a new question.
_CONTINUATION_PREFIXES = (
    "还有",
    "然后",
    "接着",
    "继续",
    "再",
    "那么",
    "并且",
    "另外",
    "以及",
    "为什么",
    "怎么",
    "如何",
    "举个例子",
    "详细",
)
_CONTINUATION_PATTERN = re.compile(
    r"^(and|also|then|what about|how about|why|why not|continue|more|go on)\b",
    re.IGNORECASE,
)
# Below this length a question rarely carries enough of its own subject to retrieve on.
DEFAULT_MIN_SELF_CONTAINED_CHARS = 12


def _strip_punctuation(text: str) -> str:
    return re.sub(r"[\s。！？，、；：,.!?;:\"'“”‘’()（）\[\]【】]+", "", text)


def needs_context_resolution(
    query: str,
    *,
    history: list[dict] | None,
    min_self_contained_chars: int = DEFAULT_MIN_SELF_CONTAINED_CHARS,
) -> bool:
    """Return True when the query should be rewritten against history before retrieval."""
    if not history:
        # Nothing to resolve against; rewriting cannot add information.
        return False

    text = (query or "").strip()
    if not text:
        return False

    if any(marker in text for marker in _CJK_ANAPHORA):
        return True
    if _LATIN_ANAPHORA_PATTERN.search(text):
        return True
    if text.startswith(_CONTINUATION_PREFIXES):
        return True
    if _CONTINUATION_PATTERN.match(text):
        return True

    # A very short question usually leans on the previous turn for its subject.
    if len(_strip_punctuation(text)) < min_self_contained_chars:
        return True

    return False
