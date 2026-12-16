"""Assemble the answer context from retrieved chunks under a character budget.

Selection order is retrieval order, so a better-ranked chunk is never displaced by a
worse-ranked one. Only serving-time signals are used — rank, content duplication and the
remaining budget. Evaluation ground truth must never reach this module, or trimming would
be tuned on labels the product does not have (proces.md §8.3 B item 5).

A chunk that does not fit is dropped whole rather than cut. A fragment ending mid-sentence
carries no marker telling the model it is incomplete, which is worse than its absence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from app.schemas.chat import RetrievedChunk

_WHITESPACE_PATTERN = re.compile(r"\s+")
# Overlap shorter than this is likely a coincidental shared phrase rather than the tail
# the splitter deliberately repeated, so trimming it could remove real content.
_MIN_OVERLAP_CHARS = 8


@dataclass
class AnswerContext:
    context: str
    included_chunk_ids: list[str] = field(default_factory=list)
    dropped_chunk_ids: list[str] = field(default_factory=list)
    duplicate_chunk_ids: list[str] = field(default_factory=list)
    used_chars: int = 0
    trimmed_overlap_chars: int = 0

    @property
    def budget_exhausted(self) -> bool:
        return bool(self.dropped_chunk_ids)


def _normalize(text: str) -> str:
    return _WHITESPACE_PATTERN.sub("", text or "")


def _is_adjacent_same_document(previous: RetrievedChunk, current: RetrievedChunk) -> bool:
    if previous.document_id != current.document_id:
        return False
    return abs(int(current.chunk_index) - int(previous.chunk_index)) == 1


def _overlap_length(previous_text: str, current_text: str) -> int:
    """Longest suffix of previous_text that is also a prefix of current_text."""
    limit = min(len(previous_text), len(current_text))
    for size in range(limit, _MIN_OVERLAP_CHARS - 1, -1):
        if previous_text.endswith(current_text[:size]):
            return size
    return 0


def build_answer_context(
    chunks: list[RetrievedChunk],
    *,
    max_chars: int,
    max_chunks: int | None = None,
    separator: str = "\n\n",
) -> AnswerContext:
    """Build the answer context, keeping whole chunks and skipping redundant text.

    ``max_chunks`` bounds how many chunks reach the prompt independently of the character
    budget. Wide recall deliberately retrieves far more candidates than belong in a prompt;
    past a certain count extra chunks add tokens without adding evidence coverage, and
    long contexts push material into the positions models attend to least.
    """
    result = AnswerContext(context="")
    if max_chars <= 0 or (max_chunks is not None and max_chunks <= 0):
        result.dropped_chunk_ids = [chunk.chunk_id for chunk in chunks if (chunk.content or "").strip()]
        return result

    parts: list[str] = []
    used = 0
    normalized_included: list[str] = []
    previous_included: RetrievedChunk | None = None
    previous_text: str = ""

    for chunk in chunks:
        content = (chunk.content or "").strip()
        if not content:
            continue

        normalized = _normalize(content)
        # Skip anything already fully represented; the splitter's overlap and duplicate
        # uploads both produce chunks whose text adds nothing.
        if any(normalized in seen for seen in normalized_included):
            result.duplicate_chunk_ids.append(chunk.chunk_id)
            continue

        text = content
        if previous_included is not None and _is_adjacent_same_document(previous_included, chunk):
            overlap = _overlap_length(previous_text, text)
            if overlap:
                text = text[overlap:].lstrip()
                result.trimmed_overlap_chars += overlap
                if not text:
                    result.duplicate_chunk_ids.append(chunk.chunk_id)
                    continue

        if max_chunks is not None and len(parts) >= max_chunks:
            # Chunk budget spent. Duplicates never reach here, so a skipped duplicate
            # does not cost a slot.
            result.dropped_chunk_ids.append(chunk.chunk_id)
            continue

        header = f"[{len(parts) + 1}] {chunk.source_name}\n"
        block = f"{header}{text}"
        addition = len(block) + (len(separator) if parts else 0)

        if used + addition > max_chars:
            # Drop this chunk but keep scanning: a later, smaller chunk may still fit.
            result.dropped_chunk_ids.append(chunk.chunk_id)
            continue

        parts.append(block)
        used += addition
        normalized_included.append(_normalize(text))
        result.included_chunk_ids.append(chunk.chunk_id)
        previous_included = chunk
        previous_text = text

    result.context = separator.join(parts)
    result.used_chars = len(result.context)
    return result
