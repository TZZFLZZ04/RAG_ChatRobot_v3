"""Chunk-independent evidence matching for RAG retrieval evaluation.

This module deliberately shares no scoring code with retrieval or reranking.
Retrieval scores decide *what is recalled*; evidence matching decides *whether the
labelled ground truth was actually covered*. Reusing one function for both would make
a chunk that was recalled for sharing query terms automatically "support" any answer
sharing those terms, so the two must stay independent (proces.md §5.4).

Labels carry 1-based page numbers because humans transcribe them from the rendered
document. Loader metadata is 0-based. The conversion lives in ``evidence_page_indices``
so the two conventions never mix silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvidenceLabel

_WHITESPACE_PATTERN = re.compile(r"\s+")
_SEGMENT_SPLIT_PATTERN = re.compile(r"[。！？；，、!?;,]+")
# PDF bullet glyphs frequently land in the Unicode private use area (Symbol/Wingdings
# fonts map to U+F0xx). Those codepoints depend on the extractor's glyph mapping, so
# keeping them would tie a supposedly stable label to a pypdf version. They are dropped
# from both the stored text and the match input so either side can change freely.
_UNSTABLE_GLYPH_PATTERN = re.compile(r"[-•●▪·]+")

# A labelled span counts as fully covered once this share of its segments is present.
# Chunk boundaries routinely clip a trailing clause, so demanding 1.0 would make the
# metric measure chunk alignment instead of evidence coverage.
SUFFICIENT_COVERAGE_RATIO = 0.75
# Segments shorter than this carry no discriminative signal (e.g. "的", "and"), so they
# are dropped rather than allowed to match coincidentally. Any surviving segment is a
# substantive clause, which is why a single hit is enough to call the span *partially*
# present instead of requiring a second arbitrary coverage threshold.
MIN_SEGMENT_LENGTH = 4


def normalize_evidence_text(text: str) -> str:
    """Normalize for matching: drop whitespace and extractor-dependent bullet glyphs.

    Whitespace is removed outright rather than collapsed because PDF extraction inserts
    line breaks mid-sentence in CJK text, where no separator belongs.
    """
    without_glyphs = _UNSTABLE_GLYPH_PATTERN.sub("", str(text or ""))
    return _WHITESPACE_PATTERN.sub("", without_glyphs.strip())


def text_sha256(text: str) -> str:
    """Hash the *normalized* text so re-extraction with different wrapping still matches."""
    return "sha256:" + sha256(normalize_evidence_text(text).encode("utf-8")).hexdigest()


def compute_document_key_from_bytes(raw_bytes: bytes) -> str:
    return "sha256:" + sha256(raw_bytes).hexdigest()


def compute_document_key_from_path(file_path: Path, *, block_size: int = 1024 * 1024) -> str:
    """Stream-hash a source file so memory stays bounded regardless of file size."""
    digest = sha256()
    with open(file_path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def evidence_page_indices(label: RagEvidenceLabel) -> tuple[int, ...]:
    """Convert 1-based label pages to the 0-based indices used by loader metadata."""
    return tuple(range(label.page_start - 1, label.page_end))


def _split_segments(normalized_text: str) -> list[str]:
    segments = [
        segment
        for segment in _SEGMENT_SPLIT_PATTERN.split(normalized_text)
        if len(segment) >= MIN_SEGMENT_LENGTH
    ]
    if segments:
        return segments
    # Very short spans have no internal punctuation; treat the whole span as one segment.
    return [normalized_text] if normalized_text else []


def _normalize_source_name(value: str) -> str:
    return str(value or "").replace("\\", "/").strip().lower()


@dataclass
class EvidenceMatch:
    evidence_id: str
    labeled_grade: int
    matched: bool
    effective_grade: int
    coverage_ratio: float
    document_match_basis: str
    page_verified: bool
    first_matched_rank: int | None = None
    matched_chunk_ids: list[str] = field(default_factory=list)
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "labeled_grade": self.labeled_grade,
            "matched": self.matched,
            "effective_grade": self.effective_grade,
            "coverage_ratio": round(self.coverage_ratio, 6),
            "document_match_basis": self.document_match_basis,
            "page_verified": self.page_verified,
            "first_matched_rank": self.first_matched_rank,
            "matched_chunk_ids": list(self.matched_chunk_ids),
            "rejection_reason": self.rejection_reason,
        }


def _resolve_document_basis(label: RagEvidenceLabel, chunk: RetrievedChunk) -> str:
    """Decide whether a chunk belongs to the labelled document.

    Returns ``document_key`` when the strong key matched, ``source_name`` when only the
    weaker filename was available, or ``rejected`` when the keys actively disagree. The
    basis is reported rather than hidden so a report reader can tell how strong the
    match was instead of silently trusting a filename.
    """
    metadata = chunk.metadata or {}
    chunk_key = metadata.get("document_key")

    if label.document_key and chunk_key:
        return "document_key" if chunk_key == label.document_key else "rejected"

    if _normalize_source_name(chunk.source_name) == _normalize_source_name(label.source_name):
        return "source_name"
    return "rejected"


def _chunk_page(chunk: RetrievedChunk) -> int | None:
    page = (chunk.metadata or {}).get("page")
    if page is None:
        return None
    try:
        return int(page)
    except (TypeError, ValueError):
        return None


def match_evidence_against_chunks(
    *,
    labels: Sequence[RagEvidenceLabel],
    chunks: Iterable[RetrievedChunk],
) -> list[EvidenceMatch]:
    """Match each labelled evidence span against retrieved chunks.

    Matching is union-based across chunks: a span split by a chunk boundary is still
    considered covered when its parts appear in different chunks. That is what makes the
    same label reusable across different splitting strategies.
    """
    ranked_chunks = list(chunks)
    matches: list[EvidenceMatch] = []

    for label in labels:
        expected_pages = set(evidence_page_indices(label))
        normalized_evidence = normalize_evidence_text(label.text)
        segments = _split_segments(normalized_evidence)

        covered_segments: set[int] = set()
        matched_chunk_ids: list[str] = []
        first_matched_rank: int | None = None
        bases: list[str] = []
        page_verified = False
        # Whether any retrieved chunk actually sat on a labelled page. This separates
        # "the right page was retrieved but the text did not line up" from the far more
        # common "the right page was never retrieved at all" — reporting the former for
        # the latter sends debugging in the wrong direction.
        saw_labelled_page = False
        saw_document_match = False

        for rank, chunk in enumerate(ranked_chunks, start=1):
            basis = _resolve_document_basis(label, chunk)
            if basis == "rejected":
                continue
            saw_document_match = True

            chunk_page = _chunk_page(chunk)
            if chunk_page is not None and expected_pages and chunk_page not in expected_pages:
                continue
            if chunk_page is not None and expected_pages:
                saw_labelled_page = True

            normalized_chunk = normalize_evidence_text(chunk.content or "")
            if not normalized_chunk:
                continue

            hit_indices = {
                index
                for index, segment in enumerate(segments)
                if segment and segment in normalized_chunk
            }
            if not hit_indices:
                continue

            covered_segments |= hit_indices
            matched_chunk_ids.append(chunk.chunk_id)
            bases.append(basis)
            if chunk_page is not None:
                page_verified = True
            if first_matched_rank is None:
                first_matched_rank = rank

        coverage_ratio = (len(covered_segments) / len(segments)) if segments else 0.0

        if coverage_ratio >= SUFFICIENT_COVERAGE_RATIO:
            matched = True
            effective_grade = label.relevance_grade
        elif covered_segments:
            matched = True
            # Partial coverage cannot be sufficient evidence even when labelled grade 2.
            effective_grade = min(label.relevance_grade, 1)
        else:
            matched = False
            effective_grade = 0

        if matched:
            document_match_basis = "document_key" if "document_key" in bases else "source_name"
            rejection_reason = None
        else:
            document_match_basis = "rejected" if not saw_document_match else "none"
            if not saw_document_match:
                rejection_reason = "document_key or source_name did not match"
            elif expected_pages and not saw_labelled_page:
                rejection_reason = "no retrieved chunk was on the labelled evidence pages"
            else:
                rejection_reason = "evidence text not found in retrieved chunks"
            matched_chunk_ids = []
            first_matched_rank = None

        matches.append(
            EvidenceMatch(
                evidence_id=label.evidence_id,
                labeled_grade=label.relevance_grade,
                matched=matched,
                effective_grade=effective_grade,
                coverage_ratio=coverage_ratio,
                document_match_basis=document_match_basis,
                page_verified=page_verified,
                first_matched_rank=first_matched_rank,
                matched_chunk_ids=matched_chunk_ids,
                rejection_reason=rejection_reason,
            )
        )

    return matches
