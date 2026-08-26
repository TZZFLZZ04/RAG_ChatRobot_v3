from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from math import ceil
from math import log2
from pathlib import Path
import re
from time import perf_counter, sleep
from typing import Any, Callable, Iterable, Literal, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError

from app.core.config import Settings
from app.core.exceptions import EmptyJudgeResponseError, ServiceUnavailableError
from app.core.tracing import traced_span
from app.rag.claims import score_claim_correctness
from app.rag.context import build_answer_context
from app.rag.evidence import EvidenceMatch, match_evidence_against_chunks
from app.rag.abstention import score_abstention
from app.rag.evidence_groups import evaluate_group_sufficiency
from app.rag.facts import score_fact_completeness
from app.rag.gold_context import build_gold_evidence_context
from app.rag.judge_rubric import JUDGE_PROMPT_VERSION, build_judge_system_prompt
from app.rag.prompts import build_system_prompt
from app.rag.retrieval import compute_keyword_score, extract_search_terms, normalize_search_text
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import (
    RagAbstentionMetricBundle,
    RagAbstentionMetricSummary,
    RagAnswerMetricBundle,
    RagAnswerMetricSummary,
    RagEvaluationCase,
    RagEvaluationCaseResult,
    RagEvaluationDataset,
    RagEvaluationReport,
    RagEvaluationSummary,
    RagEvidenceMatchRecord,
    RagEvidenceMetricBundle,
    RagEvidenceMetricSummary,
    RagJudgeProvenance,
    RagLatencyMetricBundle,
    RagLatencyMetricSummary,
    RagLlmJudgeMetricBundle,
    RagLlmJudgeMetricSummary,
    RagForbiddenClaim,
    RagMetricBundle,
    RagMetricSummary,
    RagRequiredFact,
    RagRetrievedItem,
    RagRunConfigSnapshot,
    RagSourceMetricBundle,
    RagSourceMetricSummary,
    RagTokenUsageBundle,
    RagTokenUsageSummary,
)
from app.services.retrieval_service import RetrievalService

T = TypeVar("T")
# gold_evidence is a diagnostic mode: it answers from the labelled evidence instead of
# from retrieval, which is the only way to attribute a low completeness to retrieval or
# to generation (§5.3). Never valid on a serving path.
AnswerMode = Literal["off", "auto", "dataset", "generate", "gold_evidence"]
JudgeMode = Literal["off", "auto", "require"]

_SENTENCE_SPLIT_PATTERN = re.compile(r"[。！？!?；;\n]+")
_JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
# Fragments made only of markdown punctuation carry no claim that could be grounded.
_MARKDOWN_ONLY_PATTERN = re.compile(r"[\s*#>_\-=`~|\[\]().]+")
# Applied to a CJK bigram bag-of-words support score. Deliberately named rather than
# inlined: §5.4 requires a threshold to record how it was calibrated, and this one has
# no calibration behind it, so it must not be used as an acceptance gate.
DEFAULT_GROUNDEDNESS_THRESHOLD = 0.35

# Why two latency figures this pipeline cannot produce are still named in every report
# (§8.5 route B). Evaluation calls retrieval_service.retrieve and a one-shot llm.invoke
# directly, bypassing ChatService: nothing streams, so there is no first token to time, and
# no request boundary whose duration would mean anything to a user. Stating the reason beats
# omitting the field, because an omitted metric reads as "fine" rather than "not measured" —
# the D1 mistake that made a source-only dataset report 0.00 as though it had scored zero.
UNMEASURABLE_LATENCY_REASONS: dict[str, str] = {
    "user_total_ms": (
        "evaluation bypasses ChatService and issues a single non-streaming llm.invoke, so no "
        "request boundary corresponds to a user's end-to-end wait; use the Prometheus "
        "histograms in app/core/metrics.py instead"
    ),
    "time_to_first_token_ms": (
        "the evaluation answer call is not streamed, so there is no first token to time"
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ordered_unique(values: Iterable[T]) -> list[T]:
    seen: set[T] = set()
    ordered: list[T] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


class RagEvaluationService:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        settings: Settings | None = None,
        answer_generator: Callable[[str, list[RetrievedChunk]], str] | None = None,
        llm_judge_evaluator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.retrieval_service = retrieval_service
        self.settings = settings
        self.answer_generator = answer_generator
        self.llm_judge_evaluator = llm_judge_evaluator
        self._answer_llm: ChatOpenAI | None = None
        self._judge_llm: ChatOpenAI | None = None

    def evaluate_retrieval_dataset(
        self,
        dataset: RagEvaluationDataset,
        *,
        collection_id_override: str | None = None,
        top_k_override: int | None = None,
        use_hybrid_search_override: bool | None = None,
        use_rerank_override: bool | None = None,
        answer_mode: AnswerMode = "auto",
        llm_judge_mode: JudgeMode = "off",
        progress_callback: Callable[[int, int], None] | None = None,
        experiment_label: str | None = None,
    ) -> RagEvaluationReport:
        case_results: list[RagEvaluationCaseResult] = []
        summary_top_k = top_k_override or dataset.default_top_k or self._configured_top_k()
        total_cases = len(dataset.cases)

        for completed_cases, case in enumerate(dataset.cases, start=1):
            case_results.append(
                self.evaluate_retrieval_case(
                    case,
                    dataset=dataset,
                    collection_id_override=collection_id_override,
                    top_k_override=top_k_override,
                    use_hybrid_search_override=use_hybrid_search_override,
                    use_rerank_override=use_rerank_override,
                    answer_mode=answer_mode,
                    llm_judge_mode=llm_judge_mode,
                )
            )
            if progress_callback is not None:
                progress_callback(completed_cases, total_cases)

        evaluated_at = _utc_now()
        return RagEvaluationReport(
            dataset_name=dataset.dataset_name,
            description=dataset.description,
            evaluated_at=evaluated_at,
            summary=self._build_summary(
                dataset=dataset,
                case_results=case_results,
                summary_top_k=summary_top_k,
                evaluated_at=evaluated_at,
                experiment_label=experiment_label,
            ),
            case_results=case_results,
        )

    def evaluate_retrieval_case(
        self,
        case: RagEvaluationCase,
        *,
        dataset: RagEvaluationDataset,
        collection_id_override: str | None = None,
        top_k_override: int | None = None,
        use_hybrid_search_override: bool | None = None,
        use_rerank_override: bool | None = None,
        answer_mode: AnswerMode = "auto",
        llm_judge_mode: JudgeMode = "off",
    ) -> RagEvaluationCaseResult:
        tracing_enabled = bool(
            getattr(self.settings, "observability_tracing_enabled", False)
        )
        with traced_span("rag_request", enabled=tracing_enabled):
            return self._evaluate_retrieval_case(
                case,
                dataset=dataset,
                collection_id_override=collection_id_override,
                top_k_override=top_k_override,
                use_hybrid_search_override=use_hybrid_search_override,
                use_rerank_override=use_rerank_override,
                answer_mode=answer_mode,
                llm_judge_mode=llm_judge_mode,
            )

    def _evaluate_retrieval_case(
        self,
        case: RagEvaluationCase,
        *,
        dataset: RagEvaluationDataset,
        collection_id_override: str | None = None,
        top_k_override: int | None = None,
        use_hybrid_search_override: bool | None = None,
        use_rerank_override: bool | None = None,
        answer_mode: AnswerMode = "auto",
        llm_judge_mode: JudgeMode = "off",
    ) -> RagEvaluationCaseResult:
        collection_id = collection_id_override or case.collection_id or dataset.default_collection_id
        if not collection_id:
            raise ValueError(
                f"Evaluation case '{case.case_id}' is missing collection_id and dataset default_collection_id."
            )

        top_k = (
            top_k_override
            or case.top_k
            or dataset.default_top_k
            or self._configured_top_k()
        )
        use_hybrid_search = self._resolve_optional_override(
            use_hybrid_search_override,
            case.use_hybrid_search,
            dataset.default_use_hybrid_search,
        )
        use_rerank = self._resolve_optional_override(
            use_rerank_override,
            case.use_rerank,
            dataset.default_use_rerank,
        )

        retrieval_started_at = perf_counter()
        retrieved_chunks, retrieval_timings = self.retrieval_service.retrieve_with_timings(
            query=case.query,
            collection_id=collection_id,
            top_k=top_k,
            use_hybrid_search=use_hybrid_search,
            use_rerank=use_rerank,
        )
        retrieval_ms = (perf_counter() - retrieval_started_at) * 1000

        evidence_metrics, evidence_primary_metrics = self._build_evidence_metrics(
            case=case,
            retrieved_chunks=retrieved_chunks,
            top_k=top_k,
        ) if case.relevant_evidence else (None, None)

        chunk_metrics = self._build_metrics(
            retrieved_ids=[chunk.chunk_id for chunk in retrieved_chunks],
            relevant_ids=case.relevant_chunk_ids,
            top_k=top_k,
        ) if case.relevant_chunk_ids else None

        document_metrics = self._build_metrics(
            retrieved_ids=_ordered_unique(chunk.document_id for chunk in retrieved_chunks),
            relevant_ids=case.relevant_document_ids,
            top_k=top_k,
        ) if case.relevant_document_ids else None

        # Evidence labels are the strongest ground truth available, so they take
        # precedence over chunk/document ids, which are tied to a specific splitting run.
        if evidence_metrics is not None:
            primary_label_level = "evidence"
            primary_metrics = evidence_primary_metrics
        elif chunk_metrics is not None:
            primary_label_level = "chunk"
            primary_metrics = chunk_metrics
        elif document_metrics is not None:
            primary_label_level = "document"
            primary_metrics = document_metrics
        elif case.expected_sources:
            primary_label_level = "source-only"
            primary_metrics = None
        else:
            primary_label_level = "unavailable"
            primary_metrics = None

        source_metrics = self._build_source_metrics(
            retrieved_chunks=retrieved_chunks[:top_k],
            expected_sources=case.expected_sources,
        ) if case.expected_sources else None

        notes = self._build_case_notes(retrieved_chunks=retrieved_chunks)
        (
            answer_source,
            answer,
            answer_token_usage,
            context_build_ms,
            answer_generation_ms,
        ) = self._resolve_answer(
            case=case,
            query=case.query,
            retrieved_chunks=retrieved_chunks,
            answer_mode=answer_mode,
            notes=notes,
        )

        answer_metrics = None
        if answer:
            answer_metrics = self._build_answer_metrics(
                query=case.query,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                expected_answer_contains=case.expected_answer_contains,
                reference_answer=case.reference_answer,
                required_facts=case.required_facts,
                forbidden_claims=case.forbidden_claims,
            )

        # Scored for every case, not only unanswerable ones: refusing a question the corpus
        # does answer is its own failure, and the two directions need separate counts.
        abstention = score_abstention(answerable=case.answerable, answer=answer)
        abstention_metrics = RagAbstentionMetricBundle(
            outcome=abstention.outcome.value,
            refused=abstention.refused,
            answerable=case.answerable,
            score=abstention.score,
        )

        llm_judge_metrics, llm_judge_ms = self._resolve_llm_judge_metrics(
            case=case,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            llm_judge_mode=llm_judge_mode,
            notes=notes,
        )
        token_usage = answer_token_usage
        # Two separate totals on purpose (§8.1). The judge is an offline grader that never
        # runs in a user request, so folding its time into a single "total" would describe a
        # cost no user pays — and that figure was being rendered as "Latency" in the panel.
        answer_total_ms = (
            retrieval_ms + (context_build_ms or 0.0) + (answer_generation_ms or 0.0)
            if answer is not None
            else None
        )
        total_ms = (
            retrieval_ms
            + (context_build_ms or 0.0)
            + (answer_generation_ms or 0.0)
            + (llm_judge_ms or 0.0)
        )

        return RagEvaluationCaseResult(
            case_id=case.case_id,
            query=case.query,
            collection_id=collection_id,
            top_k=top_k,
            relevant_chunk_ids=case.relevant_chunk_ids,
            relevant_document_ids=case.relevant_document_ids,
            expected_sources=case.expected_sources,
            retrieved=[
                RagRetrievedItem(
                    rank=index,
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    source_name=chunk.source_name,
                    source_path=chunk.source_path,
                    score=chunk.score,
                    retrieval_channels=list((chunk.metadata or {}).get("retrieval_channels", [])),
                    page=(chunk.metadata or {}).get("page"),
                    content=chunk.content,
                    metadata=dict(chunk.metadata or {}),
                )
                for index, chunk in enumerate(retrieved_chunks, start=1)
            ],
            relevant_evidence_ids=[label.evidence_id for label in case.relevant_evidence],
            primary_label_level=primary_label_level,
            primary_metrics=primary_metrics,
            evidence_metrics=evidence_metrics,
            chunk_metrics=chunk_metrics,
            document_metrics=document_metrics,
            source_metrics=source_metrics,
            answer_source=answer_source,
            answer=answer,
            answer_metrics=answer_metrics,
            abstention_metrics=abstention_metrics,
            llm_judge_metrics=llm_judge_metrics,
            latency_metrics=RagLatencyMetricBundle(
                retrieval_ms=round(retrieval_ms, 3),
                query_embedding_ms=round(retrieval_timings["query_embedding_ms"], 3),
                dense_search_ms=round(retrieval_timings["dense_search_ms"], 3),
                keyword_search_ms=round(retrieval_timings["keyword_search_ms"], 3),
                fusion_ms=round(retrieval_timings["fusion_ms"], 3),
                rerank_ms=round(retrieval_timings["rerank_ms"], 3),
                context_build_ms=round(context_build_ms, 3)
                if context_build_ms is not None
                else None,
                answer_generation_ms=round(answer_generation_ms, 3)
                if answer_generation_ms is not None
                else None,
                llm_judge_ms=round(llm_judge_ms, 3) if llm_judge_ms is not None else None,
                answer_total_ms=round(answer_total_ms, 3)
                if answer_total_ms is not None
                else None,
                total_ms=round(total_ms, 3),
                unmeasurable_latency=dict(UNMEASURABLE_LATENCY_REASONS),
            ),
            token_usage=token_usage,
            notes=notes,
        )

    def _configured_top_k(self) -> int:
        """The deployed retrieval width, used when nothing pins top_k explicitly."""
        configured = getattr(self.settings, "rag_top_k", None) if self.settings else None
        if configured:
            return int(configured)
        raise ValueError(
            "top_k is unresolved: pass an override, set it on the case or dataset, "
            "or configure rag_top_k."
        )

    def _build_case_notes(
        self,
        *,
        retrieved_chunks: list[RetrievedChunk],
    ) -> list[str]:
        notes: list[str] = []
        if not retrieved_chunks:
            notes.append("No chunks were retrieved for this query.")
        return notes

    def _build_run_config_snapshot(
        self, case_results: list[RagEvaluationCaseResult]
    ) -> RagRunConfigSnapshot:
        """Record what this run was configured with, so it can be compared to another run.

        Reads from settings rather than guessing, and leaves a field absent when settings do
        not carry it: a fabricated value would invent agreement with a baseline and defeat the
        comparability check that exists to prevent exactly that.

        The collection id comes from the results rather than settings, because it is a
        per-case override; recording one value is only honest when every case used the same.
        """
        settings = self.settings
        collection_ids = {
            item.collection_id for item in case_results if item.collection_id
        }
        return RagRunConfigSnapshot(
            vector_backend=getattr(settings, "vector_backend", None),
            embedding_model=getattr(settings, "openai_embedding_model", None),
            answer_model=getattr(settings, "openai_model", None),
            milvus_collection=getattr(settings, "milvus_collection", None),
            application_collection_id=(
                collection_ids.pop() if len(collection_ids) == 1 else None
            ),
            chunk_size=getattr(settings, "rag_chunk_size", None),
            chunk_overlap=getattr(settings, "rag_chunk_overlap", None),
            hybrid_search=getattr(settings, "rag_use_hybrid_search", None),
            rerank=getattr(settings, "rag_use_rerank", None),
            max_context_chars=getattr(settings, "rag_max_context_chars", None),
            context_max_chunks=getattr(settings, "rag_context_max_chunks", None),
        )

    def _build_summary(
        self,
        *,
        dataset: RagEvaluationDataset,
        case_results: list[RagEvaluationCaseResult],
        summary_top_k: int,
        evaluated_at: str | None = None,
        experiment_label: str | None = None,
    ) -> RagEvaluationSummary:
        chunk_metric_bundles = [item.chunk_metrics for item in case_results if item.chunk_metrics is not None]
        document_metric_bundles = [
            item.document_metrics for item in case_results if item.document_metrics is not None
        ]
        answer_metric_bundles = [item.answer_metrics for item in case_results if item.answer_metrics is not None]
        abstention_metric_bundles = [
            item.abstention_metrics for item in case_results if item.abstention_metrics is not None
        ]
        source_metric_bundles = [item.source_metrics for item in case_results if item.source_metrics is not None]
        latency_metric_bundles = [item.latency_metrics for item in case_results if item.latency_metrics is not None]
        token_usage_bundles = [item.token_usage for item in case_results if item.token_usage is not None]
        llm_judge_metric_bundles = [
            item.llm_judge_metrics for item in case_results if item.llm_judge_metrics is not None
        ]
        primary_metric_bundles = [
            item.primary_metrics for item in case_results if item.primary_metrics is not None
        ]
        evidence_metric_bundles = [
            item.evidence_metrics for item in case_results if item.evidence_metrics is not None
        ]
        primary_label_levels = {item.primary_label_level for item in case_results}
        if len(primary_label_levels) == 1:
            primary_label_level = next(iter(primary_label_levels))
        elif primary_label_levels:
            primary_label_level = "mixed"
        else:
            primary_label_level = "unavailable"

        return RagEvaluationSummary(
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.dataset_version,
            total_cases=len(case_results),
            top_k=summary_top_k,
            experiment_label=experiment_label,
            run_config=self._build_run_config_snapshot(case_results),
            primary_label_level=primary_label_level,
            primary_metrics=self._aggregate_metric_summary(primary_metric_bundles)
            if primary_metric_bundles
            else None,
            evidence_metrics=self._aggregate_evidence_metric_summary(evidence_metric_bundles)
            if evidence_metric_bundles
            else None,
            chunk_metrics=self._aggregate_metric_summary(chunk_metric_bundles) if chunk_metric_bundles else None,
            document_metrics=self._aggregate_metric_summary(document_metric_bundles)
            if document_metric_bundles
            else None,
            source_metrics=self._aggregate_source_metric_summary(source_metric_bundles)
            if source_metric_bundles
            else None,
            abstention_metrics=self._aggregate_abstention_metric_summary(
                abstention_metric_bundles
            )
            if abstention_metric_bundles
            else None,
            answer_metrics=self._aggregate_answer_metric_summary(answer_metric_bundles)
            if answer_metric_bundles
            else None,
            judge_provenance=self._build_judge_provenance(
                evaluated_at=evaluated_at or _utc_now()
            )
            if llm_judge_metric_bundles
            else None,
            llm_judge_metrics=self._aggregate_llm_judge_metric_summary(llm_judge_metric_bundles)
            if llm_judge_metric_bundles
            else None,
            latency_metrics=self._aggregate_latency_metric_summary(latency_metric_bundles)
            if latency_metric_bundles
            else None,
            token_usage=self._aggregate_token_usage_summary(token_usage_bundles)
            if token_usage_bundles
            else None,
        )

    def _aggregate_metric_summary(
        self,
        metric_bundles: list[RagMetricBundle],
    ) -> RagMetricSummary:
        case_count = len(metric_bundles)
        if case_count == 0:
            return RagMetricSummary(
                case_count=0,
                precision_at_k=0.0,
                recall_at_k=0.0,
                hit_rate_at_k=0.0,
                mrr_at_k=0.0,
                average_precision_at_k=0.0,
                ndcg_at_k=0.0,
            )

        return RagMetricSummary(
            case_count=case_count,
            precision_at_k=round(sum(item.precision_at_k for item in metric_bundles) / case_count, 6),
            recall_at_k=round(sum(item.recall_at_k for item in metric_bundles) / case_count, 6),
            hit_rate_at_k=round(sum(item.hit_rate_at_k for item in metric_bundles) / case_count, 6),
            mrr_at_k=round(sum(item.mrr_at_k for item in metric_bundles) / case_count, 6),
            average_precision_at_k=round(
                sum(item.average_precision_at_k for item in metric_bundles) / case_count,
                6,
            ),
            ndcg_at_k=round(sum(item.ndcg_at_k for item in metric_bundles) / case_count, 6),
        )

    def _aggregate_abstention_metric_summary(
        self,
        metric_bundles: list[RagAbstentionMetricBundle],
    ) -> RagAbstentionMetricSummary:
        counts = {
            "answered": 0,
            "correct_refusal": 0,
            "over_refusal": 0,
            "hallucinated_answer": 0,
            "no_answer": 0,
        }
        for item in metric_bundles:
            if item.outcome in counts:
                counts[item.outcome] += 1

        # Cases with no answer are excluded from the denominator: a generation failure is
        # neither a correct nor an incorrect abstention decision, and averaging it in either
        # direction would let generation problems masquerade as refusal behaviour.
        scored = [item.score for item in metric_bundles if item.score is not None]
        return RagAbstentionMetricSummary(
            case_count=len(metric_bundles),
            abstention_accuracy=round(sum(scored) / len(scored), 6) if scored else None,
            scored_case_count=len(scored),
            **counts,
        )

    def _aggregate_evidence_metric_summary(
        self,
        metric_bundles: list[RagEvidenceMetricBundle],
    ) -> RagEvidenceMetricSummary:
        case_count = len(metric_bundles)
        sufficiency_values = [
            item.retrieval_sufficiency
            for item in metric_bundles
            if item.retrieval_sufficiency is not None
        ]
        return RagEvidenceMetricSummary(
            case_count=case_count,
            evidence_recall_at_k=round(
                sum(item.evidence_recall_at_k for item in metric_bundles) / case_count, 6
            ),
            evidence_precision_at_k=round(
                sum(item.evidence_precision_at_k for item in metric_bundles) / case_count, 6
            ),
            evidence_mrr_at_k=round(
                sum(item.evidence_mrr_at_k for item in metric_bundles) / case_count, 6
            ),
            evidence_ndcg_at_k=round(
                sum(item.evidence_ndcg_at_k for item in metric_bundles) / case_count, 6
            ),
            # Cases with no grade-2 evidence have no sufficiency value; averaging them in
            # as zeros would understate the metric, so they are excluded and the
            # contributing case count is reported alongside it.
            retrieval_sufficiency=round(
                sum(sufficiency_values) / len(sufficiency_values), 6
            )
            if sufficiency_values
            else None,
            sufficiency_case_count=len(sufficiency_values),
        )

    def _aggregate_answer_metric_summary(
        self,
        metric_bundles: list[RagAnswerMetricBundle],
    ) -> RagAnswerMetricSummary:
        case_count = len(metric_bundles)
        expected_term_scores = [item.expected_term_recall for item in metric_bundles if item.expected_term_recall is not None]
        reference_scores = [item.reference_similarity for item in metric_bundles if item.reference_similarity is not None]

        fact_scores = [
            item.fact_completeness
            for item in metric_bundles
            if item.fact_completeness is not None
        ]
        missed = Counter(
            fact_id for item in metric_bundles for fact_id in item.missing_fact_ids
        )

        claim_scores = [
            item.claim_correctness
            for item in metric_bundles
            if item.claim_correctness is not None
        ]
        claim_correctness = (
            round(sum(claim_scores) / len(claim_scores), 6) if claim_scores else None
        )
        violated = Counter(
            claim_id for item in metric_bundles for claim_id in item.violated_claim_ids
        )
        # Averaged over the same cases claim_correctness covers, so the gap compares like
        # with like instead of contrasting a 31-case mean against a subset mean.
        groundedness_on_claim_cases = [
            item.groundedness_score
            for item in metric_bundles
            if item.claim_correctness is not None
        ]
        groundedness_gap = (
            round(
                sum(groundedness_on_claim_cases) / len(groundedness_on_claim_cases)
                - claim_correctness,
                6,
            )
            if claim_scores and claim_correctness is not None
            else None
        )

        return RagAnswerMetricSummary(
            case_count=case_count,
            fact_completeness=round(sum(fact_scores) / len(fact_scores), 6)
            if fact_scores
            else None,
            fact_completeness_case_count=len(fact_scores),
            most_missed_fact_ids=[fact_id for fact_id, _ in missed.most_common(5)],
            claim_correctness=claim_correctness,
            claim_correctness_case_count=len(claim_scores),
            violated_claim_ids=[claim_id for claim_id, _ in violated.most_common(5)],
            groundedness_minus_claim_correctness=groundedness_gap,
            overall_answer_score=round(sum(item.overall_answer_score for item in metric_bundles) / case_count, 6),
            expected_term_recall=round(sum(expected_term_scores) / len(expected_term_scores), 6)
            if expected_term_scores
            else None,
            query_term_coverage=round(sum(item.query_term_coverage for item in metric_bundles) / case_count, 6),
            groundedness_score=round(sum(item.groundedness_score for item in metric_bundles) / case_count, 6),
            grounded_sentence_ratio=round(
                sum(item.grounded_sentence_ratio for item in metric_bundles) / case_count,
                6,
            ),
            reference_similarity=round(sum(reference_scores) / len(reference_scores), 6)
            if reference_scores
            else None,
            unsupported_statement_count=round(
                sum(item.unsupported_statement_count for item in metric_bundles) / case_count,
                6,
            ),
        )

    def _aggregate_source_metric_summary(
        self,
        metric_bundles: list[RagSourceMetricBundle],
    ) -> RagSourceMetricSummary:
        case_count = len(metric_bundles)
        # Chunk-pooled, not case-averaged: a case returning 2 chunks must not carry the same
        # weight as one returning 20 when the question is "what share of retrieved chunks
        # came from a wrong source".
        wrong_total = sum(item.wrong_source_count for item in metric_bundles)
        retrieved_total = sum(item.retrieved_chunk_count for item in metric_bundles)
        wrong_sources: list[str] = []
        for item in metric_bundles:
            for name in item.wrong_sources:
                if name not in wrong_sources:
                    wrong_sources.append(name)

        return RagSourceMetricSummary(
            case_count=case_count,
            source_match=round(sum(item.source_match for item in metric_bundles) / case_count, 6),
            source_hit_rate=round(sum(item.source_hit_rate for item in metric_bundles) / case_count, 6),
            source_precision=round(1.0 - wrong_total / retrieved_total, 6)
            if retrieved_total
            else None,
            wrong_source_rate=round(wrong_total / retrieved_total, 6) if retrieved_total else None,
            wrong_source_count=wrong_total,
            retrieved_chunk_count=retrieved_total,
            wrong_sources=wrong_sources,
        )

    def _aggregate_latency_metric_summary(
        self,
        metric_bundles: list[RagLatencyMetricBundle],
    ) -> RagLatencyMetricSummary:
        retrieval_values = [item.retrieval_ms for item in metric_bundles]
        answer_values = [
            item.answer_generation_ms
            for item in metric_bundles
            if item.answer_generation_ms is not None
        ]
        judge_values = [
            item.llm_judge_ms
            for item in metric_bundles
            if item.llm_judge_ms is not None
        ]
        total_values = [item.total_ms for item in metric_bundles]
        answer_total_values = [
            item.answer_total_ms
            for item in metric_bundles
            if item.answer_total_ms is not None
        ]
        phase_summary: dict[str, float | None] = {}
        for phase_name in (
            "query_embedding",
            "dense_search",
            "keyword_search",
            "fusion",
            "rerank",
            "context_build",
        ):
            values = [
                value
                for item in metric_bundles
                if (value := getattr(item, f"{phase_name}_ms")) is not None
            ]
            phase_summary[f"avg_{phase_name}_ms"] = self._average(values) if values else None
            phase_summary[f"p50_{phase_name}_ms"] = (
                self._percentile(values, 50) if values else None
            )
            phase_summary[f"p95_{phase_name}_ms"] = (
                self._percentile(values, 95) if values else None
            )
            phase_summary[f"max_{phase_name}_ms"] = round(max(values), 3) if values else None

        return RagLatencyMetricSummary(
            case_count=len(metric_bundles),
            avg_retrieval_ms=self._average(retrieval_values),
            p50_retrieval_ms=self._percentile(retrieval_values, 50),
            p95_retrieval_ms=self._percentile(retrieval_values, 95),
            max_retrieval_ms=round(max(retrieval_values), 3),
            **phase_summary,
            avg_answer_generation_ms=self._average(answer_values) if answer_values else None,
            p50_answer_generation_ms=self._percentile(answer_values, 50) if answer_values else None,
            p95_answer_generation_ms=self._percentile(answer_values, 95) if answer_values else None,
            max_answer_generation_ms=round(max(answer_values), 3) if answer_values else None,
            avg_llm_judge_ms=self._average(judge_values) if judge_values else None,
            p50_llm_judge_ms=self._percentile(judge_values, 50) if judge_values else None,
            p95_llm_judge_ms=self._percentile(judge_values, 95) if judge_values else None,
            max_llm_judge_ms=round(max(judge_values), 3) if judge_values else None,
            avg_answer_total_ms=self._average(answer_total_values)
            if answer_total_values
            else None,
            p50_answer_total_ms=self._percentile(answer_total_values, 50)
            if answer_total_values
            else None,
            p95_answer_total_ms=self._percentile(answer_total_values, 95)
            if answer_total_values
            else None,
            max_answer_total_ms=round(max(answer_total_values), 3)
            if answer_total_values
            else None,
            avg_total_ms=self._average(total_values),
            p50_total_ms=self._percentile(total_values, 50),
            p95_total_ms=self._percentile(total_values, 95),
            max_total_ms=round(max(total_values), 3),
            unmeasurable_latency=dict(UNMEASURABLE_LATENCY_REASONS),
        )

    def _aggregate_token_usage_summary(
        self,
        token_usage_bundles: list[RagTokenUsageBundle],
    ) -> RagTokenUsageSummary:
        case_count = len(token_usage_bundles)
        prompt_tokens = sum(item.prompt_tokens for item in token_usage_bundles)
        completion_tokens = sum(item.completion_tokens for item in token_usage_bundles)
        total_tokens = sum(item.total_tokens for item in token_usage_bundles)
        return RagTokenUsageSummary(
            case_count=case_count,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            avg_prompt_tokens=round(prompt_tokens / case_count, 3),
            avg_completion_tokens=round(completion_tokens / case_count, 3),
            avg_total_tokens=round(total_tokens / case_count, 3),
        )

    def _aggregate_llm_judge_metric_summary(
        self,
        metric_bundles: list[RagLlmJudgeMetricBundle],
    ) -> RagLlmJudgeMetricSummary:
        case_count = len(metric_bundles)
        return RagLlmJudgeMetricSummary(
            case_count=case_count,
            overall_score=round(sum(item.overall_score for item in metric_bundles) / case_count, 6),
            groundedness_score=round(sum(item.groundedness_score for item in metric_bundles) / case_count, 6),
            relevance_score=round(sum(item.relevance_score for item in metric_bundles) / case_count, 6),
            completeness_score=round(sum(item.completeness_score for item in metric_bundles) / case_count, 6),
            factual_consistency_score=round(
                sum(item.factual_consistency_score for item in metric_bundles) / case_count,
                6,
            ),
        )

    def _build_evidence_metrics(
        self,
        *,
        case: RagEvaluationCase,
        retrieved_chunks: list[RetrievedChunk],
        top_k: int,
    ) -> tuple[RagEvidenceMetricBundle, RagMetricBundle]:
        """Score retrieval against stable evidence spans.

        Returns the evidence bundle plus a comparable ``RagMetricBundle`` so the
        dashboard's primary metric slot keeps a single shape across label levels.
        """
        ranked_chunks = retrieved_chunks[:top_k]
        matches = match_evidence_against_chunks(
            labels=case.relevant_evidence,
            chunks=ranked_chunks,
        )

        total_evidence = len(matches)
        matched_count = sum(1 for match in matches if match.matched)
        sufficient_count = sum(1 for match in matches if match.effective_grade >= 2)
        # Only grade-2 spans are *necessary* to answer; grade-1 spans are partially
        # relevant supporting material. Counting them in the sufficiency denominator
        # would make sufficiency unreachable for any case that labels partial evidence,
        # because a grade-1 label is capped at effective grade 1 by construction.
        necessary_count = sum(
            1 for label in case.relevant_evidence if label.relevance_grade >= 2
        )

        evidence_recall = matched_count / total_evidence if total_evidence else 0.0
        # Sufficiency is all-or-nothing per case and evaluated per evidence group: OR within
        # a group, AND across groups. Interchangeable passages therefore do not demand
        # redundant recall (§5.5). Ungrouped spans each form their own group, so datasets
        # written before grouping score exactly as before.
        group_result = evaluate_group_sufficiency(
            labels=case.relevant_evidence,
            matches=matches,
        )
        retrieval_sufficiency = group_result.sufficiency

        # Precision is measured over retrieved chunks: how many of the returned chunks
        # actually contributed to some labelled span.
        contributing_chunk_ids = {
            chunk_id for match in matches for chunk_id in match.matched_chunk_ids
        }
        evidence_precision = (
            len(contributing_chunk_ids) / len(ranked_chunks) if ranked_chunks else 0.0
        )

        ranks = [match.first_matched_rank for match in matches if match.first_matched_rank]
        evidence_mrr = 1.0 / min(ranks) if ranks else 0.0

        evidence_ndcg = self._compute_graded_ndcg(
            matches=matches,
            ranked_chunks=ranked_chunks,
        )

        bundle = RagEvidenceMetricBundle(
            evidence_recall_at_k=round(evidence_recall, 6),
            evidence_precision_at_k=round(evidence_precision, 6),
            evidence_mrr_at_k=round(evidence_mrr, 6),
            evidence_ndcg_at_k=round(evidence_ndcg, 6),
            retrieval_sufficiency=retrieval_sufficiency,
            matched_evidence_count=matched_count,
            sufficient_evidence_count=sufficient_count,
            necessary_evidence_count=necessary_count,
            required_group_count=group_result.required_group_count,
            satisfied_group_count=group_result.satisfied_group_count,
            unsatisfied_groups=group_result.unsatisfied_groups,
            total_evidence_count=total_evidence,
            matches=[RagEvidenceMatchRecord.model_validate(match.to_dict()) for match in matches],
        )

        primary_bundle = RagMetricBundle(
            precision_at_k=round(evidence_precision, 6),
            recall_at_k=round(evidence_recall, 6),
            hit_rate_at_k=1.0 if matched_count else 0.0,
            mrr_at_k=round(evidence_mrr, 6),
            average_precision_at_k=round(evidence_precision * evidence_recall, 6),
            ndcg_at_k=round(evidence_ndcg, 6),
            relevant_retrieved_count=matched_count,
            relevant_total_count=total_evidence,
        )
        return bundle, primary_bundle

    def _compute_graded_ndcg(
        self,
        *,
        matches: list[EvidenceMatch],
        ranked_chunks: list[RetrievedChunk],
    ) -> float:
        """nDCG over 0/1/2 graded relevance, attributed to the rank each chunk sits at."""
        if not ranked_chunks:
            return 0.0

        # A chunk inherits the highest grade among the evidence spans it contributes to.
        grade_by_chunk: dict[str, int] = {}
        for match in matches:
            for chunk_id in match.matched_chunk_ids:
                grade_by_chunk[chunk_id] = max(
                    grade_by_chunk.get(chunk_id, 0),
                    match.effective_grade,
                )

        gains = [grade_by_chunk.get(chunk.chunk_id, 0) for chunk in ranked_chunks]
        dcg = sum(
            (2**gain - 1) / log2(index + 1)
            for index, gain in enumerate(gains, start=1)
        )
        ideal_gains = sorted(gains, reverse=True)
        idcg = sum(
            (2**gain - 1) / log2(index + 1)
            for index, gain in enumerate(ideal_gains, start=1)
        )
        return dcg / idcg if idcg else 0.0

    def _build_metrics(
        self,
        *,
        retrieved_ids: list[str],
        relevant_ids: list[str],
        top_k: int,
    ) -> RagMetricBundle:
        relevant_set = set(relevant_ids)
        ranked_ids = retrieved_ids[:top_k]
        binary_relevance = [1 if item_id in relevant_set else 0 for item_id in ranked_ids]
        relevant_retrieved_count = sum(binary_relevance)
        relevant_total_count = len(relevant_set)

        precision = relevant_retrieved_count / len(ranked_ids) if ranked_ids else 0.0
        recall = relevant_retrieved_count / relevant_total_count if relevant_total_count else 0.0
        hit_rate = 1.0 if relevant_retrieved_count > 0 else 0.0

        reciprocal_rank = 0.0
        for index, is_relevant in enumerate(binary_relevance, start=1):
            if is_relevant:
                reciprocal_rank = 1.0 / index
                break

        precision_sum = 0.0
        hits_so_far = 0
        for index, is_relevant in enumerate(binary_relevance, start=1):
            if not is_relevant:
                continue
            hits_so_far += 1
            precision_sum += hits_so_far / index
        average_precision = precision_sum / relevant_total_count if relevant_total_count else 0.0

        dcg = sum(is_relevant / log2(index + 1) for index, is_relevant in enumerate(binary_relevance, start=1))
        ideal_relevance = [1] * min(relevant_total_count, len(ranked_ids))
        idcg = sum(is_relevant / log2(index + 1) for index, is_relevant in enumerate(ideal_relevance, start=1))
        ndcg = dcg / idcg if idcg else 0.0

        return RagMetricBundle(
            precision_at_k=round(precision, 6),
            recall_at_k=round(recall, 6),
            hit_rate_at_k=round(hit_rate, 6),
            mrr_at_k=round(reciprocal_rank, 6),
            average_precision_at_k=round(average_precision, 6),
            ndcg_at_k=round(ndcg, 6),
            relevant_retrieved_count=relevant_retrieved_count,
            relevant_total_count=relevant_total_count,
        )

    def _build_source_metrics(
        self,
        *,
        retrieved_chunks: list[RetrievedChunk],
        expected_sources: list[str],
    ) -> RagSourceMetricBundle:
        # Compared against source names only, the same rule precision uses. The older form
        # also matched against document_id and chunk_id, which under a bidirectional
        # substring test let a short id match almost any filename — reporting a source hit
        # when no retrieved chunk came from that source. Real UUIDs never collided, so this
        # was latent rather than active, but the two metrics must not disagree on what
        # "from this source" means.
        matched_sources = [
            expected_source
            for expected_source in expected_sources
            if any(
                self._chunk_is_from_expected_source(chunk, [expected_source])
                for chunk in retrieved_chunks
            )
        ]

        # source_match only asks whether each expected source appeared somewhere in Top-K, so
        # it saturates at 1.0 as soon as the right document is present — distractors cannot
        # move it. Precision answers the complementary question and is what makes
        # wrong-source retrieval measurable at all (§10 phase 6).
        wrong_sources: list[str] = []
        from_expected = 0
        for chunk in retrieved_chunks:
            if self._chunk_is_from_expected_source(chunk, expected_sources):
                from_expected += 1
            elif chunk.source_name and chunk.source_name not in wrong_sources:
                wrong_sources.append(chunk.source_name)

        # None rather than 0.0 when nothing was retrieved: 0.0 would assert that every
        # returned chunk came from a wrong source, when none were returned at all.
        source_precision = (
            round(from_expected / len(retrieved_chunks), 6) if retrieved_chunks else None
        )

        return RagSourceMetricBundle(
            source_match=round(len(matched_sources) / len(expected_sources), 6)
            if expected_sources
            else 0.0,
            source_hit_rate=1.0 if matched_sources else 0.0,
            matched_sources=matched_sources,
            expected_source_count=len(expected_sources),
            source_precision=source_precision,
            wrong_source_rate=(
                round(1.0 - source_precision, 6) if source_precision is not None else None
            ),
            wrong_source_count=len(retrieved_chunks) - from_expected,
            retrieved_chunk_count=len(retrieved_chunks),
            wrong_sources=wrong_sources,
        )

    def _resolve_answer(
        self,
        *,
        case: RagEvaluationCase,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        answer_mode: AnswerMode,
        notes: list[str],
    ) -> tuple[
        str | None,
        str | None,
        RagTokenUsageBundle | None,
        float | None,
        float | None,
    ]:
        if answer_mode == "off":
            return None, None, None, None, None

        if answer_mode in {"auto", "dataset"} and case.candidate_answer:
            return "dataset", case.candidate_answer, None, None, None

        if answer_mode == "dataset":
            notes.append("answer_mode=dataset but candidate_answer is missing, so answer scoring was skipped.")
            return None, None, None, None, None

        if answer_mode == "gold_evidence" and not case.relevant_evidence:
            notes.append(
                "answer_mode=gold_evidence but the case has no evidence labels, so answer "
                "scoring was skipped."
            )
            return None, None, None, None, None

        if answer_mode in {"auto", "generate", "gold_evidence"}:
            try:
                tracing_enabled = bool(
                    getattr(self.settings, "observability_tracing_enabled", False)
                )
                context_started_at = perf_counter()
                with traced_span("context_build", enabled=tracing_enabled):
                    if answer_mode == "gold_evidence":
                        # Diagnostic path: answer from the labelled evidence so a low
                        # completeness can be attributed to retrieval or to generation (§5.3).
                        gold = build_gold_evidence_context(case.relevant_evidence)
                        if not gold.context:
                            notes.append(
                                "answer_mode=gold_evidence found no grade-2 evidence, so "
                                "answer scoring was skipped."
                            )
                            return None, None, None, None, None
                        context = gold.context
                    else:
                        context = self._build_context(retrieved_chunks)
                context_build_ms = (perf_counter() - context_started_at) * 1000

                started_at = perf_counter()
                with traced_span("answer_generation", enabled=tracing_enabled):
                    answer, token_usage = self._run_with_rate_limit_retry(
                        operation=lambda: self._generate_answer(
                            query=query,
                            retrieved_chunks=retrieved_chunks,
                            context=context,
                        ),
                        operation_name="Automatic answer generation",
                        notes=notes,
                    )
                return (
                    "generated",
                    answer,
                    token_usage,
                    context_build_ms,
                    (perf_counter() - started_at) * 1000,
                )
            except Exception as exc:
                notes.append(f"Automatic answer generation failed: {exc}")
                return None, None, None, None, None

        return None, None, None, None, None

    def _resolve_llm_judge_metrics(
        self,
        *,
        case: RagEvaluationCase,
        answer: str | None,
        retrieved_chunks: list[RetrievedChunk],
        llm_judge_mode: JudgeMode,
        notes: list[str],
    ) -> tuple[RagLlmJudgeMetricBundle | None, float | None]:
        if llm_judge_mode == "off":
            return None, None
        if not answer:
            notes.append("LLM judge skipped because no answer was available.")
            return None, None

        if llm_judge_mode == "auto" and not self._can_run_llm_judge():
            notes.append(
                "LLM judge skipped: no independent judge is configured. Set "
                "RAG_EVAL_LLM_JUDGE_MODEL to a model different from OPENAI_MODEL, or "
                "inject a custom evaluator."
            )
            return None, None

        try:
            started_at = perf_counter()
            tracing_enabled = bool(
                getattr(self.settings, "observability_tracing_enabled", False)
            )
            with traced_span("offline_judge", enabled=tracing_enabled):
                result = self._run_with_rate_limit_retry(
                    operation=lambda: self._run_llm_judge(
                        query=case.query,
                        answer=answer,
                        retrieved_chunks=retrieved_chunks,
                        expected_answer_contains=case.expected_answer_contains,
                        reference_answer=case.reference_answer,
                    ),
                    operation_name="LLM judge evaluation",
                    notes=notes,
                )
            return result, (perf_counter() - started_at) * 1000
        except Exception as exc:
            notes.append(f"LLM judge evaluation failed: {exc}")
            if llm_judge_mode == "require":
                raise
            return None, None

    def _run_with_rate_limit_retry(
        self,
        *,
        operation: Callable[[], T],
        operation_name: str,
        notes: list[str],
    ) -> T:
        """Retry an upstream call while the failure is transient.

        Covers rate limits, timeouts, connection drops and gateway errors — all of which
        mean the request produced no result, so retrying invents nothing. Deterministic
        rejections such as 400 are raised immediately: retrying them only burns quota. A
        failure that persists past the retry budget is raised, never swallowed.
        """
        max_retries = max(int(getattr(self.settings, "rag_eval_llm_max_retries", 5)), 0)
        base_seconds = max(float(getattr(self.settings, "rag_eval_llm_retry_base_seconds", 1.0)), 0.0)
        for retry_index in range(max_retries + 1):
            try:
                return operation()
            except Exception as exc:
                kind = self._transient_failure_kind(exc)
                if kind is None or retry_index >= max_retries:
                    raise
                delay_seconds = base_seconds * (2**retry_index)
                notes.append(
                    f"{operation_name} failed with {kind}; retry "
                    f"{retry_index + 1}/{max_retries} in {delay_seconds:g}s."
                )
                if delay_seconds:
                    sleep(delay_seconds)
        raise RuntimeError(f"{operation_name} retry loop ended unexpectedly.")

    @staticmethod
    def _status_code_of(exc: Exception) -> int | None:
        """Find the upstream status code, wherever the client happened to put it.

        Relays frequently answer HTTP 200 with the real error inside the response body; in
        that case langchain_openai raises a bare exception carrying the payload dict, so
        there is no status_code attribute and the code has to be read from the payload.
        """
        code = getattr(exc, "status_code", None)
        if isinstance(code, int):
            return code
        response = getattr(exc, "response", None)
        response_code = getattr(response, "status_code", None)
        if isinstance(response_code, int):
            return response_code

        for argument in getattr(exc, "args", ()):
            if isinstance(argument, dict):
                payload_code = argument.get("code") or argument.get("status_code")
                if isinstance(payload_code, int):
                    return payload_code
                if isinstance(payload_code, str) and payload_code.isdigit():
                    return int(payload_code)
        return None

    @staticmethod
    def _upstream_message_of(exc: Exception) -> str:
        """Extract the human-readable upstream message from a payload or the exception."""
        for argument in getattr(exc, "args", ()):
            if isinstance(argument, dict):
                message = argument.get("message")
                if isinstance(message, str):
                    return message.lower()
        return str(exc).lower()

    @classmethod
    def _is_exhausted_quota(cls, exc: Exception) -> bool:
        """Distinguish an exhausted long-window quota from a short-window rate limit.

        A per-minute limit recovers inside a retry window; a daily quota with nothing left
        does not. Retrying the latter only spends the retry budget to arrive at the same
        failure with its cause buried, so it must fail immediately instead.
        """
        haystack = f"{cls._upstream_message_of(exc)} {exc}".lower()
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            haystack = f"{haystack} {body}".lower()

        if "per-day" in haystack or "per day" in haystack or "daily" in haystack:
            return True
        if "insufficient" in haystack and "credit" in haystack:
            return True
        if "purchase credits" in haystack or "add credits" in haystack:
            return True
        if "quota exceeded" in haystack or "quota exhausted" in haystack:
            return True
        # An explicit "nothing remaining" signal, whatever the window.
        return "'x-ratelimit-remaining': '0'" in haystack

    @classmethod
    def _transient_failure_kind(cls, exc: Exception) -> str | None:
        """Name the transient failure, or None when the error should not be retried."""
        # An empty body means the model produced nothing, which is indistinguishable from a
        # dropped response. Checked before status codes because it carries none.
        if isinstance(exc, EmptyJudgeResponseError):
            return "an empty response"

        status_code = cls._status_code_of(exc)
        if status_code == 429:
            # Quota exhaustion is a 429 that waiting cannot fix within a retry window.
            return None if cls._is_exhausted_quota(exc) else "HTTP 429"
        # 5xx from a relay is upstream congestion, not a malformed request.
        if status_code is not None and 500 <= status_code < 600:
            return f"HTTP {status_code}"
        if status_code is not None and 400 <= status_code < 500:
            return None

        if isinstance(exc, APITimeoutError):
            return "a timeout"
        if isinstance(exc, APIConnectionError):
            return "a connection error"

        message = cls._upstream_message_of(exc)
        if "rate limit" in message or "too many requests" in message:
            return None if cls._is_exhausted_quota(exc) else "HTTP 429"
        if "timed out" in message or "timeout" in message:
            return "a timeout"
        # Congestion wording from a relay that sent no usable status code. Matched on
        # explicit phrases only: keying on the exception type would retry unrelated
        # failures such as a malformed judge response.
        if any(
            phrase in message
            for phrase in (
                "temporarily overloaded",
                "overloaded",
                "service unavailable",
                "try again later",
                "capacity",
                "upstream error",
            )
        ):
            return "an upstream overload"
        return None

    def judge_answer(
        self,
        *,
        query: str,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        reference_answer: str | None = None,
        expected_answer_contains: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> RagLlmJudgeMetricBundle:
        """Judge one answer, with the same retry policy the dataset path uses.

        Public so callers such as calibration do not have to reach into the private
        implementation and thereby lose retry handling.
        """
        return self._run_with_rate_limit_retry(
            operation=lambda: self._run_llm_judge(
                query=query,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                expected_answer_contains=expected_answer_contains or [],
                reference_answer=reference_answer,
            ),
            operation_name="LLM judge",
            notes=notes if notes is not None else [],
        )

    def _generate_answer(
        self,
        *,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        context: str,
    ) -> tuple[str, RagTokenUsageBundle | None]:
        if self.answer_generator is not None:
            return self.answer_generator(query, retrieved_chunks), None

        llm = self._get_answer_llm()
        response = llm.invoke(
            [
                SystemMessage(content=build_system_prompt(context)),
                HumanMessage(content=query),
            ]
        )
        return self._normalize_content(response.content).strip(), self._extract_token_usage(response)

    def _run_llm_judge(
        self,
        *,
        query: str,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        expected_answer_contains: list[str],
        reference_answer: str | None,
    ) -> RagLlmJudgeMetricBundle:
        payload = {
            "query": query,
            "answer": answer,
            "retrieved_context": [
                {
                    "rank": index,
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.chunk_id,
                    "source_name": chunk.source_name,
                    "content": chunk.content,
                }
                for index, chunk in enumerate(retrieved_chunks, start=1)
            ],
            "expected_answer_contains": expected_answer_contains,
            "reference_answer": reference_answer,
        }

        if self.llm_judge_evaluator is not None:
            result = self.llm_judge_evaluator(payload)
            return RagLlmJudgeMetricBundle.model_validate(result)

        llm = self._get_judge_llm()
        response = llm.invoke(
            [
                SystemMessage(content=build_judge_system_prompt()),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ]
        )
        parsed = self._parse_llm_judge_response(self._normalize_content(response.content))
        return RagLlmJudgeMetricBundle.model_validate(parsed)

    def _can_run_llm_judge(self) -> bool:
        """Whether an *independent* judge is available.

        A configured API key is no longer sufficient: without a distinct judge model there
        is nothing to run that would not be self-evaluation.
        """
        if self.llm_judge_evaluator is not None:
            return True
        if not (self.settings and self.settings.openai_api_key):
            return False
        judge_model = getattr(self.settings, "rag_eval_llm_judge_model", None)
        if not judge_model:
            return False
        return self._normalize_model_name(judge_model) != self._normalize_model_name(
            getattr(self.settings, "openai_model", None)
        )

    def _get_answer_llm(self) -> ChatOpenAI:
        if self.answer_generator is not None:
            raise ServiceUnavailableError(
                code="ANSWER_GENERATOR_NOT_REQUIRED",
                message="A custom answer generator was provided; LLM initialization is not required.",
            )
        if self.settings is None:
            raise ServiceUnavailableError(
                code="EVAL_SETTINGS_REQUIRED",
                message="Settings are required for automatic answer generation.",
            )
        if self._answer_llm is None:
            if not self.settings.openai_api_key:
                raise ServiceUnavailableError(
                    code="OPENAI_API_KEY_MISSING",
                    message="OPENAI_API_KEY is required for automatic answer generation.",
                )
            self._answer_llm = ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url,
                temperature=0,
                timeout=getattr(self.settings, "rag_eval_answer_timeout_seconds", 60) or 60,
                # Retries are handled by _run_with_rate_limit_retry so the notes record them.
                max_retries=0,
            )
        return self._answer_llm

    def _get_judge_llm(self) -> ChatOpenAI:
        """Build the judge LLM, refusing to let the answer model grade its own work.

        There is deliberately no fallback to openai_model. On the frozen baseline that
        fallback produced judge groundedness 0.976-0.987 against a deterministic 0.53,
        with 11 of 15 cases at a flat 1.0 — a confidently wrong signal is worse than an
        absent one, so this fails instead (proces.md D5, §7.1).
        """
        if self.settings is None:
            raise ServiceUnavailableError(
                code="EVAL_SETTINGS_REQUIRED",
                message="Settings are required for LLM judge evaluation.",
            )
        if self._judge_llm is None:
            judge_base_url = (
                getattr(self.settings, "rag_eval_llm_judge_base_url", None)
                or self.settings.openai_base_url
            )
            explicit_judge_key = getattr(self.settings, "rag_eval_llm_judge_api_key", None)
            on_answer_endpoint = self._normalize_model_name(
                judge_base_url
            ) == self._normalize_model_name(self.settings.openai_base_url)
            # The shared key may only be reused while the judge talks to the same provider.
            # Reusing it against a different endpoint would send one provider's credential
            # to another — a failed request at best, the wrong account billed at worst.
            judge_api_key = explicit_judge_key or (
                self.settings.openai_api_key if on_answer_endpoint else None
            )
            if not judge_api_key:
                if not on_answer_endpoint:
                    raise ServiceUnavailableError(
                        code="RAG_EVAL_JUDGE_API_KEY_MISSING",
                        message=(
                            f"RAG_EVAL_LLM_JUDGE_BASE_URL is set to '{judge_base_url}', which "
                            "differs from OPENAI_BASE_URL, so RAG_EVAL_LLM_JUDGE_API_KEY must "
                            "be set for that provider. The answer provider's key is not "
                            "reused across endpoints."
                        ),
                    )
                raise ServiceUnavailableError(
                    code="RAG_EVAL_JUDGE_API_KEY_MISSING",
                    message=(
                        "An API key is required for LLM judge evaluation. Set "
                        "RAG_EVAL_LLM_JUDGE_API_KEY, or OPENAI_API_KEY to reuse the answer "
                        "provider."
                    ),
                )
            model_name = self.settings.rag_eval_llm_judge_model
            if not model_name:
                raise ServiceUnavailableError(
                    code="RAG_EVAL_JUDGE_MODEL_REQUIRED",
                    message=(
                        "RAG_EVAL_LLM_JUDGE_MODEL must be set to a model different from "
                        "OPENAI_MODEL. Without it the answer model would grade itself."
                    ),
                )
            same_model = self._normalize_model_name(model_name) == self._normalize_model_name(
                self.settings.openai_model
            )
            same_provider = self._normalize_model_name(judge_base_url) == self._normalize_model_name(
                self.settings.openai_base_url
            )
            # Same name on a different provider is a different deployment, so only the
            # same-name-and-same-endpoint combination is self-evaluation.
            if same_model and same_provider:
                raise ServiceUnavailableError(
                    code="RAG_EVAL_JUDGE_MODEL_NOT_INDEPENDENT",
                    message=(
                        f"RAG_EVAL_LLM_JUDGE_MODEL '{model_name}' matches OPENAI_MODEL on the "
                        "same endpoint; the judge must be a different model, or the same model "
                        "on a different provider via RAG_EVAL_LLM_JUDGE_BASE_URL."
                    ),
                )
            self._judge_llm = ChatOpenAI(
                model=model_name,
                api_key=judge_api_key,
                base_url=judge_base_url,
                temperature=0,
                timeout=getattr(self.settings, "rag_eval_judge_timeout_seconds", 300) or 300,
                max_retries=0,
            )
        return self._judge_llm

    @staticmethod
    def _normalize_model_name(value: str | None) -> str:
        return str(value or "").strip().lower()

    def _build_judge_provenance(self, *, evaluated_at: str) -> RagJudgeProvenance:
        """Record who answered, who judged, and under which rubric."""
        answer_model = getattr(self.settings, "openai_model", None) if self.settings else None

        answer_base_url = getattr(self.settings, "openai_base_url", None) if self.settings else None

        if self.llm_judge_evaluator is not None:
            # An injected evaluator is the caller's own; independence is not observable here.
            return RagJudgeProvenance(
                answer_model=answer_model,
                judge_model="custom-evaluator",
                answer_base_url=answer_base_url,
                judge_prompt_version=None,
                models_are_independent=None,
                evaluated_at=evaluated_at,
            )

        judge_model = (
            getattr(self.settings, "rag_eval_llm_judge_model", None) if self.settings else None
        )
        judge_base_url = (
            getattr(self.settings, "rag_eval_llm_judge_base_url", None) if self.settings else None
        ) or answer_base_url

        independent = None
        if judge_model and answer_model:
            independent = self._normalize_model_name(judge_model) != self._normalize_model_name(
                answer_model
            )
        providers_independent = None
        if judge_base_url and answer_base_url:
            providers_independent = self._normalize_model_name(
                judge_base_url
            ) != self._normalize_model_name(answer_base_url)

        return RagJudgeProvenance(
            answer_model=answer_model,
            judge_model=judge_model,
            answer_base_url=answer_base_url,
            judge_base_url=judge_base_url,
            providers_are_independent=providers_independent,
            judge_prompt_version=JUDGE_PROMPT_VERSION,
            models_are_independent=independent,
            evaluated_at=evaluated_at,
        )

    def _build_context(self, retrieved_chunks: list[RetrievedChunk]) -> str:
        """Assemble the answer context using the same path as production chat.

        Sharing build_answer_context keeps the evaluated context identical to the served
        one; a separate implementation here is how the eval path silently drifts from the
        user path (proces.md D8).
        """
        max_chars = (
            self.settings.rag_max_context_chars if self.settings is not None else 8000
        )
        max_chunks = getattr(self.settings, "rag_context_max_chunks", None)
        return build_answer_context(
            retrieved_chunks,
            max_chars=max_chars,
            max_chunks=max_chunks,
        ).context

    def _normalize_content(self, content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content)

    def _extract_token_usage(self, response) -> RagTokenUsageBundle | None:
        response_metadata = getattr(response, "response_metadata", {}) or {}
        token_usage = response_metadata.get("token_usage")
        if not token_usage:
            usage_metadata = getattr(response, "usage_metadata", None)
            token_usage = dict(usage_metadata) if usage_metadata else None
        if not token_usage:
            return None

        prompt_tokens = token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)) or 0
        completion_tokens = token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)) or 0
        total_tokens = token_usage.get("total_tokens", 0) or 0
        if not total_tokens:
            total_tokens = int(prompt_tokens) + int(completion_tokens)

        return RagTokenUsageBundle(
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            total_tokens=int(total_tokens),
        )

    def _normalize_source_identifier(self, value: str) -> str:
        return value.replace("\\", "/").strip().lower()

    def _chunk_is_from_expected_source(
        self,
        chunk: RetrievedChunk,
        expected_sources: list[str],
    ) -> bool:
        """Whether this chunk's *source* is one of the expected ones.

        Deliberately narrower than ``_source_identifiers``: that set also contains
        document_id and chunk_id, and the bidirectional substring rule then lets a short id
        match almost any filename (a document_id of "d" matches "a.pdf"). Harmless for
        source_match, which only needs one hit across all chunks, but fatal for precision,
        which decides per chunk — every chunk would look correct.
        """
        candidates = {
            self._normalize_source_identifier(value)
            for value in (chunk.source_name, Path(chunk.source_path).name if chunk.source_path else "")
            if value
        }
        if not candidates:
            return False
        for expected in expected_sources:
            normalized = self._normalize_source_identifier(expected)
            if not normalized:
                continue
            for candidate in candidates:
                # Path prefixes and upload prefixes are tolerated, but only against a name.
                if normalized == candidate or normalized in candidate or candidate in normalized:
                    return True
        return False

    def _source_identifiers(self, chunk: RetrievedChunk) -> set[str]:
        values = {
            chunk.document_id,
            chunk.chunk_id,
            chunk.source_name,
            chunk.source_path,
            Path(chunk.source_path).name if chunk.source_path else "",
        }
        return {self._normalize_source_identifier(value) for value in values if value}

    def _average(self, values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    def _percentile(self, values: list[float], percentile_value: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, ceil((percentile_value / 100) * len(ordered)) - 1))
        return round(ordered[index], 3)

    def _build_answer_metrics(
        self,
        *,
        query: str,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        expected_answer_contains: list[str],
        reference_answer: str | None,
        required_facts: list[RagRequiredFact] | None = None,
        forbidden_claims: list[RagForbiddenClaim] | None = None,
    ) -> RagAnswerMetricBundle:
        normalized_answer = normalize_search_text(answer)
        query_terms = extract_search_terms(query)
        query_term_coverage = 0.0
        if query_terms:
            matched_query_terms = sum(1 for term in query_terms if term in normalized_answer)
            query_term_coverage = matched_query_terms / len(query_terms)

        expected_term_recall = None
        if expected_answer_contains:
            normalized_expected_terms = [normalize_search_text(item) for item in expected_answer_contains]
            matched_expected_terms = sum(1 for item in normalized_expected_terms if item and item in normalized_answer)
            expected_term_recall = matched_expected_terms / len(normalized_expected_terms)

        groundedness_score, grounded_sentence_ratio, unsupported_statements = self._score_groundedness(
            answer=answer,
            retrieved_chunks=retrieved_chunks,
        )

        reference_similarity = None
        if reference_answer:
            reference_similarity = self._compute_reference_similarity(
                answer=answer,
                reference_answer=reference_answer,
            )

        weighted_values: list[tuple[float, float]] = [
            (groundedness_score, 0.45),
            (grounded_sentence_ratio, 0.2),
            (query_term_coverage, 0.1),
        ]
        if expected_term_recall is not None:
            weighted_values.append((expected_term_recall, 0.15))
        if reference_similarity is not None:
            weighted_values.append((reference_similarity, 0.1))

        weight_sum = sum(weight for _, weight in weighted_values) or 1.0
        overall_answer_score = sum(value * weight for value, weight in weighted_values) / weight_sum
        sentence_count = max(len(self._split_answer_sentences(answer)), 1)

        # Independent of every term-overlap figure above: anchor-based, so an answer cannot
        # earn completeness by echoing the question's wording (§5.4).
        fact_result = score_fact_completeness(
            required_facts=required_facts or [],
            answer=answer,
        )
        # The precision direction, on the same independent mechanism. Kept beside the
        # term-based groundedness above rather than replacing it: the gap between the two is
        # itself the §5.4(3) coupling diagnostic.
        claim_result = score_claim_correctness(
            forbidden_claims=forbidden_claims or [],
            answer=answer,
        )

        return RagAnswerMetricBundle(
            answer_present=bool(answer.strip()),
            fact_completeness=fact_result.completeness,
            missing_fact_ids=fact_result.missing_fact_ids,
            fact_coverage=[item.to_dict() for item in fact_result.facts],
            claim_correctness=claim_result.correctness,
            violated_claim_ids=claim_result.violated_claim_ids,
            claim_violations=[item.to_dict() for item in claim_result.claims],
            expected_term_recall=round(expected_term_recall, 6) if expected_term_recall is not None else None,
            query_term_coverage=round(query_term_coverage, 6),
            groundedness_score=round(groundedness_score, 6),
            grounded_sentence_ratio=round(grounded_sentence_ratio, 6),
            reference_similarity=round(reference_similarity, 6) if reference_similarity is not None else None,
            unsupported_statement_count=len(unsupported_statements),
            evaluated_sentence_count=sentence_count,
            overall_answer_score=round(overall_answer_score, 6),
            unsupported_statements=unsupported_statements[:5],
        )

    def _score_groundedness(
        self,
        *,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[float, float, list[str]]:
        sentences = self._split_answer_sentences(answer)
        if not sentences:
            return 0.0, 0.0, []
        if not retrieved_chunks:
            return 0.0, 0.0, sentences[:5]

        threshold = float(
            getattr(
                self.settings,
                "rag_eval_groundedness_threshold",
                DEFAULT_GROUNDEDNESS_THRESHOLD,
            )
            if self.settings is not None
            else DEFAULT_GROUNDEDNESS_THRESHOLD
        )
        support_scores: list[float] = []
        unsupported_statements: list[str] = []

        for sentence in sentences:
            sentence_support = max(
                compute_keyword_score(
                    sentence,
                    content=chunk.content,
                    source_name=chunk.source_name,
                )
                for chunk in retrieved_chunks
            )
            support_scores.append(sentence_support)
            if sentence_support < threshold:
                unsupported_statements.append(sentence)

        groundedness_score = sum(support_scores) / len(support_scores)
        grounded_sentence_ratio = sum(
            1 for score in support_scores if score >= threshold
        ) / len(support_scores)
        return groundedness_score, grounded_sentence_ratio, unsupported_statements

    def _split_answer_sentences(self, answer: str) -> list[str]:
        """Split into sentences, discarding fragments that are only markdown markers.

        A line of `**` or `---` was previously counted as a sentence, became an "unsupported
        statement", and inflated the denominator of grounded_sentence_ratio — a 2-fragment
        answer where one fragment was `**` scored 0.5 on formatting alone.
        """
        sentences: list[str] = []
        for sentence in _SENTENCE_SPLIT_PATTERN.split(answer):
            if not sentence:
                continue
            stripped = sentence.strip()
            if not stripped:
                continue
            # Marker-only fragments carry no claim to be grounded. A sentence that merely
            # starts with a marker is kept.
            if not _MARKDOWN_ONLY_PATTERN.sub("", stripped):
                continue
            sentences.append(stripped)
        return sentences

    def _compute_reference_similarity(self, *, answer: str, reference_answer: str) -> float:
        answer_terms = set(extract_search_terms(answer))
        reference_terms = set(extract_search_terms(reference_answer))
        if not answer_terms or not reference_terms:
            return 0.0

        overlap = len(answer_terms & reference_terms)
        precision = overlap / len(answer_terms)
        recall = overlap / len(reference_terms)
        if precision + recall == 0:
            return 0.0
        return (2 * precision * recall) / (precision + recall)

    def _parse_llm_judge_response(self, raw_content: str) -> dict[str, Any]:
        content = raw_content.strip()
        if not content:
            raise EmptyJudgeResponseError(
                "LLM judge returned an empty response (no content produced)."
            )

        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Brace-matched scan rather than a greedy regex: the response may contain an array
        # or prose before the object, and a greedy match would swallow trailing commentary.
        for candidate in self._iter_json_object_candidates(content):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

        # The raw text is included because a message that only says "not valid JSON" leaves
        # the next occurrence undiagnosable; truncated so a log line stays readable.
        excerpt = content if len(content) <= 800 else f"{content[:800]}... [truncated]"
        raise ValueError(f"LLM judge did not return valid JSON. Raw response: {excerpt}")

    @staticmethod
    def _iter_json_object_candidates(content: str):
        """Yield brace-balanced substrings, longest first, ignoring braces inside strings."""
        starts = [index for index, char in enumerate(content) if char == "{"]
        for start in starts:
            depth = 0
            in_string = False
            escaped = False
            for index in range(start, len(content)):
                char = content[index]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    continue
                if char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        yield content[start : index + 1]
                        break

    def _resolve_optional_override(
        self,
        override_value: bool | None,
        case_value: bool | None,
        dataset_value: bool | None,
    ) -> bool | None:
        if override_value is not None:
            return override_value
        if case_value is not None:
            return case_value
        return dataset_value
