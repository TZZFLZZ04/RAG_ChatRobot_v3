from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class RagEvidenceLabel(BaseModel):
    """A stable, chunk-independent evidence span used as retrieval ground truth.

    Page numbers are 1-based here because they are transcribed by humans from the
    rendered document. Loader metadata is 0-based, so conversion happens in
    ``app.rag.evidence.evidence_page_indices`` rather than at annotation time.
    """

    evidence_id: str = Field(min_length=1)
    document_key: str | None = None
    source_name: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section: str | None = None
    text: str = Field(min_length=1)
    text_sha256: str | None = None
    relevance_grade: int = Field(ge=1, le=2)
    # Spans sharing a group are interchangeable: covering any one of them satisfies the
    # group. Groups themselves are conjunctive. None means this span stands alone, which
    # keeps datasets written before grouping scoring identically (§5.5).
    alternative_group: str | None = None

    @model_validator(mode="after")
    def validate_page_range(self) -> "RagEvidenceLabel":
        if self.page_end < self.page_start:
            raise ValueError(
                f"Evidence '{self.evidence_id}' has page_end {self.page_end} before page_start {self.page_start}."
            )
        return self


class RagRequiredFact(BaseModel):
    """A fact the answer must state, detectable without reusing retrieval scoring.

    ``anchors`` are short phrases chosen by the annotator that survive paraphrase. They are
    conjunctive: together they are what this fact asserts. ``alternatives`` maps an anchor to
    accepted synonyms, so a legitimate rewording is not punished while the decision stays
    explicit rather than fuzzy.

    Term-bag overlap is deliberately not used: it would let an answer earn credit by echoing
    the question's wording, and it would share a scorer with retrieval (§5.4).
    """

    fact_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    anchors: list[str] = Field(min_length=1)
    alternatives: dict[str, list[str]] = Field(default_factory=dict)
    weight: float = Field(default=1.0, gt=0)
    # Ties the fact back to the evidence that supports it, so a miss can be traced to
    # whether the evidence was even retrieved.
    evidence_ids: list[str] = Field(default_factory=list)


class RagForbiddenClaim(BaseModel):
    """A specific falsehood the evidence rules out, which the answer must not assert.

    The complement of ``RagRequiredFact``: that one measures whether the answer said what it
    had to, this one whether it also said something false. Both directions are needed because
    an answer can be complete and wrong at the same time.

    ``anchors`` are conjunctive *phrases*, not words. Phrase-level conjunction is what keeps a
    correct answer from tripping the claim by coincidence — the falsehood "10 种期刊" must not
    fire on a correct answer reading "15 种期刊，满分是 10 分", which shares both "10" and
    "期刊" with it.
    """

    claim_id: str = Field(min_length=1)
    # States why it is false, so a reviewer can check the annotation against the evidence
    # instead of trusting the anchors.
    description: str = Field(min_length=1)
    anchors: list[str] = Field(min_length=1)
    alternatives: dict[str, list[str]] = Field(default_factory=dict)
    weight: float = Field(default=1.0, gt=0)
    # The evidence that contradicts this claim. Present for traceability: a violation should
    # be checkable against the span that rules it out.
    contradicted_by: list[str] = Field(default_factory=list)


class RagEvaluationCase(BaseModel):
    case_id: str
    query: str = Field(min_length=1, max_length=4000)
    collection_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_hybrid_search: bool | None = None
    use_rerank: bool | None = None
    relevant_evidence: list[RagEvidenceLabel] = Field(default_factory=list)
    required_facts: list[RagRequiredFact] = Field(default_factory=list)
    forbidden_claims: list[RagForbiddenClaim] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_document_ids: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    candidate_answer: str | None = None
    expected_answer_contains: list[str] = Field(default_factory=list)
    answerable: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_relevance_targets(self) -> "RagEvaluationCase":
        if (
            not self.relevant_evidence
            and not self.relevant_chunk_ids
            and not self.relevant_document_ids
            and not self.expected_sources
            and self.answerable
        ):
            raise ValueError(
                "Each answerable evaluation case must define relevant_evidence, relevant_chunk_ids, "
                "relevant_document_ids, or expected_sources."
            )
        return self

    @model_validator(mode="after")
    def validate_evidence_ids_are_unique(self) -> "RagEvaluationCase":
        seen: set[str] = set()
        for label in self.relevant_evidence:
            if label.evidence_id in seen:
                raise ValueError(
                    f"Case '{self.case_id}' repeats evidence_id '{label.evidence_id}'."
                )
            seen.add(label.evidence_id)
        return self

    @model_validator(mode="after")
    def validate_claim_ids_are_unique(self) -> "RagEvaluationCase":
        seen: set[str] = set()
        for claim in self.forbidden_claims:
            if claim.claim_id in seen:
                raise ValueError(
                    f"Case '{self.case_id}' repeats claim_id '{claim.claim_id}'."
                )
            seen.add(claim.claim_id)
        return self


class RagEvaluationDataset(BaseModel):
    dataset_name: str
    description: str | None = None
    # Identifies which label set a report was scored against. Without it on the model,
    # pydantic dropped the field the dataset file already carried, so every report read back
    # `dataset_version: None` and no reader could tell which labels produced the numbers.
    dataset_version: str | None = None
    default_collection_id: str | None = None
    # None means "use the deployed rag_top_k". A hardcoded value here silently overrides
    # the running configuration, so the report would describe a setup nobody serves.
    default_top_k: int | None = Field(default=None, ge=1, le=50)
    default_use_hybrid_search: bool | None = None
    default_use_rerank: bool | None = None
    cases: list[RagEvaluationCase] = Field(default_factory=list)


class RagEvaluationDatasetSummary(BaseModel):
    dataset_path: str
    dataset_name: str
    description: str | None = None
    case_count: int
    updated_at: str


class RagRetrievedItem(BaseModel):
    rank: int
    document_id: str
    chunk_id: str
    source_name: str
    source_path: str | None = None
    score: float | None = None
    retrieval_channels: list[str] = Field(default_factory=list)
    page: int | None = None
    content: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagMetricBundle(BaseModel):
    precision_at_k: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr_at_k: float
    average_precision_at_k: float
    ndcg_at_k: float
    relevant_retrieved_count: int
    relevant_total_count: int


class RagEvidenceMatchRecord(BaseModel):
    evidence_id: str
    matched: bool
    effective_grade: int
    labeled_grade: int
    coverage_ratio: float
    first_matched_rank: int | None = None
    matched_chunk_ids: list[str] = Field(default_factory=list)
    document_match_basis: str
    page_verified: bool
    rejection_reason: str | None = None


class RagEvidenceMetricBundle(BaseModel):
    evidence_recall_at_k: float
    evidence_precision_at_k: float
    evidence_mrr_at_k: float
    evidence_ndcg_at_k: float
    # None when the case has no grade-2 span: sufficiency then has no denominator and
    # must read "unmeasurable" rather than a misleading 0.0 or 1.0.
    retrieval_sufficiency: float | None = None
    matched_evidence_count: int
    sufficient_evidence_count: int
    # None for reports written before this field existed, not 0. Zero would assert the case
    # needed no evidence, which is a claim about the labels rather than about the report; the
    # sufficiency denominator was simply not recorded then. Without a default, every report
    # predating phase 6 fails validation — and `list_reports` skips unparseable files with
    # only a log warning, so those runs silently disappear from the panel instead of erroring.
    necessary_evidence_count: int | None = None
    total_evidence_count: int
    # Sufficiency is decided per group (OR within, AND across), so the group counts are
    # reported alongside it to make a shortfall traceable to which group was missed.
    required_group_count: int = 0
    satisfied_group_count: int = 0
    unsatisfied_groups: list[str] = Field(default_factory=list)
    matches: list[RagEvidenceMatchRecord] = Field(default_factory=list)


class RagJudgeProvenance(BaseModel):
    """Which models produced the answers and the judgements, and under which rubric.

    Without this a report cannot be checked for self-evaluation after the fact, and a
    rubric change is indistinguishable from a quality change.
    """

    answer_model: str | None = None
    judge_model: str | None = None
    # Endpoints are recorded because the same model name on two providers is two different
    # deployments, and because billing follows the endpoint.
    answer_base_url: str | None = None
    judge_base_url: str | None = None
    providers_are_independent: bool | None = None
    judge_prompt_version: str | None = None
    # True/False when both model names are known; None for an injected evaluator, whose
    # independence cannot be verified from here.
    models_are_independent: bool | None = None
    evaluated_at: str | None = None


class RagEvidenceMetricSummary(BaseModel):
    case_count: int
    evidence_recall_at_k: float
    evidence_precision_at_k: float
    evidence_mrr_at_k: float
    evidence_ndcg_at_k: float
    retrieval_sufficiency: float | None = None
    # How many cases contributed to the sufficiency average; cases without grade-2
    # evidence are excluded rather than counted as failures.
    sufficiency_case_count: int = 0


class RagAnswerMetricBundle(BaseModel):
    answer_present: bool
    # None when the case declares no required_facts: unmeasurable, not zero. Reporting 0.0
    # would read as "the answer stated none of the required facts".
    fact_completeness: float | None = None
    missing_fact_ids: list[str] = Field(default_factory=list)
    fact_coverage: list[dict[str, Any]] = Field(default_factory=list)
    # None when the case names no forbidden claims: nothing was checked, so neither 1.0 nor
    # 0.0 would be true. Complements fact_completeness — an answer can state every required
    # fact and assert a falsehood beside it.
    claim_correctness: float | None = None
    violated_claim_ids: list[str] = Field(default_factory=list)
    claim_violations: list[dict[str, Any]] = Field(default_factory=list)
    expected_term_recall: float | None = None
    query_term_coverage: float
    groundedness_score: float
    grounded_sentence_ratio: float
    reference_similarity: float | None = None
    unsupported_statement_count: int
    evaluated_sentence_count: int
    overall_answer_score: float
    unsupported_statements: list[str] = Field(default_factory=list)


class RagAbstentionMetricBundle(BaseModel):
    """Whether the system declined exactly when it should have.

    Outcomes stay separate instead of collapsing into one accuracy figure: over-refusal and
    hallucinated-answer have opposite remedies, so a single number would hide which way the
    system is failing.
    """

    outcome: str
    refused: bool
    answerable: bool
    # None when no answer was produced: a generation failure is not a decision to decline.
    score: float | None = None


class RagAbstentionMetricSummary(BaseModel):
    case_count: int
    abstention_accuracy: float | None = None
    scored_case_count: int = 0
    answered: int = 0
    correct_refusal: int = 0
    over_refusal: int = 0
    hallucinated_answer: int = 0
    no_answer: int = 0


class RagSourceMetricBundle(BaseModel):
    source_match: float
    source_hit_rate: float
    matched_sources: list[str] = Field(default_factory=list)
    expected_source_count: int
    # source_match saturates at 1.0 once the expected source is present anywhere in Top-K.
    # Precision is the side that can actually fall when distractors are retrieved; None when
    # nothing was retrieved, since 0.0 would claim every returned chunk was wrong.
    source_precision: float | None = None
    wrong_source_rate: float | None = None
    wrong_source_count: int = 0
    # Carried explicitly so the summary can pool by chunk without back-deriving the count
    # from a rounded precision, which would lose the count entirely when precision is None.
    retrieved_chunk_count: int = 0
    wrong_sources: list[str] = Field(default_factory=list)


class RagLatencyMetricBundle(BaseModel):
    """Per-case timings, with the offline and user-facing costs kept apart (§8.1).

    ``total_ms`` includes ``llm_judge_ms``, so it is the cost of *evaluating* a case, not the
    cost of answering it. The judge never runs in a user request. The name is kept for
    backward compatibility — every stored report carries it, including the frozen phase-2
    baseline — but it must not be presented as product latency, which is what
    ``answer_total_ms`` is for.
    """

    retrieval_ms: float
    query_embedding_ms: float | None = None
    dense_search_ms: float | None = None
    keyword_search_ms: float | None = None
    fusion_ms: float | None = None
    rerank_ms: float | None = None
    context_build_ms: float | None = None
    answer_generation_ms: float | None = None
    llm_judge_ms: float | None = None
    # retrieval + context_build + answer_generation, judge excluded. The closest analogue of
    # answering cost this pipeline can measure. None when no answer was produced, since there
    # is then no answering cost — reporting the retrieval time alone would misattribute it.
    answer_total_ms: float | None = None
    # Evaluation total, judge included. See the class docstring.
    total_ms: float
    # Structurally unmeasurable on this path, not merely absent (§8.5 route B): evaluation
    # calls retrieval_service.retrieve and a one-shot llm.invoke directly, bypassing
    # ChatService, so there is no stream to time a first token against and no request whose
    # end-to-end duration means anything. Carried as an explicit None with a reason rather
    # than omitted, because an absent field reads as "fine" — the D1 mistake. Real figures
    # come from the Prometheus histograms in app/core/metrics.py.
    user_total_ms: float | None = None
    time_to_first_token_ms: float | None = None
    unmeasurable_latency: dict[str, str] = Field(default_factory=dict)


class RagTokenUsageBundle(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RagLlmJudgeMetricBundle(BaseModel):
    overall_score: float
    groundedness_score: float
    relevance_score: float
    completeness_score: float
    factual_consistency_score: float
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    rationale: str = ""


class RagEvaluationCaseResult(BaseModel):
    case_id: str
    query: str
    collection_id: str
    top_k: int
    relevant_evidence_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_document_ids: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    retrieved: list[RagRetrievedItem] = Field(default_factory=list)
    primary_label_level: str
    primary_metrics: RagMetricBundle | None = None
    evidence_metrics: RagEvidenceMetricBundle | None = None
    chunk_metrics: RagMetricBundle | None = None
    document_metrics: RagMetricBundle | None = None
    source_metrics: RagSourceMetricBundle | None = None
    answer_source: str | None = None
    answer: str | None = None
    answer_metrics: RagAnswerMetricBundle | None = None
    abstention_metrics: RagAbstentionMetricBundle | None = None
    llm_judge_metrics: RagLlmJudgeMetricBundle | None = None
    latency_metrics: RagLatencyMetricBundle | None = None
    token_usage: RagTokenUsageBundle | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def upgrade_legacy_source_only_metrics(self) -> "RagEvaluationCaseResult":
        """Repair reports written before the primary-metric semantics were fixed.

        Evidence and chunk/document labels carry their own primary metrics, so only
        label-less reports are downgraded here.
        """
        if self.relevant_evidence_ids or self.relevant_chunk_ids or self.relevant_document_ids:
            return self
        if self.expected_sources:
            self.primary_label_level = "source-only"
        else:
            self.primary_label_level = "unavailable"
        self.primary_metrics = None
        return self


class RagMetricSummary(BaseModel):
    case_count: int
    precision_at_k: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr_at_k: float
    average_precision_at_k: float
    ndcg_at_k: float


class RagAnswerMetricSummary(BaseModel):
    case_count: int
    overall_answer_score: float
    # Averaged only over cases that declare required_facts; unlabelled cases are excluded
    # rather than counted as zero.
    fact_completeness: float | None = None
    fact_completeness_case_count: int = 0
    # Which facts go unstated most often, so a systemic gap is visible at a glance.
    most_missed_fact_ids: list[str] = Field(default_factory=list)
    # Averaged only over cases that name forbidden claims, for the same reason.
    claim_correctness: float | None = None
    claim_correctness_case_count: int = 0
    violated_claim_ids: list[str] = Field(default_factory=list)
    expected_term_recall: float | None = None
    query_term_coverage: float
    groundedness_score: float
    grounded_sentence_ratio: float
    # groundedness_score is term-overlap driven; claim_correctness is evidence-anchored. Their
    # gap is the §5.4(3) diagnostic for how much the term-based figure is measuring shared
    # vocabulary rather than factual support. None when claim_correctness is unmeasurable.
    groundedness_minus_claim_correctness: float | None = None
    reference_similarity: float | None = None
    unsupported_statement_count: float


class RagSourceMetricSummary(BaseModel):
    case_count: int
    source_match: float
    source_hit_rate: float
    # Pooled over chunks rather than averaged over cases: the question "what share of what
    # came back was from a wrong source" is about chunks, and a per-case average would weight
    # a case returning 2 chunks the same as one returning 20.
    source_precision: float | None = None
    wrong_source_rate: float | None = None
    wrong_source_count: int = 0
    retrieved_chunk_count: int = 0
    wrong_sources: list[str] = Field(default_factory=list)


class RagLatencyMetricSummary(BaseModel):
    case_count: int
    avg_retrieval_ms: float
    p50_retrieval_ms: float
    p95_retrieval_ms: float
    max_retrieval_ms: float
    avg_query_embedding_ms: float | None = None
    p50_query_embedding_ms: float | None = None
    p95_query_embedding_ms: float | None = None
    max_query_embedding_ms: float | None = None
    avg_dense_search_ms: float | None = None
    p50_dense_search_ms: float | None = None
    p95_dense_search_ms: float | None = None
    max_dense_search_ms: float | None = None
    avg_keyword_search_ms: float | None = None
    p50_keyword_search_ms: float | None = None
    p95_keyword_search_ms: float | None = None
    max_keyword_search_ms: float | None = None
    avg_fusion_ms: float | None = None
    p50_fusion_ms: float | None = None
    p95_fusion_ms: float | None = None
    max_fusion_ms: float | None = None
    avg_rerank_ms: float | None = None
    p50_rerank_ms: float | None = None
    p95_rerank_ms: float | None = None
    max_rerank_ms: float | None = None
    avg_context_build_ms: float | None = None
    p50_context_build_ms: float | None = None
    p95_context_build_ms: float | None = None
    max_context_build_ms: float | None = None
    avg_answer_generation_ms: float | None = None
    p50_answer_generation_ms: float | None = None
    p95_answer_generation_ms: float | None = None
    max_answer_generation_ms: float | None = None
    avg_llm_judge_ms: float | None = None
    p50_llm_judge_ms: float | None = None
    p95_llm_judge_ms: float | None = None
    max_llm_judge_ms: float | None = None
    # Judge excluded — the figure to quote when discussing answering cost. Kept beside the
    # judge-inclusive totals below so a reader can see both rather than infer one from the
    # other; §8.1 forbids presenting the judge-inclusive number as product latency.
    avg_answer_total_ms: float | None = None
    p50_answer_total_ms: float | None = None
    p95_answer_total_ms: float | None = None
    max_answer_total_ms: float | None = None
    # Judge included: evaluation cost, not answering cost.
    avg_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    max_total_ms: float
    unmeasurable_latency: dict[str, str] = Field(default_factory=dict)


class RagTokenUsageSummary(BaseModel):
    case_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float


class RagLlmJudgeMetricSummary(BaseModel):
    case_count: int
    overall_score: float
    groundedness_score: float
    relevance_score: float
    completeness_score: float
    factual_consistency_score: float


class RagRunConfigSnapshot(BaseModel):
    """What the run was configured with, recorded so two reports can be compared at all.

    Without this a report cannot describe itself: the release gate could not tell a genuine
    quality regression from a run that simply used a different embedding model, backend or
    chunk size, and would have to treat every comparison as unsafe. Field names match
    ``scripts/freeze_rag_baseline.py``'s snapshot so a report and a frozen baseline line up
    key for key.

    Every field is optional because a value that was not recorded must stay absent rather than
    default to something plausible — a fabricated value would invent agreement with the
    baseline and silently defeat the comparability check.
    """

    measurement_mode: str | None = None
    embedding_identity: dict[str, Any] | None = None
    endpoint_sha256: str | None = None
    dataset_sha256: str | None = None
    answer_mode: str | None = None
    judge_mode: str | None = None
    judge_model: str | None = None
    vector_backend: str | None = None
    embedding_model: str | None = None
    answer_model: str | None = None
    milvus_collection: str | None = None
    application_collection_id: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    hybrid_search: bool | None = None
    rerank: bool | None = None
    max_context_chars: int | None = None
    context_max_chunks: int | None = None


class RagEvaluationSummary(BaseModel):
    dataset_name: str
    # Which label set produced these numbers. Comparing two reports is meaningless without
    # it: a metric can move because the labels changed rather than because retrieval did,
    # which is exactly the v1->v2 and v2->v3 confound the phase records had to untangle.
    dataset_version: str | None = None
    total_cases: int
    top_k: int
    # An optional label so a run can be identified by what was being tried (§9.6).
    experiment_label: str | None = None
    run_config: RagRunConfigSnapshot | None = None
    primary_label_level: str = "unavailable"
    primary_metrics: RagMetricSummary | None = None
    evidence_metrics: RagEvidenceMetricSummary | None = None
    chunk_metrics: RagMetricSummary | None = None
    document_metrics: RagMetricSummary | None = None
    source_metrics: RagSourceMetricSummary | None = None
    answer_metrics: RagAnswerMetricSummary | None = None
    abstention_metrics: RagAbstentionMetricSummary | None = None
    llm_judge_metrics: RagLlmJudgeMetricSummary | None = None
    judge_provenance: RagJudgeProvenance | None = None
    latency_metrics: RagLatencyMetricSummary | None = None
    token_usage: RagTokenUsageSummary | None = None

    @model_validator(mode="after")
    def preserve_legacy_measurable_summary(self) -> "RagEvaluationSummary":
        if self.primary_metrics is not None and "primary_label_level" not in self.model_fields_set:
            self.primary_label_level = "legacy"
        return self


class RagEvaluationReport(BaseModel):
    dataset_name: str
    description: str | None = None
    evaluated_at: str
    summary: RagEvaluationSummary
    case_results: list[RagEvaluationCaseResult] = Field(default_factory=list)

    @model_validator(mode="after")
    def upgrade_legacy_primary_summary(self) -> "RagEvaluationReport":
        if not self.case_results:
            return self
        label_levels = {item.primary_label_level for item in self.case_results}
        if len(label_levels) == 1:
            self.summary.primary_label_level = next(iter(label_levels))
        else:
            self.summary.primary_label_level = "mixed"
        if not any(item.primary_metrics is not None for item in self.case_results):
            self.summary.primary_metrics = None
        return self


class RagEvaluationRunRequest(BaseModel):
    dataset_path: str = Field(min_length=1)
    collection_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_hybrid_search: bool | None = None
    use_rerank: bool | None = None
    answer_mode: str = "auto"
    llm_judge_mode: str = "off"
    persist: bool = True


class RagEvaluationStoredReport(BaseModel):
    task_id: str | None = None
    code_commit: str | None = None
    workspace_fingerprint: str | None = None
    report_id: str
    report_filename: str
    dataset_path: str
    created_at: str
    answer_mode: str
    llm_judge_mode: str
    report: RagEvaluationReport


class RagEvaluationTaskStatus(BaseModel):
    task_id: str
    status: str
    completed_cases: int = 0
    total_cases: int = 0
    report_id: str | None = None
    stored_report: RagEvaluationStoredReport | None = None
    error: str | None = None


class RagEvaluationStoredReportSummary(BaseModel):
    report_id: str
    report_filename: str
    dataset_path: str
    created_at: str
    answer_mode: str
    llm_judge_mode: str
    dataset_name: str
    evaluated_at: str
    summary: RagEvaluationSummary
