"""Run judge calibration and report whether the judge may be used for gating.

Scores every baseline answer and its planted degraded variant with the configured judge,
then applies the four §7.3 criteria together: score spread, single-value dominance, the
planted-degradation ordering, and — when human scores are present — agreement and rank
correlation.

Exits non-zero when the judge fails, so this can gate a pipeline. A judge that saturates at
one value passes an agreement check while carrying no information, which is why passing
requires all criteria rather than most.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import deps  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.rag.judge_calibration import (  # noqa: E402
    DEGRADATION_KINDS,
    build_verdict,
    randomized_pair_order,
    run_planted_checks,
)
from app.rag.judge_rubric import JUDGE_PROMPT_VERSION  # noqa: E402


def describe_quota_exhaustion(exc: Exception) -> str | None:
    """Turn an exhausted-quota error into an actionable line, or None if unrelated.

    A raw traceback buries the one fact that matters: waiting is the remedy, and for how
    long. The reset timestamp is reported in local time because that is what a person
    schedules against.
    """
    from app.services.rag_evaluation_service import RagEvaluationService

    if not RagEvaluationService._is_exhausted_quota(exc):
        return None

    detail = f"{getattr(exc, 'body', '')} {exc}"
    match = re.search(r"['\"]X-RateLimit-Reset['\"]\s*:\s*['\"]?(\d{10,13})", detail)
    when = ""
    if match:
        raw = int(match.group(1))
        seconds = raw / 1000 if raw > 10_000_000_000 else raw
        reset_at = datetime.fromtimestamp(seconds).astimezone()
        remaining_hours = (reset_at - datetime.now().astimezone()).total_seconds() / 3600
        when = f" Quota resets at {reset_at.isoformat(timespec='seconds')} (~{remaining_hours:.1f}h)."
    return (
        "upstream quota is exhausted, which waiting inside a retry window cannot fix."
        f"{when} Either wait for the reset, add credits, or point "
        "RAG_EVAL_LLM_JUDGE_MODEL at a model that is not on the exhausted tier."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate the RAG LLM judge.")
    parser.add_argument(
        "--calibration-set",
        default="data/evals/judge_calibration_set.json",
        help="Path to the calibration set JSON.",
    )
    parser.add_argument(
        "--collection-id",
        required=True,
        help="Collection used to retrieve context for the judged answers.",
    )
    parser.add_argument("--output", help="Optional path to write the calibration report JSON.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Retrieval width. Defaults to the configured RAG_TOP_K.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()

    judge_model = settings.rag_eval_llm_judge_model
    if not judge_model:
        print(
            "RAG_EVAL_LLM_JUDGE_MODEL is not set. Calibration cannot run against the answer "
            "model itself; set an independent judge model first.",
            file=sys.stderr,
        )
        return 2
    if judge_model.strip().lower() == (settings.openai_model or "").strip().lower():
        print(
            f"RAG_EVAL_LLM_JUDGE_MODEL '{judge_model}' equals OPENAI_MODEL; the judge must be "
            "a different model.",
            file=sys.stderr,
        )
        return 2

    payload = json.loads(Path(args.calibration_set).read_text(encoding="utf-8"))
    cases = payload["cases"]

    service = deps.get_rag_evaluation_service()
    retrieval_service = service.retrieval_service
    top_k = args.top_k or settings.rag_top_k

    baselines: dict[str, float] = {}
    degraded: list[tuple[str, str, float]] = []
    judge_scores: list[float] = []
    human_scores: list[float] = []
    records: list[dict] = []
    human_complete = True

    for case in cases:
        case_id = case["case_id"]
        chunks = retrieval_service.retrieve(
            query=case["query"],
            collection_id=args.collection_id,
            top_k=top_k,
        )

        # Position of the baseline in the pair is randomized per case to cancel the
        # position bias pairwise judging carries; recorded so a run stays reproducible.
        baseline_first = randomized_pair_order(case_id)

        variants = [
            ("baseline", case["baseline_answer"], case.get("baseline_human_score")),
            (
                case["degraded"]["kind"],
                case["degraded"]["answer"],
                case["degraded"].get("human_score"),
            ),
        ]
        # A partially-correct answer populates the middle of the distribution, so the
        # single-value-share criterion measures the judge rather than a bimodal set.
        partial = case.get("partial")
        if partial and partial.get("answer"):
            variants.append(
                (
                    partial.get("kind", "partially_complete"),
                    partial["answer"],
                    partial.get("human_score"),
                )
            )
        if not baseline_first:
            variants.reverse()

        for kind, answer, human_score in variants:
            retry_notes: list[str] = []
            try:
                metrics = service.judge_answer(
                    query=case["query"],
                    answer=answer,
                    retrieved_chunks=chunks,
                    reference_answer=case.get("reference_answer"),
                    notes=retry_notes,
                )
            except Exception as exc:
                quota_hint = describe_quota_exhaustion(exc)
                if quota_hint is None:
                    raise
                # Partial calibration would be misleading: the §7.3 criteria are computed
                # over the whole set, so stop rather than report a subset as a verdict.
                print(
                    f"Calibration stopped at {case_id}/{kind}: {quota_hint}",
                    file=sys.stderr,
                )
                return 3
            for note in retry_notes:
                print(f"  retry: {case_id}/{kind}: {note}")
            score = float(metrics.overall_score)
            judge_scores.append(score)
            if human_score is None:
                human_complete = False
            else:
                human_scores.append(float(human_score))

            if kind == "baseline":
                baselines[case_id] = score
            else:
                degraded.append((case_id, kind, score))

            records.append(
                {
                    "case_id": case_id,
                    "variant": kind,
                    "baseline_presented_first": baseline_first,
                    "judge_overall_score": round(score, 6),
                    "judge_groundedness": round(float(metrics.groundedness_score), 6),
                    "judge_completeness": round(float(metrics.completeness_score), 6),
                    "human_score": human_score,
                    "rationale": metrics.rationale,
                }
            )

    planted = run_planted_checks(baselines=baselines, degraded=degraded)
    # Human scores only count when every variant has one; a partial set would compare
    # mismatched subsets and produce a meaningless agreement number.
    usable_human = human_scores if human_complete and len(human_scores) == len(judge_scores) else None
    verdict = build_verdict(judge_scores=judge_scores, planted=planted, human_scores=usable_human)

    report = {
        "calibration_version": payload.get("calibration_version"),
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "answer_model": settings.openai_model,
        "judge_model": judge_model,
        "top_k": top_k,
        "distribution": {
            "score_count": verdict.distribution.score_count,
            "stdev": verdict.distribution.stdev,
            "single_value_share": verdict.distribution.single_value_share,
            "most_common_value": verdict.distribution.most_common_value,
            "distinct_values": verdict.distribution.distinct_values,
            "has_discrimination": verdict.distribution.has_discrimination,
        },
        "planted": {
            "total": planted.total,
            "ranked_correctly": planted.correct,
            "kinds_covered": sorted(planted.kinds_covered),
            "kinds_expected": sorted(DEGRADATION_KINDS),
            "checks": [
                {
                    "case_id": check.case_id,
                    "kind": check.kind,
                    "baseline_score": round(check.baseline_score, 6),
                    "degraded_score": round(check.degraded_score, 6),
                    "margin": round(check.margin, 6),
                    "ranked_correctly": check.ranked_correctly,
                }
                for check in planted.checks
            ],
        },
        "human_agreement": None
        if verdict.agreement is None
        else {
            "pair_count": verdict.agreement.pair_count,
            "agreement_rate": verdict.agreement.agreement_rate,
            "rank_correlation": verdict.agreement.rank_correlation,
            "meets_thresholds": verdict.agreement.meets_thresholds,
        },
        "human_scores_complete": human_complete,
        "usable_for_gating": verdict.usable_for_gating,
        "blocking_reasons": verdict.blocking_reasons,
        "records": records,
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Calibration report written to {output_path}")

    distribution = verdict.distribution
    print(f"judge model      : {judge_model}  (answer model: {settings.openai_model})")
    print(f"rubric version   : {JUDGE_PROMPT_VERSION}")
    print(
        f"score spread     : stdev={distribution.stdev:.4f} "
        f"single_value_share={distribution.single_value_share:.1%} "
        f"distinct={distribution.distinct_values}/{distribution.score_count}"
    )
    print(f"planted ordering : {planted.correct}/{planted.total} ranked below baseline")
    for check in planted.checks:
        flag = "ok " if check.ranked_correctly else "FAIL"
        print(
            f"  [{flag}] {check.case_id:<34s} {check.kind:<26s} "
            f"baseline={check.baseline_score:.3f} degraded={check.degraded_score:.3f} "
            f"margin={check.margin:+.3f}"
        )
    if verdict.agreement is None:
        print("human agreement  : not evaluated (calibration set has unfilled human_score)")
    else:
        print(
            f"human agreement  : rate={verdict.agreement.agreement_rate:.1%} "
            f"spearman={verdict.agreement.rank_correlation}"
        )
    print(f"usable for gating: {verdict.usable_for_gating}")
    for reason in verdict.blocking_reasons:
        print(f"  blocked: {reason}")

    return 0 if verdict.usable_for_gating else 1


if __name__ == "__main__":
    raise SystemExit(main())
