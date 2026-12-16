"""Separate a label change's effect on retrieval metrics from a real retrieval change.

Editing evidence labels moves the metrics on its own: extending a span adds segments to the
coverage denominator, and adding a grade-2 span adds a required group to the sufficiency
denominator. Scoring two label versions from two separate retrieval runs would mix those
denominator shifts with run-to-run retrieval variance, and the result would be unattributable
— the mistake proces.md §2 records for the phase-2 baseline, and §5.5 for v1->v2.

So retrieval runs ONCE and both label sets are scored against that identical batch of chunks.
Any remaining difference is a label effect by construction.

Usage:
    python scripts/compare_label_versions.py \
        --collection-id <uuid> --base-ref HEAD --out compare.json

`--base-ref` is any git ref holding the older dataset; the working tree supplies the newer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.evidence import match_evidence_against_chunks  # noqa: E402
from app.rag.evidence_groups import evaluate_group_sufficiency  # noqa: E402
from app.schemas.rag_eval import RagEvaluationDataset  # noqa: E402

DEFAULT_DATASET = PROJECT_ROOT / "data/evals/deepseek_academic_prompts_eval.json"


def load_version_from_git(ref: str, dataset: Path) -> tuple[RagEvaluationDataset, str]:
    relative = dataset.resolve().relative_to(PROJECT_ROOT).as_posix()
    raw = subprocess.run(
        ["git", "show", f"{ref}:{relative}"],
        capture_output=True, check=True, cwd=PROJECT_ROOT,
    ).stdout.decode("utf-8")
    version = json.loads(raw).get("dataset_version", "<unversioned>")
    return RagEvaluationDataset.model_validate_json(raw), version


def retrieve_all(
    dataset: RagEvaluationDataset, collection_id: str, top_k: int
) -> dict[str, list]:
    """Retrieve once per case, with the settings the report would use."""
    from app.api import deps

    service = deps.get_retrieval_service()

    out: dict[str, list] = {}
    for index, case in enumerate(dataset.cases, start=1):
        chunks = service.retrieve(
            query=case.query,
            collection_id=collection_id,
            top_k=top_k,
            use_hybrid_search=True,
            use_rerank=True,
        )
        out[case.case_id] = chunks
        print(f"  [{index:2d}/{len(dataset.cases)}] {case.case_id:36} {len(chunks)} chunks", flush=True)
    return out


def score(dataset: RagEvaluationDataset, version: str, recalls: dict[str, list], top_k: int) -> dict:
    per_case = []
    span_matched = span_total = 0
    for case in dataset.cases:
        chunks = recalls.get(case.case_id, [])[:top_k]
        matches = match_evidence_against_chunks(labels=case.relevant_evidence, chunks=chunks)
        groups = evaluate_group_sufficiency(labels=case.relevant_evidence, matches=matches)
        matched = sum(1 for m in matches if m.matched)
        total = len(matches)
        span_matched += matched
        span_total += total
        per_case.append({
            "case_id": case.case_id,
            "recall": matched / total if total else 0.0,
            "sufficiency": groups.sufficiency,
            "unsatisfied": groups.unsatisfied_groups,
            "required_groups": groups.required_group_count,
            "matches": {m.evidence_id: (m.matched, m.effective_grade, round(m.coverage_ratio, 4))
                        for m in matches},
        })
    suff = [c["sufficiency"] for c in per_case if c["sufficiency"] is not None]
    return {
        "version": version,
        "span_pool_recall": span_matched / span_total if span_total else 0.0,
        "span_matched": span_matched,
        "span_total": span_total,
        "mean_case_recall": sum(c["recall"] for c in per_case) / len(per_case),
        "sufficiency": sum(suff) / len(suff) if suff else None,
        "sufficiency_n": len(suff),
        "per_case": per_case,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection-id", required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--base-ref", default="HEAD", help="git ref holding the older dataset")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dataset_path = Path(args.dataset)
    old, old_version = load_version_from_git(args.base_ref, dataset_path)
    raw_new = dataset_path.read_text(encoding="utf-8")
    new = RagEvaluationDataset.model_validate_json(raw_new)
    new_version = json.loads(raw_new).get("dataset_version", "<unversioned>")
    print(f"old = {old_version} ({sum(len(c.relevant_evidence) for c in old.cases)} spans)")
    print(f"new = {new_version} ({sum(len(c.relevant_evidence) for c in new.cases)} spans)")
    if old_version == new_version:
        raise SystemExit(
            "both refs report the same dataset_version; bump it before comparing, "
            "otherwise the two runs are indistinguishable in any report"
        )

    print(f"\nretrieving once against {args.collection_id} at top_k={args.top_k} ...")
    recalls = retrieve_all(new, args.collection_id, args.top_k)

    a = score(old, old_version, recalls, args.top_k)
    b = score(new, new_version, recalls, args.top_k)

    print("\n" + "=" * 78)
    print(f"{'metric':28} {old_version[-6:]:>14} {new_version[-6:]:>14} {'delta':>12}")
    print("-" * 78)
    for key, label in [("span_pool_recall", "span pool recall"),
                       ("mean_case_recall", "per-case mean recall"),
                       ("sufficiency", "retrieval sufficiency")]:
        x, y = a[key], b[key]
        if x is None or y is None:
            print(f"{label:28} {str(x):>14} {str(y):>14} {'n/a':>12}")
        else:
            print(f"{label:28} {x:>14.4f} {y:>14.4f} {y - x:>+12.4f}")
    print(f"{'span pool':28} {a['span_matched']}/{a['span_total']:<12} "
          f"{b['span_matched']}/{b['span_total']:<12}")
    print(f"{'sufficiency counted':28} {a['sufficiency_n']:>14} {b['sufficiency_n']:>14}")

    # Attribution: did any span that existed in BOTH versions change match state?
    print("\n--- spans present in both versions whose match state changed ---")
    a_by = {c["case_id"]: c["matches"] for c in a["per_case"]}
    b_by = {c["case_id"]: c["matches"] for c in b["per_case"]}
    changed = 0
    for case_id, old in a_by.items():
        new = b_by.get(case_id, {})
        for eid, val in old.items():
            if eid in new and new[eid][:2] != val[:2]:
                print(f"  {case_id}/{eid}: {val} -> {new[eid]}")
                changed += 1
    print(f"  {changed} changed")

    print("\n--- spans only in the newer version (added / renamed labels) ---")
    for case_id, added in b_by.items():
        for eid, val in added.items():
            if eid not in a_by.get(case_id, {}):
                print(f"  {case_id}/{eid}: matched={val[0]} eff_grade={val[1]} coverage={val[2]}")

    print("\n--- sufficiency differences per case ---")
    for x, y in zip(a["per_case"], b["per_case"]):
        if x["sufficiency"] != y["sufficiency"]:
            print(f"  {x['case_id']}: {x['sufficiency']} -> {y['sufficiency']} "
                  f"(newer unsatisfied: {y['unsatisfied']})")

    Path(args.out).write_text(
        json.dumps({"old": a, "new": b, "collection_id": args.collection_id,
                    "top_k": args.top_k}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
