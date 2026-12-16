"""Local-only Qwen retrieval experiment. No chat, judge, broker, or release artifacts."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import struct
import subprocess
from time import perf_counter
from uuid import uuid4

from app.core.config import PROJECT_ROOT, Settings
from app.rag.context import build_answer_context
from app.rag.evidence import match_evidence_against_chunks
from app.rag.run_identity import config_snapshot, report_digest, workspace_fingerprint
from app.services.embedding_service import EmbeddingService
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService
from app.services.vector_store_service import VectorStoreService
from scripts.embedding_replay import _ReplayStore
from scripts.freeze_rag_baseline import write_new, _utc_now
from scripts.local_collection import read_rows, settings_for_local, snapshot
from scripts.release_validation import load_dataset, require

QUESTIONS = ("plagiarism-reduction-methods", "comprehensive-rewrite-originality",
             "journal-matching-output", "credible-data-sources")


class Capture(RetrievalService):
    """Observe the original retrieval stages without changing scores, limits or ordering."""

    def _dense_search(self, **kwargs):
        self.dense = super()._dense_search(**kwargs)
        return self.dense

    def _keyword_search(self, **kwargs):
        self.keyword = super()._keyword_search(**kwargs)
        return self.keyword

    def _rerank(self, **kwargs):
        self.fused = kwargs["chunks"]
        self.final = super()._rerank(**kwargs)
        return self.final

    def stages(self) -> dict:
        return dict(dense=self.dense, keyword=self.keyword, fused=self.fused, final=self.final)

    def evidence(self) -> tuple[dict, float]:
        start = perf_counter()
        ctx = build_answer_context(self.final, max_chars=self.settings.rag_max_context_chars,
                                   max_chunks=self.settings.rag_context_max_chunks)
        elapsed = 1000*(perf_counter()-start)
        stamps = {}
        for name, chunks in self.stages().items():
            require(len(chunks) == len({c.chunk_id for c in chunks}), "Duplicate candidate.")
            stamps[name] = dict(count=len(chunks), members=report_digest(sorted(c.chunk_id for c in chunks)),
                                order=report_digest([c.chunk_id for c in chunks]),
                                scores=report_digest(sorted((c.chunk_id, c.score) for c in chunks)))
        stamps["context"] = report_digest([ctx.included_chunk_ids, ctx.context])
        return stamps, elapsed


def run_cases(directory: Path, label: str, action: Callable, info: dict) -> dict:
    run = dict(run_id=uuid4().hex, label=label, started=_utc_now(), identity=info)
    path = directory / f"{label}-{run['run_id']}.json"
    start = perf_counter()
    try:
        run.update(status="ok", result=action())
    except Exception as exc:
        run.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        run.update(completed=_utc_now(), wall_seconds=perf_counter()-start)
        run["sha256"] = report_digest(run)
        write_new(path, run)
        print(label, run["run_id"], run["status"], run["sha256"], flush=True)
    return run


def vector_hash(vector: list[float]) -> str:
    return sha256(struct.pack(f"<{len(vector)}f", *vector)).hexdigest()


def repeat(query: str, client, backend, s: Settings, collection: str, count: int = 10) -> list:
    require(s.embedding_provider == "local", "Only local embeddings allowed.")
    results = []
    vectors = []
    for _ in range(count):
        v = client.embed_query(query)
        norm = math.hypot(*v)
        replay = Capture(_ReplayStore(backend, v), s)
        stages = []
        for _ in range(5):
            replay.retrieve(query=query, collection_id=collection, top_k=s.rag_top_k,
                            use_hybrid_search=True, use_rerank=True)
            require(len(replay.dense) == s.rag_top_k*s.rag_hybrid_candidate_multiplier
                    and len(replay.final) == s.rag_top_k, "Unexpected candidate depth.")
            stages.append(replay.evidence()[0])
        vectors.append((v, norm))
        results.append(dict(vector_sha256=vector_hash(v), dimension=len(v), norm=norm,
                            max_abs=max(max(abs(x-y) for x, y in zip(v, other)) for other, _ in vectors),
                            cosine_distance=max(math.fsum((x/norm-y/other_norm)**2
                                for x, y in zip(v, other))/2 for other, other_norm in vectors),
                            timing=client.last_metrics, replays=stages))
    return results


def retrieval_round(dataset, capture: Capture, client, collection: str) -> dict:
    s = capture.settings
    require(s.embedding_provider == "local" and not s.openai_api_key, "Only keyless local retrieval allowed.")
    service = RagEvaluationService(capture, s)
    observations = []

    def observe(done: int, total: int) -> None:
        case = dataset.cases[done-1]
        stamps, ms = capture.evidence()
        require(len(capture.dense) == s.rag_top_k*s.rag_hybrid_candidate_multiplier
                and len(capture.final) == s.rag_top_k, "Unexpected retrieval depth.")
        matched = {}
        for name, chunks in capture.stages().items():
            matches = match_evidence_against_chunks(labels=case.relevant_evidence, chunks=chunks)
            matched[name] = {m.evidence_id: m.first_matched_rank for m in matches if m.matched}
        observations.append(dict(case_id=case.case_id, stages=stamps, context_build_ms=ms,
                                 matched=matched, inference=client.last_metrics))

    report = service.evaluate_retrieval_dataset(
        dataset, collection_id_override=collection, top_k_override=s.rag_top_k,
        use_hybrid_search_override=True, use_rerank_override=True, answer_mode="off",
        llm_judge_mode="off", progress_callback=observe)
    for case, row in zip(report.case_results, observations, strict=True):
        require(case.answer is None and case.llm_judge_metrics is None, "Unexpected model output.")
        require(all(m.document_match_basis == "document_key" for m in case.evidence_metrics.matches
                    if m.matched), "Unexpected weak evidence match.")
        row["wrong_source_count"] = case.source_metrics.wrong_source_count
        row["recall"] = case.evidence_metrics.evidence_recall_at_k
        row["missing"] = sorted(set(case.relevant_evidence_ids) - row["matched"]["final"].keys())
        timing = case.latency_metrics
        row["timings"] = {k: getattr(timing, k) for k in ("query_embedding_ms", "dense_search_ms",
                          "keyword_search_ms", "fusion_ms", "rerank_ms", "retrieval_ms")}
        inference = row["inference"]
        row["timings"].update(context_build_ms=row["context_build_ms"], model_ms=inference["model_ms"],
                              encode_ms=inference["encode_ms"], client_ms=inference["client_ms"],
                              transport_overhead_ms=inference["client_ms"]-inference["encode_ms"])
    stats = {}
    for key in observations[0]["timings"]:
        values = [row["timings"][key] for row in observations]
        stats[key] = dict(mean=mean(values), p50=service._percentile(values, 50),
                          p95=service._percentile(values, 95), maximum=max(values))
    return dict(measurement_mode="retrieval_only", cases=observations, timings=stats,
                evidence=report.summary.evidence_metrics.model_dump(),
                source=report.summary.source_metrics.model_dump(exclude={"wrong_sources"}),
                answer_metrics=None, abstention_metrics=None, judge=None, answer_latency=None)


def compare_rounds(runs: list[dict]) -> dict[str, list[str]]:
    """Compare every recorded stage, including membership, order and exact scores."""
    require(len(runs) == 3 and len({r["run_id"] for r in runs}) == 3, "Need three distinct runs.")
    differences = {}
    ids = None
    for i, run in enumerate(runs, 1):
        require(report_digest({k: v for k, v in run.items() if k != "sha256"}) == run["sha256"],
                "Invalid report digest.")
        require(run["status"] == "ok" and run["label"] == f"main{i}"
                and run["identity"] == runs[0]["identity"]
                and run["identity"]["measurement_mode"] == run["result"]["measurement_mode"]
                == "retrieval_only", "Invalid retrieval run.")
        keys = [c["case_id"] for c in run["result"]["cases"]]
        if ids is None:
            ids = keys
        require(keys and len(keys) == len(set(keys)) and keys == ids, "Different or duplicate cases.")
    for rows in zip(*(r["result"]["cases"] for r in runs), strict=True):
        stages = [row["stages"] for row in rows]
        changed = []
        for name, stamp in stages[0].items():
            if isinstance(stamp, dict):
                changed.extend(f"{name}.{k}" for k in stamp if any(s[name][k] != stamp[k] for s in stages))
            elif any(s[name] != stamp for s in stages):
                changed.append(name)
        if changed:
            differences[rows[0]["case_id"]] = changed
    return differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["repeat", "main", "cold"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    s = settings_for_local()
    dataset, digest = load_dataset(s, "deepseek_academic_prompts_eval.json")
    require(len(dataset.cases) == 31, "Expected the main set.")
    collection = manifest["logical"]
    embedding = EmbeddingService(s)
    client = embedding.get_embeddings()
    store = VectorStoreService(s, embedding)
    backend = store._get_backend()
    target = backend._get_collection_if_exists()
    require(target is not None and manifest["target"] == s.milvus_collection, "Missing local collection.")
    def verify() -> None:
        require(snapshot(read_rows(target, collection), 1024) == manifest["local"], "Index snapshot changed.")

    verify()
    s.embedding_index_sha256 = manifest["local"]["digest"]
    initial = client.health()
    require(initial["identity"] == manifest["identity"], "Service and collection identities differ.")
    info = config_snapshot(s, collection).model_dump()
    info.update(answer_model=None, endpoint_sha256=None, measurement_mode="retrieval_only",
                answer_mode="off", judge_mode="off", dataset_sha256=digest, dataset_version=dataset.dataset_version,
                top_k=s.rag_top_k, initial=initial, workspace_fingerprint=workspace_fingerprint(),
                head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT)))
    selected = {case.case_id: case.query for case in dataset.cases}
    if args.mode == "repeat":
        for key in QUESTIONS:
            run_cases(args.directory, key, lambda: repeat(selected[key], client, backend, s, collection), info)
    elif args.mode == "cold":
        def cold():
            results = {}
            for k in QUESTIONS:
                v = client.embed_query(selected[k])
                results[k] = dict(vector_sha256=vector_hash(v), timing=client.last_metrics)
            return results
        run_cases(args.directory, "cold", cold, info)
    else:
        runs = []
        for i in range(1, 4):
            def measured():
                before = client.health()
                data = retrieval_round(dataset, Capture(store, s), client, collection)
                after = client.health()
                require(before["pid"] == after["pid"] and after["calls"] - before["calls"] == len(dataset.cases),
                        "Service changed or concurrent requests detected.")
                verify()
                return dict(data, final=after)
            runs.append(run_cases(args.directory, f"main{i}", measured, info))
        print("Stage differences", compare_rounds(runs))
    verify()
    print(client.health(), flush=True)
    client.close()


if __name__ == "__main__":
    main()
