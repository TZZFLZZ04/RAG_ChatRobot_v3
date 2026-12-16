"""Offline, allow-listed comparison of already validated evaluation reports."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from typing import Any

from app.rag.context import AnswerContext, build_answer_context
from app.rag.retrieval import rerank_chunk_score
from app.schemas.chat import RetrievedChunk

FIELDS = ("dense_score", "dense_rank", "keyword_score", "keyword_rank",
          "hybrid_score", "pre_rerank_score", "rerank_score", "score")
METRICS = {
    "evidence_metrics": ("evidence_recall_at_k", "evidence_precision_at_k",
                         "evidence_ndcg_at_k", "retrieval_sufficiency"),
    "answer_metrics": ("fact_completeness", "claim_correctness", "groundedness_score"),
    "source_metrics": ("wrong_source_rate",),
    "abstention_metrics": ("abstention_accuracy",),
}


def _number(value: Any) -> float | None:
    return value if type(value) in (float, int) and isfinite(value) else None


def _tag(identifier: str) -> str:
    return sha256(identifier.encode()).hexdigest()[:16]


def _index(items: list[dict], key: str) -> dict[str, dict]:
    result = {item.get(key): item for item in items}
    if len(result) != len(items) or not all(result):
        raise ValueError(f"Missing or duplicate {key}.")
    return result


def context_key(chunk: dict) -> str:
    fields = [chunk[k] for k in ("document_id", "chunk_id", "source_name", "content")]
    return sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def _context(case: dict, config: dict, indices: dict[str, int]) -> AnswerContext | None:
    # Without adjacency information overlap trimming and budget decisions are unknown.
    if not config.get("max_context_chars") or "context_max_chunks" not in config:
        return None
    chunks = []
    for x in case["retrieved"]:
        index = x.get("chunk_index", x.get("metadata", {}).get("chunk_index"))
        if any(x.get(k) is None for k in ("source_path", "source_name", "document_id", "content")):
            return None
        if index is None and indices:
            index = indices.get(context_key(x))
        if type(index) is not int or index < 0:
            return None
        chunks.append(RetrievedChunk(**dict(x, chunk_index=index)))
    return build_answer_context(chunks, max_chars=config["max_context_chars"],
                                max_chunks=config["context_max_chunks"])


def _metrics(a: dict, b: dict) -> dict:
    result = {}
    for section, names in METRICS.items():
        for name in names:
            values = [_number((row.get(section) or {}).get(name)) for row in (a, b)]
            if values[0] != values[1]:
                result[name] = values
    return result


def _scores(item: dict) -> dict:
    return {k: _number(item.get(k) if k == "score" else item.get("metadata", {}).get(k))
            for k in FIELDS}


def _replay(case: dict, item: dict, left: dict, right: dict, k: int | None) -> str:
    """Hold left text and keyword rank fixed, substituting only the dense rank."""
    if k is None or not case.get("query") or item.get("content") is None:
        return "unknown"
    for side in (left, right):
        for channel in ("keyword", "dense"):
            rank = side[channel + "_rank"]
            if rank is None:
                if channel in item.get("retrieval_channels", []) or side[channel + "_score"] is not None:
                    return "unknown"
            elif type(rank) is not int or rank <= 0:
                return "unknown"
        if any(side[name] is None for name in ("hybrid_score", "pre_rerank_score", "rerank_score", "score")):
            return "unknown"
        ranks = [r for r in (side["dense_rank"], left["keyword_rank"]) if r is not None]
        if not ranks:
            return "unknown"
        # Match the existing RRF representation. Never round report values for comparison.
        base = round(sum(1 / (k + rank) for rank in ranks), 6)
        if base != side["hybrid_score"] or base != side["pre_rerank_score"]:
            return "different"
        # The lexical reranker reads only content, title and score, never adjacency.
        chunk = RetrievedChunk(**dict(item, score=base, chunk_index=0, source_path=""))
        score = rerank_chunk_score(case["query"], chunk)
        if score != side["rerank_score"] or score != side["score"]:
            return "different"
    return "matched"


def diagnose(reports: list[dict], *, rrf_k: int | None = None,
             context_index: dict[str, int] | None = None) -> dict:
    indexed = [_index(r["case_results"], "case_id") for r in reports]
    groups = {k: set() for k in ("changed", "set", "order", "score")}
    pairs = []
    maximum = 0.0
    for i, j in combinations(range(len(reports)), 2):
        a, b = indexed[i], indexed[j]
        if a.keys() != b.keys():
            raise ValueError("Inconsistent case_id sets.")
        changes = Counter(dict.fromkeys(FIELDS, 0))
        context = Counter(changed=0, unchanged=0, unknown=0)
        replay = Counter(matched=0, different=0, unknown=0)
        details = []
        for key, left in a.items():
            right = b[key]
            x, y = (_index(row["retrieved"], "chunk_id") for row in (left, right))
            membership = x.keys() != y.keys()
            reordered = not membership and list(x) != list(y)
            before, after = (_context(row, reports[n]["summary"]["run_config"], context_index or {})
                             for row, n in ((left, i), (right, j)))
            state = "unknown"
            if before is not None and after is not None:
                state = ("unchanged" if before.included_chunk_ids == after.included_chunk_ids
                         and before.context == after.context else "changed")
            context[state] += 1
            blocks = []
            score_changed = False
            positions = [{cid: rank for rank, cid in enumerate(z, 1)} for z in (x, y)]
            for cid in sorted(x.keys() & y.keys()):
                l, r = _scores(x[cid]), _scores(y[cid])
                diff = [k for k in FIELDS if l[k] != r[k]]
                changes.update(diff)
                if "dense_rank" in diff or "score" in diff:
                    replay[_replay(left, x[cid], l, r, rrf_k)] += 1
                if "score" in diff:
                    score_changed = True
                    if l["score"] is not None and r["score"] is not None:
                        maximum = max(maximum, abs(l["score"] - r["score"]))
                ranks = [pos[cid] for pos in positions]
                if ranks[0] != ranks[1] or any(k != "dense_score" for k in diff):
                    blocks.append(dict(block=_tag(cid), rank=ranks,
                                       **{k: [l[k], r[k]] for k in FIELDS}))
            flags = dict(set=membership, order=reordered, score=score_changed)
            if any(flags.values()):
                groups["changed"].add(key)
                for name, flag in flags.items():
                    if flag:
                        groups[name].add(key)
            metrics = _metrics(left, right)
            if blocks or membership or metrics or state == "changed":
                detail = dict(case=_tag(key), **flags, blocks=blocks, context=state,
                              removed=sorted(map(_tag, x.keys()-y.keys())),
                              added=sorted(map(_tag, y.keys()-x.keys())), metrics=metrics)
                if state == "changed":
                    detail["included"] = [[_tag(k) for k in ctx.included_chunk_ids]
                                          for ctx in (before, after)]
                details.append(detail)
        pairs.append(dict(runs=[i+1, j+1], changes=changes, context=context, details=details,
                          dense_rank_replay=replay,
                          metrics=_metrics(reports[i]["summary"], reports[j]["summary"])))
    return dict(pairs=pairs, replay_rrf_k=rrf_k, max_score_delta=maximum,
                **{k+"_cases": len(v) for k, v in groups.items()})
