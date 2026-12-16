from __future__ import annotations

from copy import deepcopy
import json

import pytest

from scripts.retrieval_diagnostics import diagnose


def report():
    def item(i):
        return dict(chunk_id=f"private-{i}", document_id="doc", content=f"body-{i}",
                    source_name="private.pdf", source_path="secret", score=0.3,
                    metadata=dict(chunk_index=i, dense_rank=i+1, keyword_rank=3-i,
                                  hybrid_score=0.031, rerank_score=0.3, token="do-not-print"))

    return dict(summary=dict(run_config=dict(max_context_chars=100, context_max_chunks=1)),
                case_results=[dict(case_id="sensitive-id", query="private query", answer="private answer",
                                   retrieved=[item(0), item(1)])])


def test_identical_then_score_only_and_deduplication():
    a = report()
    b = deepcopy(a)
    assert diagnose([a, b])["changed_cases"] == 0
    item = b["case_results"][0]["retrieved"][1]
    item["score"] += 1e-12
    item["metadata"]["dense_rank"] += 1
    result = diagnose([a, b, deepcopy(b)])
    assert len(result["pairs"]) == 3
    assert result["changed_cases"] == 1
    assert result["score_cases"] == 1 and result["order_cases"] == result["set_cases"] == 0
    assert result["pairs"][0]["changes"]["dense_rank"] == 1
    assert result["pairs"][0]["changes"]["keyword_rank"] == 0
    for secret in ("private", "sensitive", "do-not-print", "secret", "body-", "query"):
        assert secret not in json.dumps(result)


def test_order_membership_and_context_are_separate():
    a = report()
    b = deepcopy(a)
    chunks = b["case_results"][0]["retrieved"]
    chunks.reverse()
    result = diagnose([a, b])
    assert result["order_cases"] == 1 and result["score_cases"] == 0
    assert result["pairs"][0]["context"] == dict(changed=1, unchanged=0, unknown=0)
    chunks[0]["chunk_id"] = "new"
    del chunks[0]["metadata"]["chunk_index"]
    result = diagnose([a, b])
    assert result["set_cases"] == 1 and result["order_cases"] == 0
    assert result["pairs"][0]["context"]["unknown"] == 1


def test_missing_ranks_are_not_zero_and_ambiguous_alignment_fails():
    a = report()
    b = deepcopy(a)
    x, y = b["case_results"][0]["retrieved"]
    del x["metadata"]["dense_rank"]
    assert diagnose([a, b])["pairs"][0]["details"][0]["blocks"][0]["dense_rank"] == [1, None]
    y["chunk_id"] = x["chunk_id"]
    with pytest.raises(ValueError, match="chunk_id"):
        diagnose([a, b])


def test_context_uses_budget_and_duplicate_filter_not_prefix():
    a = report()
    a["case_results"][0]["retrieved"][0]["content"] = "x"*200
    b = deepcopy(a)
    b["case_results"][0]["retrieved"][1]["content"] = "different"
    assert diagnose([a, b])["pairs"][0]["context"]["changed"] == 1


def test_rank_only_replay_matches_production_rrf_and_rerank():
    from app.rag.retrieval import reciprocal_rank_fuse, rerank_chunk_score
    from app.schemas.chat import RetrievedChunk

    a = report()
    b = deepcopy(a)
    for row, reverse in ((a, False), (b, True)):
        case = row["case_results"][0]
        chunks = [RetrievedChunk(**x, chunk_index=i) for i, x in enumerate(case["retrieved"])]
        dense = list(reversed(chunks)) if reverse else chunks
        fused = reciprocal_rank_fuse([("dense", dense), ("keyword", chunks)], rrf_k=60)
        for c in fused:
            c.metadata["pre_rerank_score"] = c.score
            c.score = rerank_chunk_score(case["query"], c)
            c.metadata["rerank_score"] = c.score
        case["retrieved"] = [c.model_dump() for c in fused]
    pair = diagnose([a, b], rrf_k=60)["pairs"][0]
    assert pair["dense_rank_replay"] == {"matched": 2, "different": 0, "unknown": 0}
    assert diagnose([a, b], rrf_k=25)["pairs"][0]["dense_rank_replay"]["different"] == 2


def test_context_index_is_bound_to_exact_content_and_identity():
    from scripts.retrieval_diagnostics import context_key

    a = report()
    indices = {}
    for chunk in a["case_results"][0]["retrieved"]:
        indices[context_key(chunk)] = chunk["metadata"].pop("chunk_index")
    assert "private" not in json.dumps(indices)
    b = deepcopy(a)
    assert diagnose([a, b], context_index=indices)["pairs"][0]["context"]["unchanged"] == 1
    b["case_results"][0]["retrieved"][0]["content"] += " changed"
    assert diagnose([a, b], context_index=indices)["pairs"][0]["context"]["unknown"] == 1
