"""Pin the wide-recall defaults so changing them is a deliberate, measured decision.

Retrieval width and context width are separate knobs. Widening retrieval raised evidence
sufficiency from 0.742 to 0.936 on the DeepSeek eval set; capping the context at 12 chunks
kept that gain while spending 29% fewer characters than an uncapped context, because past
~12 chunks additional context added no evidence coverage.

Without these assertions the numbers can drift back silently, and the eval report would
change for a reason nobody recorded.
"""

from __future__ import annotations

from app.core.config import Settings


def test_retrieval_is_wider_than_the_context_budget() -> None:
    """Wide recall only means something if retrieval returns more than the prompt holds."""
    settings = Settings(_env_file=None)

    assert settings.rag_context_max_chunks is not None
    assert settings.rag_top_k > settings.rag_context_max_chunks


def test_wide_recall_defaults_match_the_measured_knee() -> None:
    settings = Settings(_env_file=None)

    assert settings.rag_top_k == 20
    assert settings.rag_context_max_chunks == 12


def test_context_char_budget_is_not_the_binding_constraint_at_the_default_cap() -> None:
    """At 12 chunks the measured context averaged ~5.5k chars, inside the 8k budget.

    If the char budget were the binding constraint, the chunk cap would be decorative and
    trimming would again depend on chunk sizes rather than rank.
    """
    settings = Settings(_env_file=None)

    assert settings.rag_max_context_chars >= 8000


def test_top_k_stays_within_the_api_contract() -> None:
    """ChatRequest and the eval schema both cap top_k at 50."""
    from app.schemas.chat import ChatRequest

    request = ChatRequest(query="q", collection_id="c", top_k=Settings(_env_file=None).rag_top_k)

    assert request.top_k == 20
