"""Catch embedding-model / collection mismatches before they corrupt retrieval.

Switching embedding models is not a dimension problem, it is a vector-space problem: old
vectors and new query vectors are not comparable even when the dimensions happen to agree.
Padding or truncating to make the dimensions line up would silently destroy recall, so the
only correct response is to re-embed into a collection belonging to the new model.

This guard exists so the mismatch surfaces as an explicit, actionable failure up front
rather than as a 400 in the middle of an ingest or an eval run.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.services.embedding_collection_guard import (
    CollectionCompatibility,
    check_collection_compatibility,
    derive_collection_suffix,
)


def make_settings(**overrides) -> SimpleNamespace:
    settings = SimpleNamespace(
        openai_embedding_model="nvidia/nemotron-3-embed-1b:free",
        milvus_collection="chatrobot_documents_qwen3_4096",
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def test_matching_dimension_is_compatible() -> None:
    result = check_collection_compatibility(
        collection_dim=2048,
        embedding_dim=2048,
        collection_name="chatrobot_documents_nemotron_2048",
        embedding_model="nvidia/nemotron-3-embed-1b:free",
    )

    assert result.compatible is True
    assert result.reason is None


def test_dimension_mismatch_is_incompatible_and_names_both_sides() -> None:
    result = check_collection_compatibility(
        collection_dim=4096,
        embedding_dim=2048,
        collection_name="chatrobot_documents_qwen3_4096",
        embedding_model="nvidia/nemotron-3-embed-1b:free",
    )

    assert result.compatible is False
    assert "4096" in result.reason and "2048" in result.reason
    assert "chatrobot_documents_qwen3_4096" in result.reason
    assert "nvidia/nemotron-3-embed-1b:free" in result.reason


def test_remedy_says_re_embed_rather_than_resize() -> None:
    """Resizing vectors would hide the incompatibility instead of resolving it."""
    result = check_collection_compatibility(
        collection_dim=4096,
        embedding_dim=2048,
        collection_name="chatrobot_documents_qwen3_4096",
        embedding_model="nvidia/nemotron-3-embed-1b:free",
    )

    assert "re-ingest" in result.remedy.lower()
    assert result.suggested_collection_name
    assert result.suggested_collection_name != "chatrobot_documents_qwen3_4096"


def test_absent_collection_is_compatible_because_it_will_be_created() -> None:
    result = check_collection_compatibility(
        collection_dim=None,
        embedding_dim=2048,
        collection_name="chatrobot_documents_nemotron_2048",
        embedding_model="nvidia/nemotron-3-embed-1b:free",
    )

    assert result.compatible is True


def test_equal_dimensions_from_a_different_model_are_still_flagged_when_known() -> None:
    """Same width, different model: the vectors are from unrelated spaces."""
    result = check_collection_compatibility(
        collection_dim=2048,
        embedding_dim=2048,
        collection_name="chatrobot_documents_other_2048",
        embedding_model="nvidia/nemotron-3-embed-1b:free",
        collection_embedding_model="qwen3-embedding-8b",
    )

    assert result.compatible is False
    assert "qwen3-embedding-8b" in result.reason


def test_recorded_model_matching_current_model_is_compatible() -> None:
    result = check_collection_compatibility(
        collection_dim=2048,
        embedding_dim=2048,
        collection_name="chatrobot_documents_nemotron_2048",
        embedding_model="nvidia/nemotron-3-embed-1b:free",
        collection_embedding_model="nvidia/nemotron-3-embed-1b:free",
    )

    assert result.compatible is True


def test_suffix_is_derived_from_model_and_width() -> None:
    suffix = derive_collection_suffix("nvidia/nemotron-3-embed-1b:free", 2048)

    assert "2048" in suffix
    # Provider prefixes and tags must not leak characters Milvus rejects in a name.
    assert "/" not in suffix and ":" not in suffix
    assert suffix.replace("_", "").isalnum()


def test_suffix_distinguishes_models_of_the_same_width() -> None:
    a = derive_collection_suffix("nvidia/nemotron-3-embed-1b:free", 2048)
    b = derive_collection_suffix("qwen3-embedding-8b", 2048)

    assert a != b


def test_compatibility_result_is_serialisable_for_reports() -> None:
    result = check_collection_compatibility(
        collection_dim=4096,
        embedding_dim=2048,
        collection_name="c",
        embedding_model="m",
    )

    assert isinstance(result, CollectionCompatibility)
    payload = result.to_dict()
    assert payload["compatible"] is False
    assert payload["collection_dim"] == 4096
    assert payload["embedding_dim"] == 2048
