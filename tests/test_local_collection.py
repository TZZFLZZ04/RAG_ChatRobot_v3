from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.local_collection import snapshot, copy_rows, verify_existing


def rows():
    return [dict(id=str(i), chunk_id=str(i), document_id="doc", collection_id="logical",
                 chunk_index=i, source_name="source", source_path="private", text=f"passage-{i}",
                 metadata_json=dict(page=i, document_key="key"), created_at=i,
                 embedding=[1., 0., 0.]) for i in range(2)]


def test_copy_preserves_identity_and_never_reuses_source_vectors():
    old = rows()
    new = copy_rows(old, [[1.] + [0.]*1023 for _ in old])
    assert snapshot(old, 3)["content"] == snapshot(new, 1024)["content"]
    assert old == rows()
    assert snapshot(new[::-1], 1024) == snapshot(new, 1024)
    verify_existing(old, new)
    for key in ("text", "metadata_json", "source_path", "document_id", "collection_id"):
        broken = deepcopy(new)
        broken[0][key] = {} if key == "metadata_json" else "other"
        with pytest.raises(ValueError):
            verify_existing(old, broken)


def test_duplicate_partial_wrong_dimension_or_nonfinite_fails():
    old = rows()
    with pytest.raises(ValueError):
        snapshot(old+old, 3)
    with pytest.raises(ValueError):
        snapshot(old, 1024)
    with pytest.raises(ValueError):
        snapshot([], 1024)
    new = copy_rows(old, [[1.] + [0.]*1023 for _ in old])
    with pytest.raises(ValueError):
        verify_existing(old, new[:1])
    new[1]["embedding"][2] = float("nan")
    with pytest.raises(ValueError):
        snapshot(new, 1024)
