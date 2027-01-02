import numpy as np
import pytest

from semhash import SemHash
from semhash.index import Index
from semhash.utils import Encoder


def _build_index(vectors: np.ndarray, backend: str) -> Index:
    """Build an index with one placeholder record per vector."""
    items = [[{"text": str(i)}] for i in range(len(vectors))]
    return Index.from_vectors_and_items(vectors, items, backend)


@pytest.mark.parametrize("backend", ["basic", "usearch"])
@pytest.mark.parametrize("vectors_are_in_index", [True, False])
def test_query_top_k_zero_vectors(backend: str, vectors_are_in_index: bool) -> None:
    """Test that zero vectors have zero similarity to everything, including each other."""
    vectors = np.array([[0, 0], [0, 0], [1, 0], [0.6, 0.8]], dtype=np.float32)
    index = _build_index(vectors, backend)

    results = index.query_top_k(vectors, k=3, vectors_are_in_index=vectors_are_in_index)

    for _, similarities in results[:2]:
        np.testing.assert_allclose(similarities, 0.0, atol=1e-6)
    for _, similarities in results[2:]:
        assert similarities.max() > 0.5


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_query_top_k_excludes_self_with_identical_vectors(backend: str) -> None:
    """Test that each vector is excluded from its own results, and identical vectors are kept."""
    vectors = np.array([[1, 0], [1, 0], [1, 0], [0.6, 0.8]], dtype=np.float32)
    index = _build_index(vectors, backend)

    results = index.query_top_k(vectors, k=3, vectors_are_in_index=True)

    for i, (indices, _) in enumerate(results):
        assert set(indices.tolist()) == set(range(len(vectors))) - {i}


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_query_top_k_limits_results_when_self_is_missing(backend: str) -> None:
    """Test that at most k results are returned when the query is not among its own nearest neighbors."""
    vectors = np.ones((10, 2), dtype=np.float32)
    index = _build_index(vectors, backend)

    for i, (indices, similarities) in enumerate(index.query_top_k(vectors, k=3, vectors_are_in_index=True)):
        assert len(indices) == len(similarities) == 3
        assert i not in indices


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_empty_texts_are_outliers(model: Encoder, backend: str) -> None:
    """Test that empty texts rank below real records."""
    semhash = SemHash.from_records(["", " ", "hello world", "apple", "banana"], model=model, ann_backend=backend)

    result = semhash.self_filter_outliers(outlier_percentage=0.4)

    assert set(result.filtered) == {"", " "}
    np.testing.assert_allclose(result.scores_filtered, 0.0, atol=1e-6)
