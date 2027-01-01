import numpy as np
import pytest
from vicinity.datatypes import QueryResult

from semhash import SemHash
from semhash.index import Index
from semhash.utils import Encoder


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_query_top_k_zero_vectors_have_zero_similarity(model: Encoder, backend: str) -> None:
    """Zero vectors (e.g. empty text) must have zero cosine similarity in top-k queries across backends."""
    texts = ["", " ", "hello world", "apple", "banana"]
    semhash = SemHash.from_records(texts, model=model, ann_backend=backend)

    self_res = semhash.index.query_top_k(semhash.index.vectors, k=100, vectors_are_in_index=True)
    for i in (0, 1):
        indices, similarities = self_res[i]
        assert i not in indices
        assert len(indices) == len(texts) - 1
        assert np.all(similarities == 0.0)

    outliers = semhash.self_filter_outliers(outlier_percentage=0.2)
    assert outliers.selected == ["apple", "hello world", "banana", ""]
    assert outliers.filtered == [" "]
    assert outliers.scores_filtered == [0.0]
    assert outliers.scores_selected[-1] == 0.0

    cross_outliers = semhash.filter_outliers(["", "cherry", "date"], outlier_percentage=0.2)
    assert cross_outliers.selected == ["cherry", "date"]
    assert cross_outliers.filtered == [""]
    assert cross_outliers.scores_filtered == [0.0]

    reps = semhash.self_find_representative(selection_size=1)
    assert reps.selected == ["apple"]

    cross_reps = semhash.find_representative(["", "cherry", "date"], selection_size=1)
    assert cross_reps.selected == ["cherry"]


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_query_top_k_excludes_self_with_colliding_embeddings(model: Encoder, backend: str) -> None:
    """Self-exclusion removes the query's own index even when another record has an identical embedding."""
    # Case variants embed identically in the test StaticModel.
    semhash = SemHash.from_records(["apple", "APPLE"], model=model, ann_backend=backend)
    results = semhash.index.query_top_k(semhash.index.vectors, k=1, vectors_are_in_index=True)

    assert list(results[0][0]) == [1]
    assert list(results[1][0]) == [0]

    # Single-record index still excludes itself and returns empty arrays.
    single = SemHash.from_records(["", ""] if backend == "basic" else ["apple"], model=model, ann_backend=backend)
    single_res = single.index.query_top_k(single.index.vectors, k=5, vectors_are_in_index=True)
    assert len(single_res) == 1
    assert len(single_res[0][0]) == 0
    assert len(single_res[0][1]) == 0


def test_query_top_k_caps_non_self_results_at_k(model: Encoder) -> None:
    """When an approximate backend returns k + 1 non-self neighbors, keep only the top k."""
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    class MissingSelfBackend:
        def query(self, vectors: np.ndarray, k: int) -> QueryResult:
            # Simulate an approximate search that omits the query's own index and returns k entries.
            return [
                (np.array([1, 2][:k], dtype=np.int64), np.array([0.0, 0.5][:k], dtype=np.float32)),
                (np.array([0, 2][:k], dtype=np.int64), np.array([1.0, 0.5][:k], dtype=np.float32)),
                (np.array([0, 1][:k], dtype=np.int64), np.array([0.5, 0.5][:k], dtype=np.float32)),
            ]

    index = Index(
        vectors=vectors, items=[[{"text": "a"}], [{"text": "b"}], [{"text": "c"}]], backend=MissingSelfBackend()
    )  # type: ignore[arg-type]
    results = index.query_top_k(vectors, k=1, vectors_are_in_index=True)
    assert [indices.tolist() for indices, _ in results] == [[1], [0], [0]]
    assert [sims.tolist() for _, sims in results] == [[1.0], [0.0], [0.5]]
