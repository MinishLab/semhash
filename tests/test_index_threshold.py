import numpy as np
import pytest
from vicinity import Backend
from vicinity.datatypes import QueryResult

from semhash import SemHash
from semhash.index import (
    Index,
    _extract_usearch_matches,
    _normalize_queries,
    _query_basic_threshold,
    _query_usearch_threshold,
)
from semhash.utils import NEIGHBORS_PER_QUERY, Encoder


@pytest.mark.parametrize("backend", ["basic", "usearch"])
@pytest.mark.parametrize("batch", [False, True])
def test_query_threshold_one_matches_identical_float32_vectors(backend: str, batch: bool) -> None:
    """Identical float32 vectors with positive rounding residual must match at threshold=1.0."""
    rng = np.random.default_rng(7)
    base = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    more = rng.standard_normal((19, 3)).astype(np.float32)
    # Repeat the first vector so every query has an exact bit-identical match with float32 rounding drift.
    vectors = np.vstack([base, base, more])
    items = [[{"text": str(i)}] for i in range(len(vectors))]
    index = Index.from_vectors_and_items(vectors, items, backend_type=backend)

    queries = vectors[:1] if not batch else vectors
    results = index.query_threshold(queries, threshold=1.0)

    assert len(results) == len(queries)
    for q_idx, (indices, sims) in enumerate(results):
        assert q_idx in indices
        pair_idx = 1 if q_idx == 0 else 0
        if q_idx in (0, 1):
            assert pair_idx in indices
        assert np.all(sims >= 1.0 - 1e-6)


@pytest.mark.parametrize("backend", ["basic", "usearch"])
@pytest.mark.parametrize("batch", [False, True])
def test_query_threshold_one_excludes_zero_vectors(backend: str, batch: bool) -> None:
    """Zero vectors must never match at threshold=1.0 on either backend."""
    vectors = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )
    index = Index.from_vectors_and_items(vectors, [[{"text": str(i)}] for i in range(4)], backend_type=backend)

    queries = vectors[:1] if not batch else vectors
    results = index.query_threshold(queries, threshold=1.0)

    # Zero queries (indices 0 and 1) must have no matches at threshold=1.0.
    assert len(results[0][0]) == 0
    assert len(results[0][1]) == 0
    if batch:
        assert len(results[1][0]) == 0
        assert set(results[2][0].tolist()) == {2, 3}
        assert set(results[3][0].tolist()) == {2, 3}


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_query_threshold_one_end_to_end_identical_embeddings(model: Encoder, backend: str) -> None:
    """End-to-end self_deduplicate at threshold=1.0 drops identical-embedding records."""
    semhash = SemHash.from_records(["apple", "APPLE", "banana", "cherry"], model=model, ann_backend=backend)
    self_res = semhash.self_deduplicate(threshold=1.0)
    assert self_res.selected == ["apple", "banana", "cherry"]
    assert [d.record for d in self_res.filtered] == ["APPLE"]

    # Also verify direct query_threshold with float32 rounding-prone identical vectors.
    vec = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    sh_fixed = SemHash.from_embeddings(
        np.vstack([vec, vec]), ["a", "b"], model=model, columns=["text"], ann_backend=backend
    )
    res = sh_fixed.index.query_threshold(vec, threshold=1.0)
    assert set(res[0][0].tolist()) == {0, 1}


@pytest.mark.parametrize("batch", [False, True])
def test_query_threshold_one_basic_float64_and_distinct_rejection(batch: bool) -> None:
    """Basic backend handles float64 at threshold=1.0, rejects distinct vectors, and skips empty tiles."""
    angle = 1e-3  # cos(angle) ~= 0.9999995 < 1.0 - 4*eps_f32
    vectors = np.array(
        [
            [1.0, 0.0],
            [np.cos(angle), np.sin(angle)],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    index = Index.from_vectors_and_items(vectors, [[{"text": str(i)}] for i in range(3)], backend_type="basic")

    # Single query against 3-item index exercises small-batch transpose view; empty match on distinct query.
    single = index.query_threshold(vectors[:1], threshold=1.0)
    assert list(single[0][0]) == [0]

    # Query with only orthogonal/non-matching vectors exercises empty-match tile path.
    orth = np.array([[0.0, 1.0]], dtype=np.float64)
    if batch:
        queries = np.vstack([vectors, orth])
        res = index.query_threshold(queries, threshold=1.0)
        assert list(res[0][0]) == [0]
        assert list(res[2][0]) == [2]
    else:
        res_orth = index.query_threshold(orth, threshold=1.0)
        assert list(res_orth[0][0]) == [2]

    # Non-contiguous transpose path when len(vectors) > len(ref) // 4.
    big_q = np.tile(vectors[:1], (2, 1))
    res_big = index.query_threshold(big_q, threshold=1.0)
    assert [list(r[0]) for r in res_big] == [[0], [0]]


@pytest.mark.parametrize("backend", ["basic", "usearch"])
def test_query_threshold_empty_inputs_and_index(backend: str) -> None:
    """Empty query batches and empty indexes return empty results safely."""
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    index = Index.from_vectors_and_items(vectors, [[{"text": "a"}], [{"text": "b"}]], backend_type=backend)
    assert index.query_threshold(np.empty((0, 2), dtype=np.float32), threshold=0.9) == []

    # Empty backend / empty vectors on both fast paths.
    if backend == "usearch":
        index.backend.index.clear()
        index.vectors = np.empty((0, 2), dtype=np.float32)
        res = index.query_threshold(vectors[:1], threshold=0.9)
        assert len(res) == 1 and len(res[0][0]) == 0
    else:
        index.backend._vectors = np.empty((0, 2), dtype=np.float32)
        res = index.query_threshold(vectors[:1], threshold=0.9)
        assert len(res) == 1 and len(res[0][0]) == 0


def test_query_threshold_usearch_capped_and_multichunk() -> None:
    """USearch handles partial counts, multi-chunk empty chunks, and NEIGHBORS_PER_QUERY retries."""
    rng = np.random.default_rng(123)
    # Dense cluster of 150 vectors + 20 orthogonal vectors -> triggers NEIGHBORS_PER_QUERY=100 retry
    # and partial counts (< k_eff) for the orthogonal queries!
    center = rng.standard_normal(8).astype(np.float32)
    center /= np.linalg.norm(center)
    cluster = center + rng.normal(scale=0.01, size=(150, 8)).astype(np.float32)
    cluster /= np.linalg.norm(cluster, axis=1, keepdims=True)
    far = rng.standard_normal((20, 8)).astype(np.float32)
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    vectors = np.vstack([cluster, far])

    index = Index.from_vectors_and_items(
        vectors, [[{"text": str(i)}] for i in range(len(vectors))], backend_type=Backend.USEARCH
    )

    # Single capped query (len == 1 hitting >= NEIGHBORS_PER_QUERY retry)
    single_res = index.query_threshold(cluster[:1], threshold=0.95)
    assert NEIGHBORS_PER_QUERY < len(single_res[0][0]) <= len(cluster)

    # Batch with both capped rows and partial-count rows (cluster + far)
    batch_res = index.query_threshold(vectors, threshold=0.95)
    assert len(batch_res[0][0]) == len(single_res[0][0])
    assert all(len(batch_res[i][0]) == 1 for i in range(len(cluster), len(vectors)))

    # Direct multi-chunk extraction (> 512 rows) with an empty chunk (threshold=2.0 -> no cosine matches)
    q_600 = np.vstack([cluster, far, far, far])
    empty_res = index.query_threshold(q_600, threshold=2.0)
    assert len(empty_res) == len(q_600)
    assert all(len(r[0]) == 0 for r in empty_res)

    # Also test _query_usearch_threshold with a single capped query where len(capped) == 1 inside a batch of 2
    pair_q = np.vstack([cluster[:1], far[:1]])
    pair_res = _query_usearch_threshold(index.backend, index.vectors, pair_q, 0.95)  # type: ignore[arg-type]
    assert len(pair_res[0][0]) == len(single_res[0][0])
    assert len(pair_res[1][0]) == 1


def test_query_threshold_usearch_raw_matches_without_counts_and_basic_int_normalize() -> None:
    """Exercise USearch extraction without counts and non-float query normalization."""
    # Directly exercise _extract_usearch_matches with counts=None and with partial valid_counts < k_eff
    keys_2d = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint64)
    dists_2d = np.array([[0.0, 0.05, 0.9], [0.0, 0.8, 0.9]], dtype=np.float32)
    extracted, m_counts = _extract_usearch_matches(keys_2d, dists_2d, None, 0.1, None, None)
    assert [list(k) for k, _ in extracted] == [[0, 1], [2]]
    assert m_counts.tolist() == [2, 1]

    # Partial valid_counts (< k_eff) must ignore trailing sentinel slots even when distances <= dist_thr.
    partial_dists = np.array([[0.0, 0.05, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    partial_extracted, partial_counts = _extract_usearch_matches(
        keys_2d, partial_dists, np.array([2, 1], dtype=np.intp), 0.1, None, None
    )
    assert [list(k) for k, _ in partial_extracted] == [[0, 1], [2]]
    assert partial_counts.tolist() == [2, 1]

    # Exercise _normalize_queries with int32 input (including zero row).
    int_vecs = np.array([[3, 4], [0, 0]], dtype=np.int32)
    normed = _normalize_queries(int_vecs)
    assert np.allclose(normed[0], [0.6, 0.8])
    assert np.allclose(normed[1], [0.0, 0.0])

    # Test generic fallback with capped retry (>= NEIGHBORS_PER_QUERY) and threshold=1.0
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)

    class CappedMockBackend:
        def __init__(self) -> None:
            self.calls: list[tuple[float, int]] = []

        def threshold(self, vectors: np.ndarray, threshold: float, max_k: int) -> QueryResult:
            self.calls.append((threshold, max_k))
            n = NEIGHBORS_PER_QUERY if max_k == NEIGHBORS_PER_QUERY else NEIGHBORS_PER_QUERY + 5
            idx = np.arange(n, dtype=np.intp)
            dist = np.zeros(n, dtype=np.float32)
            return [(idx, dist) for _ in range(len(vectors))]

    mock = CappedMockBackend()
    mock_index = Index(vectors=vecs, items=[[{"text": str(i)}] for i in range(3)], backend=mock)  # type: ignore[arg-type]
    out = mock_index.query_threshold(vecs[:2], threshold=1.0)
    assert len(out[0][0]) == NEIGHBORS_PER_QUERY + 5
    assert len(mock.calls) == 2  # initial batch + capped retry batch
    assert mock.calls[0][0] > 0.0  # float32 tolerance applied at threshold=1.0

    # Verify _query_basic_threshold empty-ref fast exit
    basic_index = Index.from_vectors_and_items(vecs, [[{"text": str(i)}] for i in range(3)], backend_type="basic")
    basic_index.backend._vectors = np.empty((0, 2), dtype=np.float32)
    assert len(_query_basic_threshold(basic_index.backend, vecs[:1], 0.9)[0][0]) == 0  # type: ignore[arg-type]
