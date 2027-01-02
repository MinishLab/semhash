from __future__ import annotations

from typing import Any

import numpy as np
from vicinity import Backend
from vicinity.backends import AbstractBackend, get_backend_class
from vicinity.backends.basic import CosineBasicBackend
from vicinity.backends.usearch import UsearchBackend
from vicinity.datatypes import SingleQueryResult

from semhash.utils import MAX_NEIGHBORS, NEIGHBORS_PER_QUERY, Neighbors

DictItem = list[dict[str, str]]

_USEARCH_EXTRACT_CHUNK = 512
_BASIC_TILE_SIZE = 512
_FLOAT32_EPS = float(np.finfo(np.float32).eps)
_FLOAT64_EPS = float(np.finfo(np.float64).eps)


def _distance_threshold(threshold: float, dtype: np.dtype[Any] = np.dtype(np.float32)) -> float:
    """Convert a cosine similarity threshold into an inclusive cosine distance bound."""
    if threshold != 1.0:
        return float(1.0 - threshold)
    if dtype == np.float64:
        return 64.0 * _FLOAT64_EPS
    return 4.0 * _FLOAT32_EPS


def _normalize_queries(batch: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D batch of query vectors, leaving zero vectors at zero."""
    if batch.dtype in (np.float32, np.float64):
        norms = np.sqrt(np.einsum("ij,ij->i", batch, batch))
    else:
        norms = np.linalg.norm(batch, axis=-1)
    return batch / np.where(norms == 0, 1.0, norms)[:, None]


def _extract_usearch_matches(
    keys: np.ndarray,
    dists: np.ndarray,
    counts: np.ndarray | None,
    dist_thr: float,
    query_is_zero: np.ndarray | None,
    index_is_zero: np.ndarray | None,
) -> tuple[list[Neighbors], np.ndarray]:
    """Filter and convert USearch matches into per-query (indices, similarities) pairs and match counts."""
    if keys.ndim == 1:
        mask = dists <= dist_thr
        if query_is_zero is not None and index_is_zero is not None and query_is_zero[0]:
            mask &= ~index_is_zero[keys]
        res = [(keys[mask].astype(np.intp), np.float32(1.0) - dists[mask])]
        return res, np.array([len(res[0][0])], dtype=np.intp)

    n_q, k_eff = keys.shape
    valid_counts = np.full(n_q, k_eff, dtype=np.intp) if counts is None else np.minimum(np.atleast_1d(counts), k_eff)
    all_valid = bool(np.all(valid_counts >= k_eff))
    col_range = None if all_valid else np.arange(k_eff)[None, :]
    empty_idx = np.empty(0, dtype=np.intp)
    empty_sim = np.empty(0, dtype=np.float32)
    dist_thr_f32 = np.float32(dist_thr)
    out: list[Neighbors] = []
    matched_counts = np.empty(n_q, dtype=np.intp)

    for s0 in range(0, n_q, _USEARCH_EXTRACT_CHUNK):
        s1 = min(s0 + _USEARCH_EXTRACT_CHUNK, n_q)
        k_c = keys[s0:s1]
        d_c = dists[s0:s1]
        if all_valid:
            m_c = d_c <= dist_thr_f32
        else:
            m_c = (col_range < valid_counts[s0:s1, None]) & (d_c <= dist_thr_f32)  # type: ignore[operator]
        if query_is_zero is not None and index_is_zero is not None and query_is_zero[s0:s1].any():
            m_c &= ~(query_is_zero[s0:s1, None] | index_is_zero[k_c])
        row_counts = m_c.sum(axis=1)
        matched_counts[s0:s1] = row_counts
        if not row_counts.any():
            out.extend([(empty_idx, empty_sim)] * (s1 - s0))
            continue
        ak = k_c[m_c].astype(np.intp)
        sims = np.float32(1.0) - d_c[m_c]
        ends = np.cumsum(row_counts)
        starts = ends - row_counts
        out.extend((ak[s:e], sims[s:e]) for s, e in zip(starts.tolist(), ends.tolist()))

    return out, matched_counts


def _query_usearch_threshold(
    backend: UsearchBackend,
    index_vectors: np.ndarray,
    vectors: np.ndarray,
    threshold: float,
) -> list[Neighbors]:
    """Query a USearch backend with inclusive cosine threshold and vectorized extraction."""
    n_items = len(backend)
    if n_items == 0:
        empty_idx = np.empty(0, dtype=np.intp)
        empty_sim = np.empty(0, dtype=np.float32)
        return [(empty_idx, empty_sim)] * len(vectors)

    dist_thr = _distance_threshold(threshold, np.dtype(np.float32))
    query_is_zero = ~np.any(vectors, axis=1) if threshold == 1.0 else None
    index_is_zero = ~np.any(index_vectors, axis=1) if (query_is_zero is not None and query_is_zero.any()) else None

    def _search_batch(q_vecs: np.ndarray, max_k: int) -> tuple[list[Neighbors], np.ndarray]:
        matches = backend.index.search(q_vecs, min(max_k, n_items))
        if len(q_vecs) == 1:
            return _extract_usearch_matches(
                matches.keys, matches.distances, None, dist_thr, query_is_zero, index_is_zero
            )
        keys = np.atleast_2d(matches.keys)
        dists = np.atleast_2d(matches.distances)
        raw_counts = getattr(matches, "counts", None)
        return _extract_usearch_matches(keys, dists, raw_counts, dist_thr, query_is_zero, index_is_zero)

    neighbors, matched_counts = _search_batch(vectors, NEIGHBORS_PER_QUERY)
    if NEIGHBORS_PER_QUERY < n_items:
        capped = np.flatnonzero(matched_counts >= NEIGHBORS_PER_QUERY)
        if len(capped):
            extra, _ = _search_batch(vectors[capped], MAX_NEIGHBORS)
            for idx_i, res in zip(capped.tolist(), extra):
                neighbors[idx_i] = res
    return neighbors


def _query_basic_threshold(
    backend: CosineBasicBackend,
    vectors: np.ndarray,
    threshold: float,
) -> list[Neighbors]:
    """Query a CosineBasicBackend using tiled BLAS SGEMM and vectorized match extraction."""
    ref_vecs = backend._vectors
    if len(ref_vecs) == 0:
        empty_idx = np.empty(0, dtype=np.intp)
        empty_sim = np.empty(0, dtype=np.float32)
        return [(empty_idx, empty_sim)] * len(vectors)

    dist_thr = _distance_threshold(threshold, vectors.dtype)
    ref_t = np.ascontiguousarray(ref_vecs.T) if len(vectors) > len(ref_vecs) // 4 else ref_vecs.T
    empty_idx = np.empty(0, dtype=np.intp)
    empty_sim = np.empty(0, dtype=np.float32)
    out: list[Neighbors] = []

    for s0 in range(0, len(vectors), _BASIC_TILE_SIZE):
        batch = vectors[s0 : s0 + _BASIC_TILE_SIZE]
        sims = _normalize_queries(batch) @ ref_t
        sim_thr: Any = np.float32(1.0 - dist_thr) if sims.dtype == np.float32 else (1.0 - dist_thr)
        rows, cols = np.nonzero(sims >= sim_thr)
        if len(rows) == 0:
            out.extend([(empty_idx, empty_sim)] * len(sims))
            continue
        all_keys = cols.astype(np.intp, copy=False)
        all_sims = sims[rows, cols]
        row_counts = np.bincount(rows, minlength=len(sims))
        ends = np.cumsum(row_counts)
        starts = ends - row_counts
        out.extend((all_keys[s:e], all_sims[s:e]) for s, e in zip(starts.tolist(), ends.tolist()))

    return out


class Index:
    def __init__(self, vectors: np.ndarray, items: list[DictItem], backend: AbstractBackend) -> None:
        """
        An index that maps vectors to items.

        This index has an efficient backend for querying, but also explicitly stores the vectors in memory.

        :param vectors: The vectors of the items.
        :param items: The items in the index. This is a list of lists. Each sublist contains one or more dictionaries
            that represent records. These records are exact duplicates of each other.
        :param backend: The backend to use for querying.
        """
        self.items = items
        self.backend = backend
        self.vectors = vectors

    @classmethod
    def from_vectors_and_items(
        cls, vectors: np.ndarray, items: list[DictItem], backend_type: Backend | str, **kwargs: Any
    ) -> Index:
        """
        Load the index from vectors and items.

        :param vectors: The vectors of the items.
        :param items: The items in the index.
        :param backend_type: The type of backend to use.
        :param **kwargs: Additional arguments to pass to the backend.
        :return: The index.
        """
        backend_class = get_backend_class(backend_type)
        arguments = backend_class.argument_class(**kwargs)
        backend = backend_class.from_vectors(vectors, **arguments.dict())

        return cls(vectors, items, backend)

    def query_threshold(self, vectors: np.ndarray, threshold: float) -> list[Neighbors]:
        """
        Query the index with a threshold.

        :param vectors: The vectors to query.
        :param threshold: The similarity threshold.
        :return: Arrays of group indices and cosine similarity scores for each query.
        """
        if len(vectors) == 0:
            return []
        if isinstance(self.backend, UsearchBackend):
            return _query_usearch_threshold(self.backend, self.vectors, vectors, threshold)
        if isinstance(self.backend, CosineBasicBackend):
            return _query_basic_threshold(self.backend, vectors, threshold)

        dist_thr = _distance_threshold(threshold, vectors.dtype)
        neighbors = [
            (indices, 1 - distances)
            for indices, distances in self.backend.threshold(vectors, threshold=dist_thr, max_k=NEIGHBORS_PER_QUERY)
        ]
        # Query rows that hit the limit again with a larger one, so dense clusters rarely need a brute-force fallback.
        if capped := [i for i, (indices, _) in enumerate(neighbors) if len(indices) >= NEIGHBORS_PER_QUERY]:
            results = self.backend.threshold(vectors[capped], threshold=dist_thr, max_k=MAX_NEIGHBORS)
            for i, (indices, distances) in zip(capped, results):
                neighbors[i] = (indices, 1 - distances)
        return neighbors

    def query_top_k(self, vectors: np.ndarray, k: int, vectors_are_in_index: bool) -> list[SingleQueryResult]:
        """
        Query the index with a top-k.

        :param vectors: The vectors to query.
        :param k: Maximum number of top-k records to keep.
        :param vectors_are_in_index: Whether the vectors are in the index. If this is set to True, we retrieve k + 1
            records, and do not consider the first one, as it is the query vector itself.
        :return: The query results. Each result is a tuple where the first element is the list of neighbor records,
                 and the second element is a NumPy array of cosine similarity scores.
        """
        results = []
        offset = int(vectors_are_in_index)
        for x, y in self.backend.query(vectors=vectors, k=k + offset):
            # Convert returned distances to cosine similarities.
            similarities = 1 - y[offset:]
            results.append((x[offset:], similarities))
        return results
