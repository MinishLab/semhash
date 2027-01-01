from __future__ import annotations

from typing import Any

import numpy as np
from vicinity import Backend
from vicinity.backends import AbstractBackend, get_backend_class
from vicinity.datatypes import SingleQueryResult

from semhash.utils import MAX_NEIGHBORS, NEIGHBORS_PER_QUERY, Neighbors

DictItem = list[dict[str, str]]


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
        neighbors = [
            (indices, 1 - distances)
            for indices, distances in self.backend.threshold(
                vectors, threshold=1 - threshold, max_k=NEIGHBORS_PER_QUERY
            )
        ]
        # Query rows that hit the limit again with a larger one, so dense clusters rarely need a brute-force fallback.
        if capped := [i for i, (indices, _) in enumerate(neighbors) if len(indices) >= NEIGHBORS_PER_QUERY]:
            results = self.backend.threshold(vectors[capped], threshold=1 - threshold, max_k=MAX_NEIGHBORS)
            for i, (indices, distances) in zip(capped, results):
                neighbors[i] = (indices, 1 - distances)
        return neighbors

    def query_top_k(self, vectors: np.ndarray, k: int, vectors_are_in_index: bool) -> list[SingleQueryResult]:
        """
        Query the index with a top-k.

        :param vectors: The vectors to query.
        :param k: Maximum number of top-k records to keep.
        :param vectors_are_in_index: Whether the vectors are in the index. If this is set to True, we retrieve k + 1
            records, exclude the query vector's own index entry if present, and keep at most k remaining neighbors.
        :return: The query results. Each result is a tuple where the first element is the list of neighbor records,
                 and the second element is a NumPy array of cosine similarity scores.
        """
        query_is_zero = ~np.any(vectors, axis=1)
        index_is_zero = ~np.any(self.vectors, axis=1)
        results: list[SingleQueryResult] = []
        offset = int(vectors_are_in_index)
        for i, (x, y) in enumerate(self.backend.query(vectors=vectors, k=k + offset)):
            # Convert returned distances to cosine similarities.
            similarities = 1 - y
            if vectors_are_in_index:
                mask = x != i
                if not np.all(mask):
                    x = x[mask]
                    similarities = similarities[mask]
                elif len(x) > k:
                    x = x[:k]
                    similarities = similarities[:k]
            zero_mask = query_is_zero[i] | index_is_zero[x]
            if np.any(zero_mask):
                similarities[zero_mask] = 0.0
            results.append((x, similarities))
        return results
