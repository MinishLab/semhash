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
        :param vectors_are_in_index: Whether the vectors are the indexed vectors, in index order. If this is set to
            True, we retrieve k + 1 records, and exclude each query vector from its own results.
        :return: The query results. Each result is a tuple where the first element is the list of neighbor records,
                 and the second element is a NumPy array of cosine similarity scores.
        """
        results = []
        neighbors = self.backend.query(vectors=vectors, k=k + int(vectors_are_in_index))
        for i, (vector, (indices, distances)) in enumerate(zip(vectors, neighbors)):
            similarities = 1 - distances if vector.any() else np.zeros_like(distances)
            if vectors_are_in_index:
                is_other = indices != i
                indices, similarities = indices[is_other][:k], similarities[is_other][:k]
            results.append((indices, similarities))
        return results
