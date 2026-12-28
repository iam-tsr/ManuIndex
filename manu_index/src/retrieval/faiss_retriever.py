from __future__ import annotations

from collections.abc import Sequence
from itertools import islice

import faiss
import numpy as np

from .types import IndexedChunk, ScoredChunk


class FaissRetriever:
    def __init__(self, chunks: Sequence[IndexedChunk]):
        self.chunks = [chunk for chunk in chunks if chunk.vector]
        self.vectors = np.asarray([chunk.vector for chunk in self.chunks], dtype=np.float32)
        self.index = None
        if self.chunks:
            self.index = faiss.IndexHNSWFlat(self.vectors.shape[1], 32)
            self.index.add(self.vectors)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        candidate_count: int,
        mmr_relevance_weight: float = 0.8,
    ) -> list[ScoredChunk]:
        if self.index is None or candidate_count <= 0:
            return []

        query = np.asarray([query_vector], dtype=np.float32)
        # Consider a wider set of vector neighbors before selecting for diversity.
        fetch_count = min(len(self.chunks), candidate_count * 4)
        distances, indices = self.index.search(query, fetch_count)
        distance_by_index = {
            int(index): float(distance)
            for index, distance in zip(indices[0], distances[0])
            if index >= 0
        }
        selected = self._select_diverse_candidates(
            distance_by_index, candidate_count, mmr_relevance_weight,
        )
        return [
            ScoredChunk(chunk=self.chunks[index], score=distance_by_index[index])
            for index in selected
        ]

    def _select_diverse_candidates(
        self,
        distance_by_index: dict[int, float],
        candidate_count: int,
        relevance_weight: float,
    ) -> list[int]:
        if not distance_by_index:
            return []
        if relevance_weight == 1 or candidate_count == 1:
            return list(islice(distance_by_index, candidate_count))

        nearest, *remaining = distance_by_index
        selected = [nearest]
        while remaining and len(selected) < candidate_count:
            best_index = remaining[0]
            best_score = float("-inf")
            for index in remaining:
                similarity_to_selected = max(
                    float(self.vectors[index] @ self.vectors[chosen]) for chosen in selected
                )
                score = (
                    -relevance_weight * distance_by_index[index]
                    - (1 - relevance_weight) * similarity_to_selected
                )
                if score > best_score:
                    best_index, best_score = index, score
            selected.append(best_index)
            remaining.remove(best_index)
        return selected
