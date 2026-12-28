from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi


_TOKEN_PATTERN = re.compile(r"\b\w+\b")


class BM25Retriever:
    def __init__(self, passages: Sequence[str]):
        self.passages = passages
        tokenized_passages = [_tokenize(passage) for passage in passages]
        self.index = BM25Okapi(tokenized_passages) if any(tokenized_passages) else None

    def search(self, query: str, *, max_results: int) -> list[str]:
        return [self.passages[index] for index in self.rank_indices(query, max_results=max_results)]

    def rank_indices(self, query: str, *, max_results: int) -> list[int]:
        if self.index is None or max_results <= 0:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)
        count = min(max_results, len(scores))
        best_indices = np.argpartition(scores, -count)[-count:]
        best_indices = best_indices[np.argsort(scores[best_indices])[::-1]]
        return [int(index) for index in best_indices if scores[index] > 0]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())
