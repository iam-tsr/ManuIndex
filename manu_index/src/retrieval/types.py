from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class IndexedChunk:
    doc_id: str
    chunk_index: int
    text: str
    vector: Sequence[float] | None = None

    @property
    def key(self) -> tuple[str, int]:
        return self.doc_id, self.chunk_index


@dataclass
class ScoredChunk:
    chunk: IndexedChunk
    score: float
