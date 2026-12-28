from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from langchain_core.embeddings import Embeddings

from ..datastore import DataStore
from .bm25_retriever import BM25Retriever
from .faiss_retriever import FaissRetriever
from .types import IndexedChunk, ScoredChunk


def retrieve_passages(
    *,
    query: str,
    max_results: int,
    max_routed_documents: int,
    dense_candidates_per_document: int,
    mmr_relevance_weight: float,
    neighbor_radius: int,
    embeddings: Embeddings,
    datastore: DataStore,
) -> list[str]:
    for name, value in (
        ("max_results", max_results),
        ("max_routed_documents", max_routed_documents),
        ("dense_candidates_per_document", dense_candidates_per_document),
        ("neighbor_radius", neighbor_radius),
    ):
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
    if not 0 <= mmr_relevance_weight <= 1:
        raise ValueError("mmr_relevance_weight must be between 0 and 1")
    if not max_results or not max_routed_documents:
        return []

    query_vector = embeddings.embed_query(query)
    doc_ids = _route_documents(datastore, query_vector, max_routed_documents)
    if not doc_ids:
        return []

    chunks = [
        IndexedChunk(
            doc_id=record["doc_id"],
            chunk_index=int(record["chunk_index"]),
            text=record["text"],
            vector=record.get("vector"),
        )
        for record in datastore.get_document_chunks(doc_ids)
    ]
    candidate_count = max(max_results, dense_candidates_per_document * len(doc_ids))
    candidates = FaissRetriever(chunks).search(
        query_vector,
        candidate_count=candidate_count,
        mmr_relevance_weight=mmr_relevance_weight,
    )
    windows = _expand_passages(candidates, chunks, neighbor_radius)
    if len(windows) > max_results:
        window_texts = ["\n".join(chunk.text for chunk in window) for window in windows]
        order = BM25Retriever(window_texts).rank_indices(query, max_results=len(windows))
    else:
        order = range(len(windows))

    passages: list[str] = []
    used: set[tuple[str, int]] = set()
    for index in order:
        texts = []
        for chunk in windows[index]:
            key = chunk.key
            if key not in used:
                used.add(key)
                texts.append(chunk.text)
        if texts:
            passages.append("\n".join(texts))
            if len(passages) == max_results:
                break
    return passages


def _route_documents(
    datastore: DataStore,
    query_vector: Sequence[float],
    max_routed_documents: int,
) -> list[str]:
    records = [record for record in datastore.get_route_meta() if record.get("summary_vector")]
    if not records:
        return []

    summary_vectors = np.asarray([record["summary_vector"] for record in records], dtype=np.float32)
    scores = summary_vectors @ np.asarray(query_vector, dtype=np.float32)
    count = min(max_routed_documents, len(records))
    best_indices = np.argpartition(scores, -count)[-count:]
    best_indices = best_indices[np.argsort(scores[best_indices])[::-1]]
    return [records[index]["doc_id"] for index in best_indices]


def _expand_passages(
    candidates: list[ScoredChunk],
    chunks: list[IndexedChunk],
    radius: int,
) -> list[list[IndexedChunk]]:
    if not radius or not candidates:
        return [[result.chunk] for result in candidates]

    chunks_by_key = {chunk.key: chunk for chunk in chunks}
    windows = []
    for result in candidates:
        chunk = result.chunk
        window = _neighbor_chunks(chunks_by_key, chunk, radius, step=-1)
        window.reverse()
        window.append(chunk)
        window.extend(_neighbor_chunks(chunks_by_key, chunk, radius, step=1))
        windows.append(window)
    return windows


def _neighbor_chunks(
    chunks_by_key: dict[tuple[str, int], IndexedChunk],
    chunk: IndexedChunk,
    radius: int,
    *,
    step: int,
) -> list[IndexedChunk]:
    neighbors = []
    for distance in range(1, radius + 1):
        neighbor = chunks_by_key.get((chunk.doc_id, chunk.chunk_index + distance * step))
        if neighbor is None:
            break
        neighbors.append(neighbor)
    return neighbors
