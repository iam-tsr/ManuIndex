import unittest

from manu_index.src.retrieval import FaissRetriever, IndexedChunk


class FaissRetrieverTests(unittest.TestCase):
    def test_mmr_prefers_closer_chunk_when_redundancy_is_equal(self) -> None:
        retriever = FaissRetriever([
            IndexedChunk(doc_id="doc", chunk_index=0, text="exact", vector=[1.0, 0.0]),
            IndexedChunk(doc_id="doc", chunk_index=1, text="near", vector=[1.0, 1.0]),
            IndexedChunk(doc_id="doc", chunk_index=2, text="far", vector=[1.0, 2.0]),
        ])

        results = retriever.search(query_vector=[1.0, 0.0], candidate_count=2)

        self.assertEqual([result.chunk.text for result in results], ["exact", "near"])

    def test_relevance_weight_changes_the_second_candidate(self) -> None:
        retriever = FaissRetriever([
            IndexedChunk(doc_id="doc", chunk_index=0, text="exact", vector=[1.0, 0.0]),
            IndexedChunk(doc_id="doc", chunk_index=1, text="near", vector=[0.9, 0.1]),
            IndexedChunk(doc_id="doc", chunk_index=2, text="diverse", vector=[0.0, 1.0]),
        ])

        nearest = retriever.search([1.0, 0.0], candidate_count=2, mmr_relevance_weight=1)
        diverse = retriever.search([1.0, 0.0], candidate_count=2, mmr_relevance_weight=0)

        self.assertEqual([result.chunk.text for result in nearest], ["exact", "near"])
        self.assertEqual([result.chunk.text for result in diverse], ["exact", "diverse"])
