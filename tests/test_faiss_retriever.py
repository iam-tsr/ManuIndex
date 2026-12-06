import unittest

from manu_index.src.retrieval import FaissRetriever, IndexedChunk


class FaissRetrieverTests(unittest.TestCase):
    def test_mmr_prefers_closer_chunk_when_redundancy_is_equal(self) -> None:
        retriever = FaissRetriever([
            IndexedChunk(doc_id="doc", chunk_index=0, text="exact", vector=[1.0, 0.0]),
            IndexedChunk(doc_id="doc", chunk_index=1, text="near", vector=[1.0, 1.0]),
            IndexedChunk(doc_id="doc", chunk_index=2, text="far", vector=[1.0, 2.0]),
        ])

        results = retriever.search(query_vector=[1.0, 0.0], top_k=2)

        self.assertEqual([result.chunk.text for result in results], ["exact", "near"])
