import unittest

from langchain_core.embeddings import Embeddings

from manu_index import LocalDataStore, ManuIndex


class ChunkingEmbeddings(Embeddings):
    def embed_query(self, text: str) -> list[float]:
        return [1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]


class LocalSummaryIndex(ManuIndex):
    def _create_summary(self, document: str) -> str:
        return "A local document summary."


class ChunkingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LocalDataStore(":memory:")
        self.addCleanup(self.store.close)
        self.index = LocalSummaryIndex(
            "", "", "", ChunkingEmbeddings(), self.store,
        )

    def test_unbroken_text_is_split_into_bounded_nonoverlapping_chunks(self) -> None:
        doc_id = self.index.add_document("abcdefghij", chunk_size_chars=4)

        self.assertEqual(
            [(chunk["chunk_index"], chunk["text"]) for chunk in self.store.get_document_chunks([doc_id])],
            [(0, "abcd"), (1, "efgh"), (2, "ij")],
        )

    def test_nonpositive_chunk_size_does_not_index_a_document(self) -> None:
        for chunk_size in (0, -1):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaisesRegex(ValueError, "chunk_size_chars"):
                    self.index.add_document("text", chunk_size_chars=chunk_size)
        self.assertEqual(self.index.info(), [])

    def test_wrong_number_of_embeddings_does_not_store_partial_document(self) -> None:
        class MissingEmbedding(ChunkingEmbeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return super().embed_documents(texts[:-1])

        self.index.embeddings = MissingEmbedding()
        with self.assertRaises(ValueError):
            self.index.add_document("abcdefgh", chunk_size_chars=4)

        self.assertEqual(self.index.info(), [])

    def test_blank_text_has_routing_metadata_but_no_passages(self) -> None:
        doc_id = self.index.add_document("  \n\n  ")

        self.assertEqual(self.index.info()[0]["doc_id"], doc_id)
        self.assertEqual(self.store.get_document_chunks([doc_id]), [])
        self.assertEqual(self.index.search("summary"), [])
