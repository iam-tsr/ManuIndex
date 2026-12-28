from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings

from manu_index import LocalDataStore, ManuIndex


class StaticEmbedder(Embeddings):
    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in documents]


class SummarylessManuIndex(ManuIndex):
    def _create_summary(self, document: str) -> str:
        return document


class ManuIndexLocalDataStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "manu_index.sqlite3"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def make_index(self) -> tuple[LocalDataStore, ManuIndex]:
        store = LocalDataStore(self.db_path)
        index = SummarylessManuIndex(
            "", "", "",
            embeddings=StaticEmbedder(),
            datastore=store,
        )
        return store, index

    def test_default_datastore_persists_to_manu_store(self) -> None:
        previous_directory = Path.cwd()
        os.chdir(self.temp_dir.name)
        try:
            index = SummarylessManuIndex("", "", "", StaticEmbedder())
            store = index.datastore
            self.assertIsInstance(store, LocalDataStore)
            with store:
                doc_id = index.add_document("default store passage")

            with LocalDataStore(Path(self.temp_dir.name) / "manu_store") as reopened:
                self.assertEqual(
                    reopened.get_document_chunks([doc_id])[0]["text"],
                    "default store passage",
                )
        finally:
            os.chdir(previous_directory)

    def test_custom_datastore_filename_and_path(self) -> None:
        for name in ("research.sqlite3", "notes.sqlite3"):
            path = Path(self.temp_dir.name) / name
            datastore = str(path) if name == "research.sqlite3" else path
            with self.subTest(datastore=datastore):
                index = SummarylessManuIndex("", "", "", StaticEmbedder(), datastore=datastore)
                store = index.datastore
                self.assertIsInstance(store, LocalDataStore)
                with store:
                    doc_id = index.add_document(name)

                with LocalDataStore(path) as reopened:
                    self.assertEqual(reopened.get_document_chunks([doc_id])[0]["text"], name)

    def test_add_search_delete_and_clear_use_local_storage(self) -> None:
        store, index = self.make_index()
        try:
            doc_id = index.add_document(
                "alpha beta retrieval document",
                metadata={"title": "Alpha"},
            )
            self.assertEqual(index.info(), [
                {
                    "doc_id": doc_id,
                    "summary": "alpha beta retrieval document",
                    "metadata": {
                        "title": "Alpha",
                        "source": "unknown",
                        "created_at": index.info()[0]["metadata"]["created_at"],
                    },
                }
            ])

            results = index.search("alpha", max_results=1)
            self.assertEqual(results, ["alpha beta retrieval document"])

            index.delete(doc_id)
            self.assertEqual(index.info(), [])
            self.assertEqual(index.search("alpha"), [])

            index.add_document("clear me", metadata={})
            index.clear()
            self.assertEqual(index.info(), [])
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
