from __future__ import annotations

import unittest

from langchain_core.embeddings import Embeddings

from manu_index import LocalDataStore, ManuIndex


class QueryEmbeddings(Embeddings):
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("search must not embed documents")


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LocalDataStore(":memory:")
        self.addCleanup(self.store.close)
        self.index = ManuIndex(
            "", "", "", QueryEmbeddings(), self.store,
        )

    def add_document(
        self,
        doc_id: str,
        summary_vector: list[float],
        chunks: list[tuple[str, list[float]]],
    ) -> None:
        self.store.add_document(doc_id, doc_id, summary_vector, {}, [
            {"doc_id": doc_id, "chunk_index": index, "text": text, "vector": vector}
            for index, (text, vector) in enumerate(chunks)
        ])

    def test_routing_limit_filters_documents_even_when_they_have_closer_chunks(self) -> None:
        self.add_document("best-summary", [1.0, 0.0], [("first document", [0.5, 0.0])])
        self.add_document("other-summary", [0.0, 1.0], [("second document", [1.0, 0.0])])

        self.assertEqual(self.index.search("query", max_routed_documents=1), ["first document"])
        self.assertEqual(
            self.index.search("query", max_routed_documents=2),
            ["second document", "first document"],
        )

    def test_candidate_budget_scales_with_routed_documents_and_allows_lexical_reranking(self) -> None:
        self.add_document("primary", [1.0, 0.0], [
            ("setup overview", [1.0, 0.0]),
            ("installation steps", [0.9, 0.0]),
            ("needle instructions", [0.4, 0.0]),
        ])
        self.add_document("secondary", [0.0, 1.0], [("troubleshooting tips", [0.8, 0.0])])

        def search_with_budget(multiplier: int) -> list[str]:
            return self.index.search(
                "needle",
                max_results=1,
                max_routed_documents=2,
                dense_candidates_per_document=multiplier,
                mmr_relevance_weight=1,
                neighbor_radius=0,
            )

        self.assertEqual(search_with_budget(0), ["setup overview"])
        self.assertEqual(search_with_budget(1), [])
        self.assertEqual(search_with_budget(2), ["needle instructions"])

    def test_radius_expands_in_document_order_without_crossing_documents(self) -> None:
        self.add_document("ordered", [1.0, 0.0], [
            ("start", [-1.0, 0.0]),
            ("middle", [1.0, 0.0]),
            ("end", [0.0, 0.0]),
            ("after", [0.5, 0.0]),
        ])
        self.add_document("unrelated", [0.0, 1.0], [("not a neighbor", [-1.0, 0.0])])

        def search_with_radius(radius: int) -> list[str]:
            return self.index.search(
                "query", max_results=1, dense_candidates_per_document=0, neighbor_radius=radius,
            )

        self.assertEqual(search_with_radius(0), ["middle"])
        self.assertEqual(search_with_radius(1), ["start\nmiddle\nend"])
        self.assertEqual(search_with_radius(2), ["start\nmiddle\nend\nafter"])

    def test_neighbor_windows_keep_new_evidence_and_deduplicate_only_shared_chunks(self) -> None:
        self.add_document("ordered", [1.0, 0.0], [
            ("start", [1.0, 0.0]),
            ("middle", [0.5, 0.0]),
            ("end", [0.0, 0.0]),
        ])
        self.add_document("copy", [0.0, 1.0], [("start\nmiddle", [-1.0, 0.0])])

        self.assertEqual(self.index.search("query", mmr_relevance_weight=1), [
            "start\nmiddle", "end", "start\nmiddle",
        ])

    def test_reranking_assigns_overlap_to_the_best_window_and_skips_covered_windows(self) -> None:
        self.add_document("ordered", [1.0, 0.0], [
            ("anchor", [1.0, 0.0]),
            ("bridge", [0.9, 0.0]),
            ("needle needle", [0.8, 0.0]),
            ("filler", [0.7, 0.0]),
            ("tail needle", [0.6, 0.0]),
        ])
        self.add_document("other", [0.0, 1.0], [
            ("unrelated note", [0.5, 0.0]),
            ("another unrelated note", [0.4, 0.0]),
            ("unrelated appendix", [0.3, 0.0]),
            ("unrelated bibliography", [0.2, 0.0]),
            ("unrelated glossary", [0.1, 0.0]),
            ("unrelated index", [0.0, 0.0]),
        ])

        self.assertEqual(
            self.index.search("anchor bridge needle", max_results=2, mmr_relevance_weight=1),
            ["anchor\nbridge\nneedle needle", "filler"],
        )

    def test_invalid_settings_and_zero_limits_do_not_embed_query(self) -> None:
        class UnavailableEmbedder(QueryEmbeddings):
            def embed_query(self, text: str) -> list[float]:
                raise AssertionError("query must not be embedded")

        self.index.embeddings = UnavailableEmbedder()
        self.assertEqual(self.index.search("query", max_results=0), [])
        self.assertEqual(self.index.search("query", max_routed_documents=0), [])
        for settings in (
            {"max_results": -1},
            {"max_routed_documents": -1},
            {"dense_candidates_per_document": -1},
            {"neighbor_radius": -1},
            {"mmr_relevance_weight": -0.1},
            {"mmr_relevance_weight": 1.1},
            {"mmr_relevance_weight": float("nan")},
        ):
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, next(iter(settings))):
                    self.index.search("query", **settings)
