from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from .datastore import DataStore, LocalDataStore
from .ingestion import ingest_document
from .retrieval.pipeline import retrieve_passages
from .summary import DocumentSummary


class ManuIndex:
    """Index document text and retrieve passages from a datastore.

    Args:
        api_key: Credential for the OpenAI-compatible summarization endpoint.
        model_name: Model used to generate document summaries at ingestion.
        base_url: Base URL of the summarization endpoint.
        embeddings: Model used to embed summaries, chunks, and queries. Use
            the same model for ingestion and search on an existing index.
        datastore: SQLite filename or path, or an existing datastore instance.
            Defaults to ``"manu_store"`` in the current working directory.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str,
        embeddings: Embeddings,
        datastore: str | Path | DataStore = "manu_store",
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        self.embeddings = embeddings
        self.datastore = LocalDataStore(datastore) if isinstance(datastore, (str, Path)) else datastore

    def add_document(
        self,
        document: str,
        metadata: dict[str, Any] | None = None,
        *,
        chunk_size_chars: int = 150,
    ) -> str:
        """Index extracted text.

        Args:
            document: Plain text or Markdown, not a file path.
            metadata: Optional document attributes. Missing ``source`` and
                ``created_at`` fields default to ``"unknown"`` and the current time.
            chunk_size_chars: Maximum stored chunk length in characters. Must be
                positive. Defaults to 150. Adjacent chunks do not overlap.

        Returns:
            The generated document ID.
        """
        return ingest_document(
            document=document,
            metadata=metadata,
            chunk_size_chars=chunk_size_chars,
            summarize=self._create_summary,
            embeddings=self.embeddings,
            datastore=self.datastore,
        )

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        max_routed_documents: int = 5,
        dense_candidates_per_document: int = 5,
        mmr_relevance_weight: float = 0.8,
        neighbor_radius: int = 1,
    ) -> list[str]:
        """Retrieve passages from the best-matching documents.

        Args:
            query: Text describing the information to retrieve.
            max_results: Maximum passages to return. Defaults to 5. Zero skips search.
            max_routed_documents: Maximum documents selected by summary similarity.
                Defaults to 5. Zero skips search.
            dense_candidates_per_document: Multiplier for the global candidate budget,
                not a per-document quota. Defaults to 5. The budget is the larger of
                ``max_results`` and this multiplier times the number of documents
                actually routed. Zero uses ``max_results``.
            mmr_relevance_weight: Dense selection tradeoff from 0 (favor diversity
                after the first match) to 1 (favor vector relevance only).
                Defaults to 0.8.
            neighbor_radius: Maximum adjacent chunks to include on each side of
                a match, within the same document. Defaults to 1. Zero disables
                expansion.

        Returns:
            Up to ``max_results`` passage strings. Lexical reranking can return fewer.

        Raises:
            ValueError: If a count is negative or the relevance weight is outside [0, 1].
        """
        return retrieve_passages(
            query=query,
            max_results=max_results,
            max_routed_documents=max_routed_documents,
            dense_candidates_per_document=dense_candidates_per_document,
            mmr_relevance_weight=mmr_relevance_weight,
            neighbor_radius=neighbor_radius,
            embeddings=self.embeddings,
            datastore=self.datastore,
        )

    def info(self) -> list[dict[str, Any]]:
        """Return each document's ID, summary, and metadata (not its vector)."""
        return [
            {
                "doc_id": record["doc_id"],
                "summary": record.get("summary"),
                "metadata": record.get("metadata", {}),
            }
            for record in self.datastore.get_route_meta()
        ]

    def delete(self, doc_id: str) -> None:
        """Remove a document and its chunks from the datastore.

        Args:
            doc_id: Document ID returned by ``add_document`` or listed by ``info``.
        """
        self.datastore.delete_document(doc_id)

    def clear(self) -> None:
        """Delete all indexed documents from the datastore."""
        self.datastore.clear()

    def _create_summary(self, document: str) -> str:
        return DocumentSummary(
            document=document,
            api_key=self.api_key,
            base_url=self.base_url,
            model_name=self.model_name,
        ).summarize()
