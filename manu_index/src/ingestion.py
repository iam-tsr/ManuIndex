from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .datastore import DataStore


def ingest_document(
    *,
    document: str,
    metadata: dict[str, Any] | None,
    chunk_size_chars: int,
    summarize: Callable[[str], str],
    embeddings: Embeddings,
    datastore: DataStore,
) -> str:
    if not isinstance(document, str):
        raise TypeError("document must be text")
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")

    doc_id = uuid4().hex[:6]
    doc_metadata = dict(metadata or {})
    doc_metadata.setdefault("source", "unknown")
    if "created_at" not in doc_metadata:
        doc_metadata["created_at"] = datetime.now()

    # Prefer paragraph, line, and word boundaries; bound unbroken text too.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_chars,
        chunk_overlap=0,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_text(document)
    summary = summarize(document)
    summary_vector = embeddings.embed_query(summary)
    chunk_vectors = embeddings.embed_documents(chunks) if chunks else []
    records = [
        {"doc_id": doc_id, "chunk_index": index, "text": text, "vector": vector}
        for index, (text, vector) in enumerate(zip(chunks, chunk_vectors, strict=True))
    ]
    datastore.add_document(doc_id, summary, summary_vector, doc_metadata, records)
    return doc_id
