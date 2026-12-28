<h1 align="center">
  <img src="assets/banner.png" alt="ManuIndex" width="100%">
</h1>

<p align="center"><strong>High performing retrieval engine for long documents</strong></p>
<p align="center">
  <a href="https://github.com/iam-tsr/ManuIndex/stargazers"><img src="https://img.shields.io/github/stars/iam-tsr/ManuIndex?style=flat-square" alt="GitHub stars"></a>
  <a href="https://github.com/iam-tsr/ManuIndex/forks"><img src="https://img.shields.io/github/forks/iam-tsr/ManuIndex?style=flat-square" alt="GitHub forks"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
</p>
<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-search-works">How search works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="LICENSE">MIT license</a>
</p>

ManuIndex indexes plain text and Markdown in a local SQLite database. Given a question, it finds relevant documents and returns passages with surrounding context. You can display those passages directly or pass them to a language model to generate an answer.

## Quickstart

From the repository root, install the package with **Python 3.10 or later**:

```bash
python -m pip install .
```

Set `OPENAI_API_KEY` in your environment. This example sends the [sample paper](examples/sample.md) to OpenAI for summarization and embedding, then searches the local index. API usage may incur charges.

```python
import os
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from manu_index import ManuIndex

index = ManuIndex(
    api_key=os.environ["OPENAI_API_KEY"],
    model_name="gpt-4o-mini",
    base_url="https://api.openai.com/v1",
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
    datastore="manu_store",
)

paper = Path("examples/sample.md")
index.add_document(paper.read_text(encoding="utf-8"), metadata={"source": paper.name})

for passage in index.search("How does batching improve CPU inference throughput?", max_results=3):
    print(passage, end="\n\n")
```

To search again, reopen `manu_store` with the same embedding model and skip `add_document()`. Each call adds a new document.

**Working with PDFs?** Convert them to Markdown before indexing. The [PyMuPDF4LLM fork](https://github.com/iam-tsr/pymupdf4llm-tsr) preserves reading order, applies OCR where needed, and converts visual content into structured Markdown with a vision-language model.

## How search works

1. **Select documents.** ManuIndex compares the query embedding with stored document summaries to narrow the search.
2. **Find passages.** FAISS retrieves similar chunks. Maximal marginal relevance balances similarity to the query against diversity among matches.
3. **Restore context.** ManuIndex adds neighboring chunks, reranks passages with BM25 when there are more candidates than requested, and removes overlapping chunks from the results.

By default, `search()` selects up to five documents and returns up to five passages. Set `neighbor_radius=0` to retrieve only the matched chunks.

## Benchmarks

The evaluation used long documents from [RAGMix](https://huggingface.co/datasets/iam-tsr/ragmix). Retrieval metrics measure the context returned by search. Answer metrics evaluate the responses generated from that context.

| Stage | Metric | Score |
| :--- | :--- | ---: |
| Retrieval | Contextual recall | 100.00% |
| Retrieval | Contextual precision | 93.14% |
| Retrieval | Retrieval relevance | 97.14% |
| Answer | Answer correctness | 62.86% |
| Answer | Answer relevance | 91.43% |
| Answer | Groundedness | 80.00% |
