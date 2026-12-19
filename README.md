![ManuIndex](assets/banner.png)

# ManuIndex

ManuIndex studies two parts of document question answering: preserving evidence when parsing PDFs and finding that evidence with graph-based retrieval for retrieval-augmented generation (GRAG).

## Research problem

Evidence for an answer can be spread across several document chunks. With only five chunks passed to the model, the retriever has to surface the right pieces and leave out irrelevant context. We compare two GRAG designs, **OG** and **Shadow**, against hierarchical RAG on retrieval quality, latency, answer correctness, and groundedness.

## GRAG Parser

The [GRAG Parser](https://github.com/iam-tsr/pymupdf4llm-tsr) is a PyMuPDF4LLM fork that converts PDFs to layout-aware Markdown for indexing. Native text extraction can miss evidence in scanned regions, charts, and complex tables. The parser applies OCR where needed and uses a vision-language model to turn visual content into structured Markdown while preserving the document's reading order.

## Preliminary benchmarks

![Preliminary benchmark comparison of hierarchical RAG, OG, and Shadow](assets/pre-grag-benchmarks.png)

Shadow had the highest answer correctness (**68.5%**) and the lowest mean retrieval latency (**0.135 s**, versus **0.518 s** for OG). Hierarchical RAG had the lowest P95 latency (**0.150 s**), and OG scored highest on groundedness (**74%**).

These are single-run, model-judged results. All methods used the same questions, retrieved five chunks per query, and used Qwen2.5-3B-Instruct for generation and judging. Retrieval timing excludes ingestion, generation, and judging. [Benchmark table source](https://github.com/iam-tsr/grag-benchmark).
