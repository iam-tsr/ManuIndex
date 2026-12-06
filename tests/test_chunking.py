from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

def _md_split_text(text: str):
    text_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on = headers_to_split_on,
        return_each_line=False,
        strip_headers=True,
    )
    return text_splitter.split_text(text)

def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be a non-negative integer.")

    # First, split the text using the Markdown header splitter
    chunks = _md_split_text(text)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=["\n\n", "\n", " ", ""],
        # length_function=len,
    )

    return text_splitter.split_documents(chunks)

if __name__ == "__main__":
    with open("tests/sample.md", "r", encoding="utf-8") as f:
        text = f.read()
    chunk_size = 500
    chunk_overlap = 0
    chunks = _split_text(text, chunk_size, chunk_overlap)
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1}:\n{chunk}\n{'-' * 40}")