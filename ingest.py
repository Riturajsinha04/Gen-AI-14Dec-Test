import re
import chromadb
import pymupdf
from sentence_transformers import SentenceTransformer

import config

_HEADER_FOOTER_PATTERNS = [
    re.compile(r"^\s*Document Page \d+ of \d+\s*$"),
    re.compile(r"^\s*Page \d+ of \d+\s*\|\s*Confidential Assessment Corpus - Do Not Distribute\s*$"),
    re.compile(
        r"^\s*Compendium of Classical Statecraft & Philosophy: Arthashastra & Gita Selections - Official Referen.*$"
    ),
]


def clean_page_text(raw_text: str) -> str:
    """Strip repeated header and footer lines from a single page's extracted text."""
    kept_lines = []
    for line in raw_text.splitlines():
        if any(pattern.match(line) for pattern in _HEADER_FOOTER_PATTERNS):
            continue
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Find a clean boundary (paragraph, newline, sentence, or space) near target_end."""
    min_split = start + (target_end - start) // 2
    window = text[min_split:target_end]

    # Prefer paragraph break
    idx = window.rfind("\n\n")
    if idx != -1:
        return min_split + idx + 2

    # Next prefer newline
    idx = window.rfind("\n")
    if idx != -1:
        return min_split + idx + 1

    # Next prefer sentence boundary
    sentence_matches = list(re.finditer(r"[.!?](?:\s|$)", window))
    if sentence_matches:
        return min_split + sentence_matches[-1].end()

    # Fallback to whitespace
    idx = window.rfind(" ")
    if idx != -1:
        return min_split + idx + 1

    return target_end


def chunk_page_text(text: str, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split single-page text into overlapping chunks without crossing page boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    n = len(text)
    start = 0

    while start < n:
        target_end = min(start + chunk_size, n)
        if target_end == n:
            chunk = text[start:n].strip()
            if chunk:
                chunks.append(chunk)
            break

        split_end = _find_split_point(text, start, target_end)
        if split_end <= start:
            split_end = target_end

        chunk = text[start:split_end].strip()
        if chunk:
            chunks.append(chunk)

        next_start = max(start + 1, split_end - overlap)
        if next_start < split_end and next_start > 0 and not text[next_start - 1].isspace():
            ws = text.find(" ", next_start, split_end)
            if ws != -1:
                next_start = ws + 1
        start = next_start

    return chunks


def load_and_chunk_pdf(pdf_path: str = config.PDF_PATH) -> list[dict]:
    """Load PDF page by page, clean headers/footers, and return chunk dicts."""
    doc = pymupdf.open(pdf_path)
    all_chunks: list[dict] = []

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        raw_text = doc[page_idx].get_text("text")
        cleaned = clean_page_text(raw_text)
        page_chunks = chunk_page_text(cleaned)

        for chunk_idx, chunk_text in enumerate(page_chunks):
            chunk_id = f"p{page_num}_c{chunk_idx}"
            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "page": page_num,
                        "chunk_id": chunk_id,
                    },
                }
            )

    doc.close()
    return all_chunks


def ingest(
    pdf_path: str = config.PDF_PATH,
    chroma_dir: str = config.CHROMA_DIR,
    collection_name: str = config.COLLECTION_NAME,
) -> chromadb.Collection:
    """Ingest PDF chunks into persistent ChromaDB, skipping embedding if already populated."""
    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    existing_count = collection.count()
    if existing_count > 0:
        print(
            f"Collection '{collection_name}' already exists with {existing_count} documents. "
            "Reusing existing embeddings (skipping re-embedding)."
        )
        return collection

    chunks = load_and_chunk_pdf(pdf_path)
    if not chunks:
        raise ValueError(f"No chunks extracted from PDF: {pdf_path}")

    print(f"Extracted {len(chunks)} chunks from '{pdf_path}'. Generating embeddings with '{config.EMBEDDING_MODEL}'...")
    embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings,
    )
    print(f"Stored {collection.count()} chunks in persistent ChromaDB at '{chroma_dir}'.")
    return collection


if __name__ == "__main__":
    ingest()
