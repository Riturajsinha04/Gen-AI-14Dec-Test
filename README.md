# Project 5: Classical Philosophy & Statecraft Text Explorer

A strict, grounded Retrieval-Augmented Generation (RAG) system built over `data/arthashastra_and_gita_compendium_50p.pdf` (50 pages). All answers are generated exclusively from chunks retrieved from the PDF via persistent ChromaDB.

## Architecture & Workflow

```text
PDF (50 pages)
  │
  ▼
Clean (strip repeated header/footer lines, preserve 1-based page metadata)
  │
  ▼
Chunk (~800 chars, ~150 overlap, boundary-aware, strictly within each page)
  │
  ▼
Embed (all-MiniLM-L6-v2, normalized vectors)
  │
  ▼
ChromaDB (PersistentClient at ./chroma_db, cosine similarity)
  │
  ▼
Hybrid Retrieve (Vector cosine similarity + BM25 via Reciprocal Rank Fusion, top_k=5)
  │
  ├──► Below SIMILARITY_THRESHOLD (0.35) ──► {"answer": "[not found]", "sources": []}
  │
  ▼
LLM (Gemini via google-genai SDK, temperature=0, strict context-only prompt)
  │
  ▼
Answer + Supporting Page Sources (only pages of chunks supporting the answer)
```

## Ingestion, Chunking, Embeddings & ChromaDB Setup

- **PDF Ingestion (`ingest.py`)**: Uses PyMuPDF (`pymupdf`) to extract text page by page while retaining 1-based page numbers. Repeated header and footer boilerplate lines (`Compendium of Classical Statecraft & Philosophy: Arthashastra & Gita Selections - Official Referen...`, `Document Page X of 50`, and `Page X of 50 | Confidential Assessment Corpus - Do Not Distribute`) are stripped before chunking.
- **Chunking Strategy**:
  - `CHUNK_SIZE = 800` characters and `CHUNK_OVERLAP = 150` characters.
  - Splits on paragraph (`\n\n`), line (`\n`), sentence (`[.!?]`), or whitespace boundaries to avoid breaking concepts or list items mid-sentence.
  - Chunks **never cross page boundaries**, ensuring every chunk's `page` metadata (`p{page}_c{index}`) maps deterministically to its exact source page.
  - Why: A 800-character window fits complete doctrinal sections (such as the 7 Saptanga limbs or 3 Duta categories) in a single chunk while keeping retrieval focused and preserving context across splits via the 150-character overlap.
- **Embedding Model**: Local `sentence-transformers` model `all-MiniLM-L6-v2` with normalized embeddings (`normalize_embeddings=True`), requiring no external API key.
- **ChromaDB Persistence**: Uses `chromadb.PersistentClient(path="./chroma_db")` with cosine distance (`hnsw:space: cosine`). On startup, both `ingest.py` and `rag.py` check `collection.count()`; if the collection already contains documents (142 chunks for this 50-page PDF), it is reused directly without re-embedding.
- **Hybrid Retrieval (`rag.py`)**: Because the corpus contains many near-identical boilerplate pages ("Standard Procedural Guidelines"), pure semantic search can rank generic pages closely. `rag.py` combines ChromaDB cosine similarity ranks with `rank_bm25` (`BM25Okapi` with generic English stopword filtering) using Reciprocal Rank Fusion (`RRF_K = 60`) and returns the top `TOP_K = 5` chunks.

## Installation, Configuration & Running

1. **Create and activate a virtual environment (Python 3.10+)**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure `.env`**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your key and model:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   LLM_MODEL=gemini-3.5-flash-lite
   ```

3. **Run PDF ingestion** (run a second time to verify persistent reuse without re-embedding):
   ```bash
   python ingest.py
   python ingest.py
   ```

4. **Run the assessment**:
   ```bash
   python run_assessment.py
   ```
   Outputs are printed to the terminal and saved to `assessment_output.json` and `assessment_output.txt`.

## Assessment Questions

1. **Q1**: According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?
2. **Q2**: In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?
3. **Q3**: How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?
4. **Q4**: What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?
5. **Q5**: Which political coalition won the 2024 Indian General Election?

## Expected vs. Actual Results

| Question | Expected Answer | Actual Generated Answer | Sources | Match (Yes/No) |
| --- | --- | --- | --- | --- |
| Q1. Seven constituent limbs (Prakritis) under Saptanga theory | Swamin (ruler), Amatya (ministers), Janapada (territory & population), Durga (fortified capital), Kosha (treasury), Danda/Bala (army), Mitra (ally). Source: page 8 | According to the Saptanga theory, the seven interdependent organic limbs (Prakritis) of a sovereign state are: 1. Swamin (The Sovereign Ruler or King) 2. Amatya (The Council of Ministers and High Officials) 3. Janapada (The Territory and its Settled Population) 4. Durga (The Fortified Capital and Defensive Strongholds) 5. Kosha (The Royal Treasury and Financial Reserves) 6. Danda or Bala (The Standing Army and Coercive Authority) 7. Mitra (The Steadfast Foreign Ally) | `[8]` | Yes |
| Q2. Year of the Battle of Plassey | `[not found]` (not in the PDF) | `[not found]` | `[]` | Yes |
| Q3. Categories of envoys (Dutas) and their designations | Three categories: Nisrishtarthah (plenipotentiary ambassador), Parimitarthah (envoy extraordinary), Shasanaharah (royal messenger). Source: page 19 | Envoys (Dutas) are classified into exactly three distinct categories: 1. Nisrishtarthah (A Plenipotentiary Ambassador) 2. Parimitarthah (An Envoy Extraordinary) 3. Shasanaharah (A Royal Messenger or Bearer of Dispatches) | `[19]` | Yes |
| Q4. Metaphor for Sthitaprajna withdrawing senses in Chapter 2 | A tortoise (kurma) drawing its head and limbs into its shell. Source: page 36 | A tortoise (kurma) drawing its head and limbs entirely inside its protective shell. | `[36]` | Yes |
| Q5. Political coalition winning 2024 Indian General Election | `[not found]` (not in the PDF) | `[not found]` | `[]` | Yes |

## Screenshot of execution output

![output](screenshots/output.png)

## Notes on Strict Grounding and `[not found]` Handling

- **Dual-Layer Grounding**:
  1. **Retrieval Safety Net**: `config.SIMILARITY_THRESHOLD = 0.35` checks the maximum vector cosine similarity across retrieved chunks before invoking the LLM. Out-of-corpus queries (such as Q2 at `0.1701` and Q5 at `0.2829`) are short-circuited directly to `{"answer": "[not found]", "sources": []}`.
  2. **Strict System Prompt**: Gemini (`temperature=0.0`) is instructed to answer **only** from the retrieved `CONTEXT` and return `[not found]` with no explanation or punctuation if the answer is absent. Verified by temporarily setting `SIMILARITY_THRESHOLD = 0.0`, where the LLM itself still returned `{"answer": "[not found]", "sources": []}` for both Q2 and Q5.
- **Minimal Source Attribution**: When an answer is generated, a second attribution pass selects only the retrieved chunk IDs that directly support the answer and returns their deduplicated, sorted page numbers rather than all 5 retrieved chunks.
