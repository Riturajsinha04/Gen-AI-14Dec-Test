import json
import re
from typing import Any

import chromadb
from google import genai
from google.genai import types
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
from ingest import ingest

SYSTEM_INSTRUCTION = (
    "You are a strict question-answering system. Answer ONLY using the CONTEXT below. "
    "Do not use any outside knowledge, even if you know the answer. "
    "If the context does not explicitly contain the answer, reply with exactly: [not found]. "
    "Do not explain, apologize, or add anything else when replying [not found]. "
    "Otherwise answer concisely and faithfully to the context."
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "his", "how", "in",
    "into", "is", "it", "its", "of", "on", "or", "she", "that", "the",
    "their", "them", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "whom", "why", "will", "with",
}


class _SupportingChunks(BaseModel):
    supporting_chunk_ids: list[str]


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered if filtered else tokens


class _RAGPipeline:
    """Lazy-initialized persistent ChromaDB + Hybrid BM25/Vector + Gemini RAG pipeline."""

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        self._collection = self._client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._collection = ingest(
                pdf_path=config.PDF_PATH,
                chroma_dir=config.CHROMA_DIR,
                collection_name=config.COLLECTION_NAME,
            )

        stored = self._collection.get(include=["documents", "metadatas"])
        self._ids: list[str] = stored["ids"]
        self._docs: list[str] = stored["documents"]
        self._metas: list[dict[str, Any]] = stored["metadatas"]
        self._chunk_lookup: dict[str, dict[str, Any]] = {
            cid: {
                "chunk_id": cid,
                "text": doc,
                "page": int(meta["page"]),
            }
            for cid, doc, meta in zip(self._ids, self._docs, self._metas)
        }

        self._bm25 = BM25Okapi([_tokenize(doc) for doc in self._docs])
        self._embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        self._llm_client: genai.Client | None = None

    def _get_llm_client(self) -> genai.Client:
        if self._llm_client is None:
            if not config.GEMINI_API_KEY:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to your .env file before running generation."
                )
            self._llm_client = genai.Client(api_key=config.GEMINI_API_KEY)
        return self._llm_client

    def retrieve(self, question: str, top_k: int = config.TOP_K) -> tuple[list[dict[str, Any]], float]:
        """Perform hybrid vector + BM25 retrieval merged via Reciprocal Rank Fusion."""
        total_docs = len(self._ids)
        if total_docs == 0:
            return [], 0.0

        query_embedding = self._embedder.encode(
            [question], normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        vec_results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=total_docs,
            include=["distances"],
        )
        vec_ids = vec_results["ids"][0]
        vec_dists = vec_results["distances"][0]

        vec_ranks = {cid: rank for rank, cid in enumerate(vec_ids, start=1)}
        vec_sims = {cid: 1.0 - float(dist) for cid, dist in zip(vec_ids, vec_dists)}
        best_similarity = max(vec_sims.values()) if vec_sims else 0.0

        bm25_scores = self._bm25.get_scores(_tokenize(question))
        bm25_order = sorted(range(total_docs), key=lambda idx: bm25_scores[idx], reverse=True)
        bm25_ranks = {self._ids[idx]: rank for rank, idx in enumerate(bm25_order, start=1)}

        rrf_scores: dict[str, float] = {}
        for cid in self._ids:
            rrf_scores[cid] = (
                config.VECTOR_WEIGHT / (config.RRF_K + vec_ranks[cid])
                + config.BM25_WEIGHT / (config.RRF_K + bm25_ranks[cid])
            )

        ranked_ids = sorted(self._ids, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        retrieved = []
        for cid in ranked_ids:
            item = dict(self._chunk_lookup[cid])
            item["similarity"] = vec_sims[cid]
            item["rrf_score"] = rrf_scores[cid]
            retrieved.append(item)

        return retrieved, best_similarity

    def _select_supporting_pages(
        self, question: str, generated_answer: str, retrieved_chunks: list[dict[str, Any]]
    ) -> list[int]:
        """Identify only the page numbers of retrieved chunks that directly support the answer."""
        client = self._get_llm_client()
        chunks_block = "\n\n".join(
            f"[{c['chunk_id']} | Page {c['page']}]\n{c['text']}" for c in retrieved_chunks
        )
        prompt = (
            "Identify which context chunks directly support the given answer to the question. "
            "Return ONLY the chunk_ids (for example, 'p8_c0') of chunks that actually contain "
            "information used in the answer. Exclude unrelated chunks.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:\n{generated_answer}\n\n"
            f"CONTEXT CHUNKS:\n{chunks_block}"
        )

        response = client.models.generate_content(
            model=config.LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=config.LLM_TEMPERATURE,
                response_mime_type="application/json",
                response_schema=_SupportingChunks,
            ),
        )

        valid_map = {c["chunk_id"]: c["page"] for c in retrieved_chunks}
        try:
            parsed = json.loads(response.text or "{}")
            chunk_ids = parsed.get("supporting_chunk_ids", [])
        except json.JSONDecodeError:
            chunk_ids = []

        pages = sorted({valid_map[cid] for cid in chunk_ids if cid in valid_map})
        return pages

    def answer(self, question: str) -> dict:
        """Answer a question strictly from retrieved PDF chunks."""
        retrieved, best_similarity = self.retrieve(question, top_k=config.TOP_K)
        if not retrieved or best_similarity < config.SIMILARITY_THRESHOLD:
            return {"answer": "[not found]", "sources": []}

        context_str = "\n\n".join(
            f"[Chunk {c['chunk_id']} | Page {c['page']}]\n{c['text']}" for c in retrieved
        )
        user_prompt = f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}"

        client = self._get_llm_client()
        response = client.models.generate_content(
            model=config.LLM_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=config.LLM_TEMPERATURE,
            ),
        )

        text = (response.text or "").strip()
        if not text or text.lower() == "[not found]":
            return {"answer": "[not found]", "sources": []}

        sources = self._select_supporting_pages(question, text, retrieved)
        return {"answer": text, "sources": sources}


_pipeline: _RAGPipeline | None = None


def _get_pipeline() -> _RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = _RAGPipeline()
    return _pipeline


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    return _get_pipeline().answer(question)
