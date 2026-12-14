import os
from dotenv import load_dotenv

load_dotenv()

# Paths and ChromaDB settings
PDF_PATH = "data/arthashastra_and_gita_compendium_50p.pdf"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "arthashastra_gita_compendium"

# Embedding model (local sentence-transformers)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking settings (character-based, page-bounded)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval settings (Hybrid: Cosine Similarity + BM25 via RRF)
TOP_K = 5
RRF_K = 60
VECTOR_WEIGHT = 1.0
BM25_WEIGHT = 1.0

# Safety net threshold on best vector cosine similarity (0.0 to 1.0)
SIMILARITY_THRESHOLD = 0.35

# LLM settings (Gemini via google-genai)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE = 0.0
