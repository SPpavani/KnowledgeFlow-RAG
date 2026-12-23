"""Central settings, read from environment variables (and a local .env file if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or invalid."""


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "faiss_index"
    backend: str = field(default_factory=lambda: os.getenv("KF_BACKEND", "faiss").lower())      # faiss | pinecone
    embeddings: str = field(default_factory=lambda: os.getenv("KF_EMBEDDINGS", "auto").lower())  # auto | openai | local
    embedding_model: str = field(default_factory=lambda: os.getenv("KF_EMBEDDING_MODEL", "text-embedding-3-small"))
    llm_model: str = field(default_factory=lambda: os.getenv("KF_LLM_MODEL", "gpt-4o-mini"))
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    # Answers whose best cosine similarity is below this are refused instead of guessed.
    # Default tuned on data/eval_questions.json for the offline TF-IDF embeddings; re-tune for OpenAI embeddings.
    min_similarity: float = field(default_factory=lambda: _float("KF_MIN_SIMILARITY", 0.10))
    pinecone_index: str = field(default_factory=lambda: os.getenv("PINECONE_INDEX", "knowledgeflow"))
