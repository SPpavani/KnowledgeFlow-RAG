"""Build, save and load the vector index. FAISS is the tested default; Pinecone is an optional adapter."""
from __future__ import annotations

import json
import os
from collections import Counter

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.embeddings import embeddings_name
from src.utils.config import ConfigError, Settings

_META = "kf_meta.json"
_VOCAB = "kf_tfidf.json"


def build_index(chunks: list[Document], embeddings: Embeddings, settings: Settings):
    """Embed the chunks and store them in the configured backend."""
    if settings.backend == "faiss":
        if hasattr(embeddings, "fit"):                      # offline TF-IDF: learn the vocabulary first
            embeddings.fit([c.page_content for c in chunks])
        db = FAISS.from_documents(chunks, embeddings)
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        db.save_local(str(settings.index_dir))
        if hasattr(embeddings, "state_dict"):
            (settings.index_dir / _VOCAB).write_text(json.dumps(embeddings.state_dict()))
        meta = {
            "embeddings": embeddings_name(embeddings, settings),
            "chunks": len(chunks),
            "sources": dict(Counter(c.metadata["source"] for c in chunks)),
        }
        (settings.index_dir / _META).write_text(json.dumps(meta, indent=2))
        return db
    if settings.backend == "pinecone":
        return _build_pinecone(chunks, embeddings, settings)
    raise ConfigError(f"Unknown KF_BACKEND '{settings.backend}'. Use faiss or pinecone.")


def load_index(embeddings: Embeddings, settings: Settings):
    if settings.backend == "pinecone":
        return _open_pinecone(embeddings, settings)
    meta_path = settings.index_dir / _META
    if not meta_path.exists():
        raise FileNotFoundError(f"No index in {settings.index_dir}. Build it first: python -m src.query.main --build")
    built_with = json.loads(meta_path.read_text())["embeddings"]
    now = embeddings_name(embeddings, settings)
    if built_with != now:
        raise ConfigError(
            f"Index was built with '{built_with}' but you are querying with '{now}'. "
            "Rebuild it: python -m src.query.main --build"
        )
    if hasattr(embeddings, "load_state"):
        embeddings.load_state(json.loads((settings.index_dir / _VOCAB).read_text()))
    # allow_dangerous_deserialization is required by FAISS (pickle). Safe here: we only load an index we built.
    return FAISS.load_local(str(settings.index_dir), embeddings, allow_dangerous_deserialization=True)


def similarity_from_score(score: float, backend: str) -> float:
    """Convert a backend score to cosine similarity (embeddings are unit length)."""
    return 1.0 - score / 2.0 if backend == "faiss" else score   # FAISS returns squared L2 distance


# --- Pinecone (optional). Implemented against the current SDK; not verified against a live index. ------------------
_PINECONE_HINT = "Install the optional Pinecone extras: pip install -r requirements-pinecone.txt"


def _pinecone_client(settings: Settings):
    key = os.getenv("PINECONE_API_KEY")
    if not key:
        raise ConfigError("KF_BACKEND=pinecone needs PINECONE_API_KEY (see .env.example).")
    try:
        from pinecone import Pinecone
    except ImportError as e:
        raise ConfigError(_PINECONE_HINT) from e
    return Pinecone(api_key=key)


def _build_pinecone(chunks, embeddings, settings):
    pc = _pinecone_client(settings)          # checks the key and the SDK before anything else
    try:
        from langchain_pinecone import PineconeVectorStore
        from pinecone import ServerlessSpec
    except ImportError as e:
        raise ConfigError(_PINECONE_HINT) from e
    if settings.pinecone_index not in pc.list_indexes().names():
        dim = len(embeddings.embed_query("dimension probe"))
        pc.create_index(name=settings.pinecone_index, dimension=dim, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region=os.getenv("PINECONE_REGION", "us-east-1")))
    return PineconeVectorStore.from_documents(chunks, embeddings, index_name=settings.pinecone_index)


def _open_pinecone(embeddings, settings):
    _pinecone_client(settings)
    try:
        from langchain_pinecone import PineconeVectorStore
    except ImportError as e:
        raise ConfigError(_PINECONE_HINT) from e
    return PineconeVectorStore(index_name=settings.pinecone_index, embedding=embeddings)
