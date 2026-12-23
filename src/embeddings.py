"""Embedding providers: OpenAI when a key is available, otherwise an offline TF-IDF fallback."""
from __future__ import annotations

import math
import os
import re

from langchain_core.embeddings import Embeddings

from src.utils.config import ConfigError, Settings

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")   # keeps "2.4" as one token
_STOP = frozenset(
    "a an the and or of to in on at for from by with is are was were be been do does did can could "
    "should would will my our your their it its this that these those i we you me they how what when "
    "where why which who there as not no yes".split()
)


class TfidfEmbeddings(Embeddings):
    """Offline embeddings: TF-IDF vectors over the indexed corpus vocabulary (lexical, not semantic).

    Fitted on the chunks when the index is built and saved next to it, so queries use the same vocabulary.
    Words that never appear in the corpus are ignored, so an unrelated question gets a zero vector and a
    similarity of 0. Vectors are L2-normalised, so FAISS L2 distance maps directly to cosine similarity.
    For real semantic retrieval (paraphrases, synonyms) use OpenAI embeddings.
    """

    name = "local-tfidf"

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    @staticmethod
    def tokens(text: str) -> list[str]:
        out = []
        for t in _TOKEN.findall(text.lower()):
            if t in _STOP:
                continue
            if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
                t = t[:-1]
            out.append(t)
        return out

    def fit(self, texts: list[str]) -> "TfidfEmbeddings":
        docs = [set(self.tokens(t)) for t in texts]
        df: dict[str, int] = {}
        for d in docs:
            for tok in d:
                df[tok] = df.get(tok, 0) + 1
        self.vocab = {tok: i for i, tok in enumerate(sorted(df))}
        n = len(docs)
        self.idf = [math.log((1 + n) / (1 + df[tok])) + 1.0 for tok in sorted(df)]
        return self

    def state_dict(self) -> dict:
        return {"vocab": self.vocab, "idf": self.idf}

    def load_state(self, state: dict) -> "TfidfEmbeddings":
        self.vocab, self.idf = state["vocab"], state["idf"]
        return self

    def can_embed(self, text: str) -> bool:
        """False when none of the text's words exist in the corpus (the vector would be all zeros)."""
        return any(t in self.vocab for t in self.tokens(text))

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * len(self.vocab)
        counts: dict[int, int] = {}
        for tok in self.tokens(text):
            i = self.vocab.get(tok)
            if i is not None:
                counts[i] = counts.get(i, 0) + 1
        for i, c in counts.items():
            vec[i] = (1.0 + math.log(c)) * self.idf[i]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def embeddings_name(emb: Embeddings, settings: Settings) -> str:
    return getattr(emb, "name", None) or f"openai:{settings.embedding_model}"


def get_embeddings(settings: Settings) -> Embeddings:
    choice = settings.embeddings
    if choice == "auto":
        choice = "openai" if os.getenv("OPENAI_API_KEY") else "local"
    if choice == "local":
        return TfidfEmbeddings()
    if choice == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ConfigError("KF_EMBEDDINGS=openai needs OPENAI_API_KEY (see .env.example).")
        from langchain_openai import OpenAIEmbeddings  # lazy: offline mode needs no OpenAI package

        return OpenAIEmbeddings(model=settings.embedding_model)
    raise ConfigError(f"Unknown KF_EMBEDDINGS '{settings.embeddings}'. Use auto, openai or local.")
