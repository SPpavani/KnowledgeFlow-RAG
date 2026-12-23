"""Question answering: retrieve -> confidence gate -> (optional LLM) -> answer with sources."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.retriever.vector_store import similarity_from_score
from src.utils.config import Settings

REFUSAL = "I couldn't find that in the knowledge base."

_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. Be concise. If the context does not contain the "
     "answer, reply exactly: " + REFUSAL + "\n\nContext:\n{context}"),
    ("human", "{question}"),
])


@dataclass
class Answer:
    question: str
    answer: str
    mode: str                      # "llm" or "retrieval-only"
    refused: bool = False
    top_similarity: float = 0.0
    sources: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_llm(settings: Settings):
    """ChatOpenAI when OPENAI_API_KEY is set, otherwise None (retrieval-only mode)."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from langchain_openai import ChatOpenAI  # lazy import

    return ChatOpenAI(model=settings.llm_model, temperature=0)


class KnowledgeFlow:
    def __init__(self, db, settings: Settings, llm=None):
        self.db, self.settings, self.llm = db, settings, llm

    def retrieve(self, question: str):
        emb = getattr(self.db, "embeddings", None)
        can_embed = getattr(emb, "can_embed", None)
        if can_embed and not can_embed(question):
            return []   # an all-zero query vector sits at distance 1 from everything: any score would be fake
        hits = self.db.similarity_search_with_score(question, k=self.settings.top_k)
        return [(doc, float(similarity_from_score(float(score), self.settings.backend))) for doc, score in hits]

    def ask(self, question: str) -> Answer:
        question = question.strip()
        hits = self.retrieve(question) if question else []
        mode = "llm" if self.llm else "retrieval-only"
        top = hits[0][1] if hits else 0.0
        sources = [{"source": d.metadata["source"], "type": d.metadata["source_type"],
                    "page": d.metadata.get("page"), "row": d.metadata.get("row"),
                    "similarity": round(s, 3)} for d, s in hits]
        if not hits or top < self.settings.min_similarity:
            return Answer(question, REFUSAL, mode, refused=True, top_similarity=round(top, 3), sources=sources)

        if self.llm:
            context = "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d, _ in hits)
            text = (_PROMPT | self.llm | StrOutputParser()).invoke({"context": context, "question": question}).strip()
            refused = text.startswith(REFUSAL)
        else:
            best = hits[0][0]
            text = f"{best.page_content.strip()}\n(source: {best.metadata['source']})"
            refused = False
        return Answer(question, text, mode, refused=refused, top_similarity=round(top, 3), sources=sources)
