"""KnowledgeFlow-RAG CLI.

    python -m src.query.main --build                      # (re)build the index from data/
    python -m src.query.main "How many days of annual leave do I get?"
    python -m src.query.main -i                            # interactive
    python -m src.query.main --build --web-url https://example.com/docs
"""
from __future__ import annotations

import argparse
import json
import logging

from src.embeddings import get_embeddings
from src.loaders.multi_loader import load_corpus
from src.query.rag import KnowledgeFlow, build_llm
from src.retriever.vector_store import build_index, load_index
from src.utils.config import Settings


def open_pipeline(settings: Settings, rebuild: bool = False, web_urls=None, use_llm: bool = True) -> KnowledgeFlow:
    emb = get_embeddings(settings)
    index_missing = settings.backend == "faiss" and not (settings.index_dir / "kf_meta.json").exists()
    if rebuild or index_missing:
        chunks = load_corpus(settings.data_dir, web_urls, settings.chunk_size, settings.chunk_overlap)
        db = build_index(chunks, emb, settings)
        print(f"Indexed {len(chunks)} chunks into '{settings.backend}'.")
    else:
        db = load_index(emb, settings)
    return KnowledgeFlow(db, settings, build_llm(settings) if use_llm else None)


def show(ans, as_json: bool) -> None:
    if as_json:
        print(json.dumps(ans.to_dict(), indent=2))
        return
    flag = " (refused)" if ans.refused else ""
    print(f"\n[{ans.mode}{flag}] best similarity={ans.top_similarity}")
    print(ans.answer)
    for s in ans.sources:
        where = f"p.{s['page']}" if s["page"] else (f"row {s['row']}" if s["row"] else "")
        print(f"  - {s['source']} {where} ({s['similarity']})")


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-source RAG over PDF, CSV and web/HTML documents")
    p.add_argument("question", nargs="?")
    p.add_argument("--build", action="store_true", help="rebuild the index")
    p.add_argument("--web-url", action="append", default=[], help="extra live URL to index (repeatable)")
    p.add_argument("--no-llm", action="store_true", help="retrieval-only, even if OPENAI_API_KEY is set")
    p.add_argument("-i", "--interactive", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    kf = open_pipeline(Settings(), a.build, a.web_url, not a.no_llm)
    if a.question:
        show(kf.ask(a.question), a.json)
    elif a.interactive:
        print(f"KnowledgeFlow ({'llm' if kf.llm else 'retrieval-only'}). Ask a question, or 'exit'.")
        while True:
            try:
                q = input("question> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                show(kf.ask(q), a.json)
    elif not a.build:
        p.print_help()


if __name__ == "__main__":
    main()
