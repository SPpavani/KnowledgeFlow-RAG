"""Run the evaluation with the offline embeddings (no API key needed).

    python scripts/evaluate.py                                  # dev set
    python scripts/evaluate.py --questions holdout_questions.json
    python scripts/evaluate.py --min-similarity 0.25
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import get_embeddings  # noqa: E402
from src.evaluation import evaluate, load_questions  # noqa: E402
from src.loaders.multi_loader import load_corpus  # noqa: E402
from src.query.rag import KnowledgeFlow  # noqa: E402
from src.retriever.vector_store import build_index  # noqa: E402
from src.utils.config import Settings  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", default="eval_questions.json", help="file inside data/")
    p.add_argument("--min-similarity", type=float, default=None)
    a = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        base = Settings(embeddings="local", backend="faiss", index_dir=Path(tmp))
        settings = dataclasses.replace(base, min_similarity=a.min_similarity) if a.min_similarity is not None else base
        emb = get_embeddings(settings)
        db = build_index(load_corpus(settings.data_dir, None, settings.chunk_size, settings.chunk_overlap), emb, settings)
        report = evaluate(KnowledgeFlow(db, settings, llm=None), load_questions(settings.data_dir / a.questions))

    print(f"embeddings=local-tfidf  min_similarity={settings.min_similarity}  set={a.questions}")
    for k, v in report.items():
        if k != "problems":
            print(f"  {k:30} {v}")
    print(f"  problems ({len(report['problems'])}):")
    for pr in report["problems"]:
        print("   ", pr)


if __name__ == "__main__":
    main()
