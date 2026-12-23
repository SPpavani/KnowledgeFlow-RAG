"""FAQ CSV loading: each row is already a self-contained answer, so it becomes one Document (never split)."""
from __future__ import annotations

import csv
from pathlib import Path

from langchain_core.documents import Document


def load_faq_csv(path: str | Path, question_col: str = "question", answer_col: str = "answer") -> list[Document]:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {question_col, answer_col} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing column(s) {sorted(missing)}; found {reader.fieldnames}")
        return [
            Document(
                page_content=f"Q: {row[question_col].strip()}\nA: {row[answer_col].strip()}",
                metadata={"source": path.name, "source_type": "csv", "row": i},
            )
            for i, row in enumerate(reader, start=1)
            if row[question_col].strip() and row[answer_col].strip()
        ]
