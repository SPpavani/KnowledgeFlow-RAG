"""Load every supported source in data/ (+ optional live URLs) into one chunked corpus."""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.loaders.csv_loader import load_faq_csv
from src.loaders.pdf_loader import load_pdf
from src.loaders.web_loader import load_html_file, load_web

log = logging.getLogger(__name__)


def load_corpus(data_dir: str | Path, web_urls: list[str] | None = None,
                chunk_size: int = 500, chunk_overlap: int = 50) -> list[Document]:
    data_dir = Path(data_dir)
    raw: list[Document] = []
    for path in sorted(data_dir.glob("*.pdf")):
        raw += load_pdf(path)
    for path in sorted(data_dir.glob("*.csv")):
        raw += load_faq_csv(path)
    for path in sorted(data_dir.glob("*.html")):
        raw += load_html_file(path)
    raw += load_web(web_urls or [])
    if not raw:
        raise FileNotFoundError(f"No .pdf, .csv or .html sources found in {data_dir}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # CSV rows are atomic Q/A pairs: splitting them would separate a question from its answer.
    chunks = [d for d in raw if d.metadata["source_type"] == "csv"]
    chunks += splitter.split_documents([d for d in raw if d.metadata["source_type"] != "csv"])
    log.info("Loaded %d chunks: %s", len(chunks), dict(Counter(c.metadata["source_type"] for c in chunks)))
    return chunks
