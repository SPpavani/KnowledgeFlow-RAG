"""PDF loading: one Document per page, split into overlapping chunks."""
from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(path: str | Path) -> list[Document]:
    pages = PyPDFLoader(str(path)).load()
    for p in pages:
        p.metadata.update(source=Path(path).name, source_type="pdf", page=p.metadata.get("page", 0) + 1)
    return pages


def load_and_split_pdfs(pdf_paths, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs: list[Document] = []
    for path in pdf_paths:
        docs.extend(splitter.split_documents(load_pdf(path)))
    return docs
