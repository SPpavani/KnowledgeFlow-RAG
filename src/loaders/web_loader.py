"""Web and HTML loading. Live URLs use WebBaseLoader; local .html files are parsed with BeautifulSoup."""
from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document


def _clean(text: str) -> str:
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def load_html_file(path: str | Path) -> list[Document]:
    """One Document per h2/h3 section, so each section is retrievable on its own."""
    path = Path(path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else path.stem
    root = soup.body or soup

    sections: list[tuple[str, list[str]]] = [(title, [])]
    for el in root.find_all(["h1", "h2", "h3", "p", "li"]):
        text = _clean(el.get_text(" "))
        if not text:
            continue
        if el.name in ("h2", "h3"):
            sections.append((text, [text]))
        elif el.name != "h1":
            sections[-1][1].append(text)

    docs = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            docs.append(Document(page_content=f"{title} - {body}" if heading == title else body,
                                 metadata={"source": path.name, "source_type": "html", "section": heading}))
    return docs or [Document(page_content=_clean(root.get_text("\n")),
                             metadata={"source": path.name, "source_type": "html", "section": title})]


def load_web(urls: list[str]) -> list[Document]:
    """Fetch live pages. Requires network access; failures raise instead of being silently skipped."""
    if not urls:
        return []
    from langchain_community.document_loaders import WebBaseLoader  # lazy: only needed for live URLs

    docs = WebBaseLoader(web_paths=urls).load()
    for d in docs:
        d.page_content = _clean(d.page_content)
        d.metadata["source_type"] = "web"
    return docs
