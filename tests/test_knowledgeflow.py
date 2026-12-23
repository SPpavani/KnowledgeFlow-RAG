import dataclasses
import functools
import http.server
import threading
from pathlib import Path

import pytest
from langchain_core.language_models import FakeListChatModel

from src.embeddings import TfidfEmbeddings, get_embeddings
from src.evaluation import evaluate, load_questions
from src.loaders.csv_loader import load_faq_csv
from src.loaders.multi_loader import load_corpus
from src.loaders.pdf_loader import load_pdf
from src.loaders.web_loader import load_html_file, load_web
from src.query.main import open_pipeline
from src.query.rag import REFUSAL, KnowledgeFlow
from src.retriever.vector_store import build_index, load_index
from src.utils.config import ConfigError, Settings

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    return Settings(embeddings="local", backend="faiss", index_dir=tmp_path_factory.mktemp("index"))


@pytest.fixture(scope="module")
def kf(settings):
    emb = get_embeddings(settings)
    db = build_index(load_corpus(DATA), emb, settings)
    return KnowledgeFlow(db, settings, llm=None)


# ---------------------------------------------------------------- loaders
def test_pdf_is_a_real_pdf_with_extractable_text():
    assert (DATA / "company_policy.pdf").read_bytes().startswith(b"%PDF-")
    pages = load_pdf(DATA / "company_policy.pdf")
    assert pages and "24 days" in pages[0].page_content
    assert pages[0].metadata["source"] == "company_policy.pdf" and pages[0].metadata["page"] == 1


def test_csv_rows_become_whole_qa_documents():
    docs = load_faq_csv(DATA / "product_faq.csv")
    assert len(docs) == 12
    assert docs[0].page_content.startswith("Q: ") and "\nA: " in docs[0].page_content


def test_csv_missing_column_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("q,a\nx,y\n")
    with pytest.raises(ValueError, match="missing column"):
        load_faq_csv(bad)


def test_html_is_split_by_section_and_scripts_are_dropped():
    docs = load_html_file(DATA / "release_notes.html")
    text = " ".join(d.page_content for d in docs)
    assert "tracking pixel" not in text and "font-family" not in text
    sections = [d.metadata["section"] for d in docs]
    assert any("2.4" in s for s in sections) and any("2.3" in s for s in sections)


def test_web_loader_fetches_a_live_url(tmp_path):
    (tmp_path / "page.html").write_text("<html><body><h1>Hello</h1><p>Orbit status page is green.</p></body></html>")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        docs = load_web([f"http://127.0.0.1:{server.server_port}/page.html"])
    finally:
        server.shutdown()
    assert "status page is green" in docs[0].page_content and docs[0].metadata["source_type"] == "web"


def test_corpus_has_all_three_source_types_and_csv_is_not_split():
    chunks = load_corpus(DATA)
    types = {c.metadata["source_type"] for c in chunks}
    assert types == {"pdf", "csv", "html"}
    assert sum(c.metadata["source_type"] == "csv" for c in chunks) == 12


def test_empty_data_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


# ------------------------------------------------------------- embeddings
def test_version_numbers_stay_one_token():
    assert "2.4" in TfidfEmbeddings.tokens("What did version 2.4 add?")


def test_vectors_are_unit_length_and_unknown_words_are_ignored():
    emb = TfidfEmbeddings().fit(["annual leave policy", "remote work policy"])
    v = emb.embed_query("annual leave")
    assert abs(sum(x * x for x in v) - 1.0) < 1e-6
    assert emb.can_embed("annual leave") and not emb.can_embed("kubernetes ingress")


# ------------------------------------------------------------------ index
def test_index_roundtrip_and_metadata(kf, settings):
    reloaded = KnowledgeFlow(load_index(get_embeddings(settings), settings), settings)
    q = "How many days of annual leave do I get?"
    assert reloaded.retrieve(q)[0][0].page_content == kf.retrieve(q)[0][0].page_content


def test_index_built_with_other_embeddings_is_rejected(kf, settings):
    class Other(TfidfEmbeddings):
        name = "openai:text-embedding-3-small"

    with pytest.raises(ConfigError, match="Rebuild"):
        load_index(Other(), settings)


def test_missing_index_has_helpful_error(tmp_path):
    s = Settings(embeddings="local", index_dir=tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="--build"):
        load_index(TfidfEmbeddings(), s)


def test_unknown_backend_and_missing_pinecone_key(monkeypatch, tmp_path):
    chunks = load_corpus(DATA)
    with pytest.raises(ConfigError, match="Unknown KF_BACKEND"):
        build_index(chunks, TfidfEmbeddings(), Settings(backend="weaviate", index_dir=tmp_path))
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="PINECONE_API_KEY"):
        build_index(chunks, TfidfEmbeddings(), Settings(backend="pinecone", index_dir=tmp_path))


def test_openai_embeddings_without_key_fail_clearly(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        get_embeddings(Settings(embeddings="openai"))


# -------------------------------------------------------------------- RAG
def test_retrieval_only_answer_cites_its_source(kf):
    ans = kf.ask("How many days of annual leave do I get?")
    assert not ans.refused and ans.mode == "retrieval-only"
    assert "24 days" in ans.answer and ans.sources[0]["source"] == "company_policy.pdf"


def test_unrelated_question_is_refused_with_zero_similarity(kf):
    """Regression: an all-zero query vector used to score a fake 0.5 against every chunk."""
    ans = kf.ask("How do I configure a Kubernetes ingress controller?")
    assert ans.refused and ans.answer == REFUSAL and ans.top_similarity == 0.0


def test_empty_question_is_refused(kf):
    assert kf.ask("   ").refused


def test_version_question_finds_the_right_release(kf):
    assert "table editor" in kf.ask("What did version 2.4 add?").answer


def test_llm_path_uses_retrieved_context(kf, settings):
    fake = FakeListChatModel(responses=["You get 24 days of annual leave."])
    ans = KnowledgeFlow(kf.db, settings, llm=fake).ask("How many days of annual leave do I get?")
    assert ans.mode == "llm" and ans.answer == "You get 24 days of annual leave." and not ans.refused


def test_llm_refusal_is_flagged(kf, settings):
    fake = FakeListChatModel(responses=[REFUSAL])
    ans = KnowledgeFlow(kf.db, settings, llm=fake).ask("How many days of annual leave do I get?")
    assert ans.refused


def test_cli_builds_missing_index_on_first_use(tmp_path):
    s = Settings(embeddings="local", index_dir=tmp_path / "fresh")
    pipeline = open_pipeline(s, use_llm=False)
    assert (s.index_dir / "kf_meta.json").exists() and not pipeline.ask("annual leave").refused


# -------------------------------------------------------------- evaluation
def test_dev_set_regression_guard(kf):
    r = evaluate(kf, load_questions(DATA / "eval_questions.json"))
    assert r["wrongly_refused_rate"] == 0.0 and r["correct_refusal_rate"] == 1.0
    assert r["source_hit_at_3"] == 1.0 and r["fact_in_top3"] >= 0.9


def test_holdout_retrieval_guard(kf):
    r = evaluate(kf, load_questions(DATA / "holdout_questions.json"))
    assert r["source_hit_at_3"] == 1.0 and r["wrongly_refused_rate"] == 0.0


def test_pinecone_without_sdk_gives_setup_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("PINECONE_API_KEY", "dummy")
    monkeypatch.setitem(__import__("sys").modules, "pinecone", None)   # simulate the SDK not being installed
    with pytest.raises(ConfigError, match="requirements-pinecone"):
        build_index(load_corpus(DATA), TfidfEmbeddings(), Settings(backend="pinecone", index_dir=tmp_path))
