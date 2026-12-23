# KnowledgeFlow-RAG

A multi-source RAG pipeline: it indexes **PDFs, CSV FAQs and web/HTML pages** into one vector index, retrieves the best passages for a question, and **refuses to answer when the knowledge base has nothing relevant** instead of guessing.

It runs fully **offline with no API key** (TF-IDF embeddings, retrieval-only answers) and upgrades to **OpenAI embeddings + LLM-written answers** when `OPENAI_API_KEY` is set.

> All sample data is **synthetic**: a fictional company ("Orbit Labs") with a policy PDF, a product FAQ CSV and a release-notes page.

## How it works

```
data/*.pdf ──► page-level load ─┐
data/*.csv ──► one doc per Q/A ─┼─► chunk ─► embed ─► FAISS index (or Pinecone)
data/*.html ─► one doc/section ─┤
--web-url ───► WebBaseLoader ───┘
                                          question
                                             │
                          retrieve top-k ◄───┘
                                │
              best cosine similarity < threshold? ──► "I couldn't find that in the knowledge base."
                                │
                  OPENAI_API_KEY set?
                   yes ─► LLM answers from the retrieved context only
                   no  ─► best chunk returned verbatim
                                │
                     answer + sources (file, page/row, similarity)
```

Design choices worth knowing:
- **CSV rows are never split.** A Q/A pair is already a complete answer; chunking would separate question from answer.
- **HTML is split by heading,** so "What did version 2.4 add?" retrieves the 2.4 section, not a block that mixes three releases.
- **The index records which embeddings built it.** Querying with different embeddings raises a clear error instead of crashing inside FAISS or returning nonsense.
- **Unknown-word guard.** If none of a question's words exist in the corpus, the query vector is all zeros and every similarity would be fake, so the question is refused (this was a real bug, now covered by a regression test).

## Quick start

```bash
git clone https://github.com/SPpavani/KnowledgeFlow-RAG.git
cd KnowledgeFlow-RAG
pip install -r requirements.txt

python -m src.query.main "How many days of annual leave do I get?"   # builds the index on first run
python -m src.query.main "What did version 2.4 add?"
python -m src.query.main -i                                          # interactive
python -m src.query.main --json "Is there an offline mode?"
python -m src.query.main --build --web-url https://example.com/docs  # add a live page
```

Add your own documents by dropping `.pdf`, `.csv` (columns `question,answer`) or `.html` files into `data/` and running with `--build`.

Optional upgrades:

```bash
pip install -r requirements-openai.txt     # semantic embeddings + LLM answers
cp .env.example .env                       # then set OPENAI_API_KEY
pip install -r requirements-pinecone.txt   # optional Pinecone backend (KF_BACKEND=pinecone)
```

## Evaluation

`python scripts/evaluate.py` measures retrieval and refusal with the offline embeddings. "Fact in top-k" means the expected fact appears in the text of one of the top-k retrieved chunks.

| Metric | Dev set (16 questions) | Blind hold-out (9 questions) |
|---|---|---|
| Right source in top 3 | 100% | 100% |
| Right source in top 1 | 85% | 83% |
| Expected fact in top 1 chunk | 85% | 67% |
| Expected fact in top 3 chunks | 92% | 67% |
| Answerable question wrongly refused | 0% | 0% |
| Out-of-scope question correctly refused | 3 of 3 | **1 of 3** |

Read this honestly:
- The refusal threshold (0.10) was tuned on the dev set, so dev numbers are optimistic. The hold-out set was written afterwards and run once without retuning.
- **Refusal is the weak spot.** On the hold-out set, "Explain how photosynthesis works" was answered because the word "work" also appears in the remote-work policy, and a question about an iOS widget was answered because it shares the product name. A similarity threshold alone cannot tell "same words" from "same topic".
- **Failures are mostly vocabulary gaps,** which a lexical fallback cannot bridge: "doctor's note" vs "medical certificate", "internet connection" vs "offline", "notice before time off" matching the *resignation* notice period.
- These numbers are for the offline TF-IDF embeddings only. The OpenAI path is **not benchmarked** here (it needs a key), so its quality and the right threshold for it are unmeasured.
- 25 questions is a regression guard, not evidence of production accuracy.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 24 tests, offline, ~1 s
```

Covers every loader (including a live-URL fetch against a local HTTP server), index round-trip and mismatch errors, refusal behaviour, the LLM path via a fake chat model, and regression guards on both question sets. CI runs the tests and both evaluations on Python 3.10 and 3.12.

## Project layout

| Path | Role |
|---|---|
| `src/loaders/` | `pdf_loader`, `csv_loader`, `web_loader` (live URLs + local HTML), `multi_loader` (the combined corpus) |
| `src/embeddings.py` | OpenAI embeddings or the offline TF-IDF fallback |
| `src/retriever/vector_store.py` | Build/load the index (FAISS, optional Pinecone) with an embeddings-mismatch guard |
| `src/query/rag.py` | Retrieve, confidence gate, optional LLM answer, sources |
| `src/query/main.py` | Command-line interface |
| `src/evaluation.py`, `scripts/evaluate.py` | Metrics and runner |
| `scripts/generate_sample_data.py` | Regenerates the sample PDF and CSV |
| `data/` | Sample sources and the two labelled question sets |

## Known limitations

- The offline fallback is lexical. Use OpenAI embeddings for paraphrases and synonyms.
- Refusal is a single similarity threshold, which the hold-out set shows is not reliable on its own.
- The Pinecone adapter is written against the current SDK but **has not been run against a live index**. FAISS is the tested backend.
- The OpenAI embedding and LLM paths are covered by tests with fakes, not by live runs.
- Single-turn only: no conversation memory, no re-ranking, English only.

## Roadmap

- [ ] Coverage gate: also require that enough of the question's words appear in the retrieved chunk (should fix the photosynthesis case)
- [ ] Hybrid retrieval (BM25 + dense) and a cross-encoder re-ranker
- [ ] Live benchmark of the OpenAI path and a re-tuned threshold
- [ ] Verify the Pinecone adapter on a real index; re-add Weaviate using the v4 client
- [ ] Larger labelled set with confidence intervals

## What changed from the first version

The original commit could not run. Fixed in this rewrite:
- `data/company_policy.pdf` and `data/product_faq.csv` were Python scripts saved under those names, so every loader crashed. They are now a real PDF and a real CSV, regenerated by `scripts/generate_sample_data.py`.
- `vector_store.py` executed on import, used placeholder API keys, and called `pinecone.init`, which the current Pinecone SDK removed. It is now a function-based module with explicit configuration.
- The query script used the removed `RetrievalQA` / `.run()`, loaded FAISS without the required deserialization flag, and asked about a document that was not in the data.
- The multi-source loader scraped a placeholder URL (`docs.yourcompany.com`) and never fed CSV or web content into the index.
- No `.gitignore` (compiled `__pycache__` was committed), no README, unpinned dependencies, no tests.
- The Weaviate code used the removed v3 client and was dropped rather than shipped unverified.
