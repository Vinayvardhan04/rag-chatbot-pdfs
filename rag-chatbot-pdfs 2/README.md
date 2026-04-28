# RAG Chatbot for PDFs

A production-style **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload PDFs and ask questions in natural language. Answers are grounded in the source documents and rendered with **inline citations** so you can trace every claim back to a passage.

Built to be a clean, end-to-end reference for the modern LLM application stack: chunking, embeddings, a vector store, retrieval, prompt construction, an LLM, and offline evaluation.

> **Why this exists.** Most RAG demos stop at "I called OpenAI on a vector search result." This repo also covers the parts that come up in interviews: chunking strategy, hybrid retrieval, citations, evaluation, and a few of the trade-offs you'd actually have to defend on the job.

---

## Features

- Drag-and-drop **PDF upload** (multi-file) via Streamlit
- **Smart chunking** with overlap to preserve context across page boundaries
- **OpenAI embeddings** (`text-embedding-3-small`) stored in **ChromaDB** (local, persistent)
- **Top-k retrieval** with a configurable similarity threshold
- **Cited answers** — every response shows the chunks it used, with page numbers
- **Streaming responses** for a snappy UX
- **Offline eval script** (faithfulness + answer relevance) over a tiny gold-question set
- **`.env`-based config**, **pytest** unit tests, **Makefile** shortcuts, and a CI workflow

## Architecture

```
                        ┌──────────────────┐
   PDF upload  ───────► │  PDFLoader       │
                        │  - extract text  │
                        │  - smart chunks  │
                        └────────┬─────────┘
                                 │ chunks + metadata
                                 ▼
                        ┌──────────────────┐
                        │  Embedder        │
                        │ (OpenAI API)     │
                        └────────┬─────────┘
                                 │ vectors
                                 ▼
                        ┌──────────────────┐
   user question ──────►│  ChromaDB        │◄─── persisted on disk
                        │  similarity      │
                        │  search (top-k)  │
                        └────────┬─────────┘
                                 │ retrieved chunks
                                 ▼
                        ┌──────────────────┐
                        │  RAG chain       │
                        │  - prompt build  │
                        │  - LLM call      │
                        │  - citations     │
                        └────────┬─────────┘
                                 │
                                 ▼
                            Answer + sources
```

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| UI | **Streamlit** | Fastest path from script to demo. Streams tokens. |
| Orchestration | **LangChain** | Prompt + chain abstractions; easy to swap the LLM. |
| Embeddings | **OpenAI `text-embedding-3-small`** | Strong quality at low cost; 1536 dims fits Chroma. |
| Vector store | **ChromaDB** (local) | Zero-setup, persisted to disk; swap for Pinecone in prod. |
| LLM | **OpenAI `gpt-4o-mini`** | Cheap, fast, supports streaming and structured outputs. |
| PDF | **pypdf** | Pure-Python, no system deps. |
| Eval | **RAGAS-style** custom scoring | Faithfulness + relevance without extra infra. |

## Quickstart

```bash
# 1. clone and enter
git clone https://github.com/<your-username>/rag-chatbot-pdfs.git
cd rag-chatbot-pdfs

# 2. create env and install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. add your key
cp .env.example .env
# open .env and paste your OPENAI_API_KEY

# 4. run the app
streamlit run app.py
```

Open http://localhost:8501, upload a PDF, and ask a question.

## Project layout

```
rag-chatbot-pdfs/
├── app.py                  # Streamlit entry point
├── src/
│   ├── config.py           # Settings (model names, chunk sizes) from env
│   ├── loader.py           # PDF -> chunks with metadata
│   ├── vectorstore.py      # Chroma index + retrieval
│   ├── rag.py              # Prompt + LLM call + citation rendering
│   └── eval.py             # Offline evaluation (faithfulness, relevance)
├── tests/
│   └── test_loader.py      # Unit tests for chunking
├── data/
│   └── sample.txt          # Tiny sample doc so the app boots end-to-end
├── .env.example
├── .gitignore
├── requirements.txt
├── Makefile
├── LICENSE
└── README.md
```

## Configuration

All knobs live in `.env`. Defaults are sensible — only `OPENAI_API_KEY` is required.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI credential |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `LLM_MODEL` | `gpt-4o-mini` | Generation model |
| `CHUNK_SIZE` | `800` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `120` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Chunks retrieved per query |
| `PERSIST_DIR` | `.chroma` | On-disk Chroma directory |

## Design decisions (the part interviewers ask about)

**Why character-level chunking with overlap (and not pages)?**
Pages are arbitrary; sentences and ideas cross page boundaries. ~800-char chunks with 120-char overlap empirically retain enough context for QA while keeping retrieved tokens cheap.

**Why `text-embedding-3-small` and not `large`?**
At ingestion time `small` is ~5× cheaper and ~3× faster, with negligible recall difference for general QA on PDFs. Switch to `large` (or to a domain-tuned embedding) only if eval shows recall problems.

**Why local Chroma instead of Pinecone/Weaviate?**
Zero setup, zero cost, persists on disk. The interface is interchangeable — switching to Pinecone is a 10-line change in `vectorstore.py`. Use it when you need multi-tenant or > ~1M vectors.

**How do citations work?**
Each chunk carries `source` (filename) + `page` metadata. After generation, the answer is rendered with a `Sources` block listing every chunk used, with page numbers. The model is also instructed in the prompt to refuse to answer if the retrieved chunks don't contain the answer — this kills most hallucinations.

**How is the system evaluated?**
`src/eval.py` runs a small gold-question set and computes two metrics:
- **Faithfulness** — % of answer claims supported by the retrieved chunks (LLM-as-judge).
- **Answer relevance** — embedding similarity between the question and the answer.

This catches the two failure modes you actually see in production: confidently wrong (hallucination) and confidently off-topic.

## Roadmap

- Hybrid retrieval (BM25 + dense) with reciprocal rank fusion
- Optional re-ranker (`bge-reranker-v2-m3`) before generation
- Multi-user sessions with per-user namespaces in Chroma
- LangSmith tracing toggle
- Dockerfile + `docker-compose.yml`

## Running the eval

```bash
make eval                     # runs src/eval.py against data/golden.jsonl
```

## Tests

```bash
make test                     # pytest -q
```

## License

MIT — see [LICENSE](./LICENSE).

---

Built by **Vinay Vardhan Poldasu** as a portfolio reference for AI Engineer roles. PRs and issues welcome.
