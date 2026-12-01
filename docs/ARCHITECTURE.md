# System Architecture (`ca-rag`)

A simple, end-to-end walkthrough of how the GST RAG assistant works—from raw PDFs to streamed, cited answers.

## Two-Phase Flow

The system is split into two independent phases:

1. **Offline Phase (Build Once)**: `PDFs → Parse & Chunk → Vector Index + BM25 Index`
2. **Online Phase (Per User Question)**: `Query → Hybrid Search → RRF Fusion → Rerank → Confidence Gate → Groq LLM → Streamed Answer + Citations`

```text
=========================== OFFLINE (INGEST & INDEX) ===========================

  data/raw/<doc_type>/*.pdf  +  data/raw/sources.json
                 │
                 ▼
       src/ingest/parse.py          (Per-doc_type structure-aware chunking)
                 │
                 ▼
       data/processed/*.json        (1,369 flat Chroma-ready chunks)
          ├──► src/index/vector_store.py  ──► chroma_db/      (bge-small-en-v1.5)
          └──► src/index/bm25_store.py    ──► bm25_index.pkl  (BM25Okapi)

=========================== ONLINE (QUERY & STREAM) ============================

  User Question (Streamlit app.py)
        │
        ▼  POST /ask/stream (NDJSON)
  src/api.py  (models preloaded once at startup)
        ├──► Vector Search (top 12) ─┐
        │                            ├──► RRF Fusion (src/retrieval/hybrid.py)
        └──► BM25 Search   (top 12) ─┘            │
                                                  ▼
                                     Cross-Encoder Rerank (src/retrieval/rerank.py)
                                     top 12 ──► top 5 (bge-reranker-base)
                                                  │
                                                  ▼
                                     Confidence Gate (score >= 0.25?)
                                       ├── No  ──► "I don't know / consult a CA"
                                       └── Yes ──► Groq LLM (openai/gpt-oss-120b)
                                                        │
                                                        ▼
                                     Stream: status → trace → tokens → citations
```

## Component Map

| Stage | File | Responsibility | Deep Dive |
| --- | --- | --- | --- |
| **1. Ingest & Chunk** | [src/ingest/parse.py](../src/ingest/parse.py) | Extract text/tables from PDFs & split by legal structure | [01-ingestion.md](01-ingestion.md) |
| **2. Vector Index** | [src/index/vector_store.py](../src/index/vector_store.py) | Embed chunks with `BAAI/bge-small-en-v1.5` into ChromaDB | [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md) |
| **3. Keyword Index** | [src/index/bm25_store.py](../src/index/bm25_store.py) | Build `BM25Okapi` index for exact section/circular numbers | [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md) |
| **4. Hybrid + RRF** | [src/retrieval/hybrid.py](../src/retrieval/hybrid.py) | Combine Vector + BM25 rankings using Reciprocal Rank Fusion | [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md) |
| **5. Reranker** | [src/retrieval/rerank.py](../src/retrieval/rerank.py) | Re-score top 12 candidates with `BAAI/bge-reranker-base` → top 5 | [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md) |
| **6. Prompt & Answer** | [src/generation/prompt.py](../src/generation/prompt.py), [answer.py](../src/generation/answer.py) | Grounded 3-part prompt, weak-retrieval gate, Groq streaming, citations | [03-generation-and-streaming.md](03-generation-and-streaming.md) |
| **7. API & UI** | [src/api.py](../src/api.py), [app.py](../app.py) | FastAPI NDJSON streaming backend + Streamlit chat UI | [03-generation-and-streaming.md](03-generation-and-streaming.md) |
| **8. Evaluation** | [eval/run_eval.py](../eval/run_eval.py) | Measure Recall@5, MRR, and LLM-as-judge across 40 questions | [../eval/BENCHMARK.md](../eval/BENCHMARK.md) |
