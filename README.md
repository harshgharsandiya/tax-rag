# GST Assistant (`ca-rag`)

Domain-specific RAG assistant for Indian GST law (CGST/IGST Acts, CGST Rules, CBIC Circulars, GST Council FAQs, Rate Notifications, and Return Filing Guides) with section-level citations, hybrid retrieval, cross-encoder reranking, and weak-retrieval fallback.

## Architecture

```text
PDFs ──► Structure-aware Parser (src/ingest/parse.py)
            ├──► ChromaDB (BAAI/bge-small-en-v1.5)
            └──► BM25 (rank_bm25)
                     │
Query ──► Hybrid Retrieval + RRF (top 12) ──► Cross-Encoder Rerank (top 5)
                     │
              Groq (openai/gpt-oss-120b) ──► Streaming Answer + Citations
```

- **Architecture & Internal Flow**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Details & Chunking Rules**: [Plan.md](Plan.md)
- **Source Manifest**: [data/raw/sources.json](data/raw/sources.json)

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install pymupdf pdfplumber chromadb rank-bm25 sentence-transformers groq python-dotenv fastapi uvicorn streamlit requests
```

Add your Groq API key in `.env`:
```env
GROQ_API_KEY=your_groq_api_key
```

## How to Run

### 1. Ingest & Index (one-time)
```powershell
python -m src.ingest.parse
python -m src.index.vector_store
python -m src.index.bm25_store
```

### 2. Start API & UI
Open two terminals:
```powershell
# Terminal 1: FastAPI backend
python -m uvicorn src.api:app --port 8000

# Terminal 2: Streamlit UI
python -m streamlit run app.py
```

### 3. Run Evaluation
```powershell
# Retrieval evaluation (40 questions)
python -m eval.run_eval

# Retrieval + Groq LLM-as-Judge
python -m eval.run_eval --judge
```

## Demo

| 1. Question & Chat | 2. Retrieval   |
| --- | --- |
| ![Question UI](eval/ss/question.png) | ![Thinking Process](eval/ss/thinking.png) |

| 3. Structured Grounded Answer | 4. Sources & Citations |
| --- | --- |
| ![Answer](eval/ss/answer.png) | ![Sources and Citations](eval/ss/sources.png) |

## Evaluation Results

Averaged across 40 GST questions ([eval/questions.json](eval/questions.json) · [eval/results.json](eval/results.json) · [eval/BENCHMARK.md](eval/BENCHMARK.md)):

| Stage | Avg Recall@5 | Avg MRR |
| --- | --- | --- |
| Vector Only (`bge-small-en-v1.5`) | 0.875 | 0.748 |
| BM25 Only (`rank_bm25`) | 0.900 | 0.700 |
| Hybrid (BM25 + RRF) | 0.900 | 0.775 |
| **Hybrid + Reranker (`bge-reranker-base`)** | **0.925** | **0.838** |
