# 3. Generation, Guardrails & Streaming

**Files**: [prompt.py](../src/generation/prompt.py) · [answer.py](../src/generation/answer.py) · [api.py](../src/api.py) · [app.py](../app.py)

## Step-by-Step Flow

1. **Confidence Gate (`MIN_RERANK_SCORE = 0.25`)**:
   - Before calling the LLM, `generate_answer()` / `stream_answer()` checks the top reranked chunk's score.
   - If `< 0.25` (or no chunks), it skips the LLM call completely and returns:
     `"I don't know based on the provided GST documents. Please consult a qualified CA or tax professional."`
   - This prevents hallucinations on out-of-domain or unsupported questions.

2. **Structured Grounded Prompt (`SYSTEM_PROMPT`)**:
   - Formats the top 5 chunks with `[Source i] Doc | Section | Page | Date | Supersedes`.
   - Enforces a 3-part answer format:
     - **Direct Answer**: 1–2 sentence summary.
     - **Key Conditions**: clause-by-clause breakdown with inline citations.
     - **Exceptions / Provisos**: actual statutory provisos/exclusions from context.
   - Ends with `"Informational only, not professional advice."`

3. **Grouped Citations (`extract_citations`)**:
   - Merges multiple chunks from the same `(doc_name, section)` into a single citation with a clean page range (e.g., `Para 4 (p.2-3)`).

4. **Real-Time Streaming (`POST /ask/stream` → Streamlit)**:
   - `src/api.py` loads `bge-small-en-v1.5`, `bm25_index.pkl`, and `bge-reranker-base` **once at startup** via FastAPI `lifespan`.
   - `/ask/stream` emits newline-delimited JSON (`application/x-ndjson`) events inside a generator:
     1. `{"type": "status", "text": "..."}` — live search & rerank progress
     2. `{"type": "trace", "trace": {...}}` — populates the collapsed `"Thinking & Retrieval Process"` expander immediately
     3. `{"type": "token", "text": "..."}` — streams Groq (`openai/gpt-oss-120b`) tokens live with `chunk_size=1` in Streamlit
     4. `{"type": "done", "citations": [...]}` — renders `"Sources & Citations"` at the end
