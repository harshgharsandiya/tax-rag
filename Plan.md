# GST Assistant for Indian's CA and Small Businesses

One Domain : GST

## In MVP

- Q&A over GST documents along with citations (section, rule, circular, page)
- "I don't know / consult a professional" when retrieval is weak
- Hybrid Search plus reranking
- Eval set with before/after metrics
- FastAPI backend plus simple Streamlit UI


## Not in MVP 

- agents
- multi-user auth
- GST portal integration
- ca related calculators
- multilingual
- graph RAG 
- fine-tuning

## Data Source

- cbic-gst.gov.in / cbic.gov.in	CGST Act 2017, IGST Act, CGST Rules 2017
- CBIC circulars	Clarification circulars (start with the last 2-3 years)
- GST Council / CBIC	FAQs, rate notifications (limited set)
- gst.gov.in	Return filing guides and FAQs (GSTR-1, 3B, 9

> Start with 15-30 PDFs. More documents means more cleaning, not more learning. Check each document's date. Old circulars may be superseded, so store the date as metadata.

> Bonus (Superseding Circular Test): Download Circular No. 248/05/2025-GST (27 Mar 2025) from [https://taxinformation.cbic.gov.in/content-page/explore-circulars](https://taxinformation.cbic.gov.in/content-page/explore-circulars). It explicitly withdraws Point 6 of Circular 238/32/2024-GST—making it a great test case for your date-metadata and eval set.

## Architecture


1. Ingestion
```
Pdfs --> Parse --> Structure-aware chunking --> Embed
--> Chromadb (vectors) + BM25 (keyword)
```

2. Retrival 
```
User query -->  Hybrid retrieval (top k) --> RRF Fusion
--> Reranker (top 5) --> retrival context
```

3. Generation
```
User query + retrival context + (optional) session context
--> LLM model --> Answer + citations
```

## Tech stack

- Language: Python
- PDF parsing: `PyMuPDF`, `pdfplumer` for tables
- Chunking: regex splitter on Section N. / Rule N. / Circular No.
- Embeddings: `BAAI/bge-small-en-v1.5`
- VectorDB: Chroma
- Keywork search: `rank_bm25`
- Reranker: `BAAI/bge-reranker-base`
- LLM: Groq 
- API/UI : Fast API + Streamlit
- Eval : custom recall@k / MRR script + LLM-as-judge for answer
- Deploy : Docker --> Hugging Face Spaces


## Chunking Strategy

> Legal text has structure, so don't use fixed 500-token chunks.

- **Cross-page continuity (text & tables)**: If a paragraph, section, or table breaks across a page boundary and continues on the next page, merge/gather it into a single unit before chunking (and repeat table headers if a large table must be split).
- **Gather whole unit before splitting**: First collect the complete legal unit (e.g., full Section, Rule, Circular Para, or Q&A) across pages so full context is preserved, then divide into smaller chunks only if it exceeds `MAX_TOKENS`.
- **Sub-section & fallback splitting**:
  - Split long units by explicit sub-sections `(1)`, `(2)`, etc., keeping the section title in every sub-section chunk.
  - If a chunk still exceeds `MAX_TOKENS` (600 tokens) or has no explicit sub-sections, divide it into smaller sub-chunks (approx. 2–3 parts) using a sliding window with `OVERLAP_TOKENS` (50 tokens) and track sub-chunk metadata for retrieval.
- **Prepend context to each chunk**: `CGST Act, 2017 > Section 16 > Eligibility and conditions for taking ITC`
- **Metadata per chunk**: `doc_type` (act/rule/circular/faq/rate/guide), `doc_name`, `section`, `section_title`, `subsections`, `date`, `page`, `page_end`, `source_url`, `supersedes`
- **Chunk size**: ~300–600 tokens (`MAX_TOKENS = 600`, `OVERLAP_TOKENS = 50`)

### Act PDF Chunking Rules

```text
├── Table of Contents
├── Chapter
│   ├── Section
│   │   ├── Subsection (1), (2), (3)
│   │   │   ├── Clause (a), (b), (c)
│   │   │   │   ├── Subclause (i), (ii), (iii)
│   │   │   │   └── Proviso / Explanation
```

| Element | Chunking Rule |
| --- | --- |
| Table of Contents | Store separately; don't mix with legal provisions. |
| Chapter | Use as parent metadata for its sections. |
| Section | Main chunking unit. |
| Subsection `(1)` | Keep together if small; split if too large. |
| Clause `(a)` | Keep with its subsection when possible. |
| Subclause `(i)` | Keep with its parent clause. |
| Proviso / Explanation | Keep with the parent provision it modifies/explains. |
| Tables | Keep entire table together with heading & column names (separate chunk if needed). |
| Footnotes / Amendment notes | Attach to / preserve with the relevant provision. |

- **Split hierarchy**: Small section → 1 chunk; Large section → split by subsection; Very large subsection → split by clause; Very large clause → split by subclause.
- **Preserve exact legal wording**: Never strip `"Provided that"`, `"Explanation"`, or `"Notwithstanding"`.
- **Keep parent context**: Always carry `chapter`, `section`, and `section_title` in child chunk metadata and context prefix.

### Other Document Type Chunking Rules

- **Rule (`rule`)**: Same hierarchy as Acts (`Table of Contents` → `Chapter` → `Rule N.` → Sub-rule `(1)` → Clause `(a)` → Subclause `(i)`), keeping provisos, explanations, and amendment notes with their parent rule.
- **Circular (`circular`)**: Separate header/preamble (`Circular No.`, `Subject:`), then split by numbered paragraphs (`1.`, `2.`, `2.1`, ...). Pack small paragraphs up to `MAX_TOKENS`, split oversized ones by sub-paragraphs/window, keep tables as `kind: "table"`, and record any `superseded_refs` in metadata.
- **FAQ (`faq`)**: Keep each `Q & A` pair together as one chunk (`1. ...?` / `Q1. ...`). Only split unusually long answers (`> MAX_TOKENS`) with overlap while keeping the question in the prefix; store tables separately with `kind: "table"`.
- **Rate Notification (`rate`)**: Keep the opening notification preamble separate (`kind: "preamble"`), then split rate schedule tables by row groups (`<= MAX_TOKENS`), always repeating the column header (`Sl No. | Heading | Description | Rate | Condition`) on every table chunk.
- **Return Filing Guide (`guide`)**: Split by numbered questions or section headings (`1.`, `1.1`, `Step N`) when present, pack up to `MAX_TOKENS`, fall back to overlapping windows (`OVERLAP_TOKENS = 50`) for long manual prose, and keep tables as `kind: "table"`.

## Project Structure

```
gst-rag/
├── data/
│   ├── raw/                 # PDFs
│   └── processed/           # parsed JSON
├── src/
│   ├── ingest/
│   │   ├── parse.py         # PDF → text + page numbers
│   │   └── chunk.py         # legal-structure chunker
│   ├── index/
│   │   ├── vector_store.py  # Chroma
│   │   └── bm25_store.py
│   ├── retrieval/
│   │   ├── hybrid.py        # RRF fusion
│   │   └── rerank.py
│   ├── generation/
│   │   ├── prompt.py
│   │   └── answer.py
│   └── api.py               # FastAPI
├── eval/
│   ├── questions.json       # 40 Q&A with gold sections
│   └── run_eval.py
├── app.py                   # Streamlit
├── Dockerfile
└── README.md                # results table goes here
```

## Prompts rules

- Answer only from the provided context.
- Cite every claim as [CGST Act, Sec 16(2)].
- If the context doesn't answer the question, say so. Don't guess.
- Never invent section numbers, rates, or dates.
- Add a footer: "Informational only, not professional advice."

## Evaluation 

- Write 40 questions from real scenarios.
- For each, record the gold source (section or circular that contains the answer).
- Measure recall@5 and MRR for each stage:
    - Naive (vector only)
    - structure-aware chunking
    - hybrid (BM25 + RRF)
    - reranker
- For answers, use an LLM-as-judge for faithfulness (is it grounded?) and correctness.
- Update above data into table in your README.

