# Evaluation Benchmark (`ca-rag`)

Detailed retrieval benchmark across **40 GST Q&A scenarios** ([questions.json](questions.json)) evaluated against **1,369 indexed chunks** (23 official GST PDFs).

## Setup & Metrics

- **Corpus**: CGST Act 2017, IGST Act 2017, CGST Rules 2017, 8 CBIC Circulars (2024–2025), 4 GST Council / E-Way Bill / Trader FAQs, Rate Notification 11/2017-CT(R), and 4 Return Filing Guides (GSTR-1, 3B, 9).
- **Stages compared**:
  1. **Vector Only**: `BAAI/bge-small-en-v1.5` (ChromaDB cosine similarity, top 5)
  2. **BM25 Only**: `rank_bm25` (`BM25Okapi` keyword search, top 5)
  3. **Hybrid (BM25 + RRF)**: Reciprocal Rank Fusion (`k=60`) over top 12 vector + BM25 results, top 5
  4. **Hybrid + Reranker**: `BAAI/bge-reranker-base` cross-encoder reranking top 12 RRF candidates → top 5
- **Metrics**:
  - **Avg Recall@5**: fraction of queries where the gold document + section appears in top 5.
  - **Avg MRR**: mean reciprocal rank (`1 / rank`) of the first matching chunk in top 5.

## Overall Results (40 Questions)

| Stage | Hits (out of 40) | Avg Recall@5 | Avg MRR |
| --- | --- | --- | --- |
| Vector Only (`bge-small-en-v1.5`) | 35 | 0.875 | 0.748 |
| BM25 Only (`rank_bm25`) | 36 | 0.900 | 0.700 |
| Hybrid (BM25 + RRF) | 36 | 0.900 | 0.775 |
| **Hybrid + Reranker (`bge-reranker-base`)** | **37** | **0.925** | **0.838** |

- **Gain from Vector Only → Hybrid + Reranker**: **+5.0% Recall@5** (`0.875` → `0.925`) and **+0.090 MRR** (`0.748` → `0.838`).

## Breakdown by Document Type (Hybrid + Reranker)

| Document Type | Questions | Hits | Avg Recall@5 | Avg MRR |
| --- | --- | --- | --- | --- |
| Acts (`act`, Q1–Q16) | 16 | 16 | 1.000 | 0.938 |
| Rules (`rule`, Q17–Q20) | 4 | 2 | 0.500 | 0.500 |
| Circulars (`circular`, Q21–Q28) | 8 | 8 | 1.000 | 0.813 |
| FAQs (`faq`, Q29–Q33) | 5 | 4 | 0.800 | 0.800 |
| Rate Notifications (`rate`, Q34–Q36) | 3 | 3 | 1.000 | 1.000 |
| Return Guides (`guide`, Q37–Q40) | 4 | 4 | 1.000 | 0.875 |

## Notable Wins & Failure Analysis

- **Cross-Encoder Rescue (Q2 — 180-day payment reversal)**: Vector Only and Hybrid (RRF) missed `Section 16` in top 5 (`0.0`), while BM25 recalled it into the candidate pool and `bge-reranker-base` promoted it to **Rank #1 (`1.000` MRR)**.
- **Circular Ranking Boost (Q21–Q28)**: On CBIC circulars, Vector Only achieved `0.448` MRR while Hybrid + Reranker reached **`0.813` MRR** (`1.000` Recall@5), including **Q26** (Circular `248/05/2025-GST` withdrawing Point 6 of Circular `238/32/2024-GST`) at **Rank #1**.
- **Remaining 3 Misses (Q19 `Rule 86B`, Q20 `Rule 138`, Q33 `E-Way Bill FAQs`)**:
  - `Rule 86B` and `Rule 138` are missed due to rule heading/amendment formatting in `cgst_rules_2017.pdf` (last updated Dec 2022).
  - `E-Way Bill FAQs` (`faq_eway_bill.pdf`) uses a different question layout not matched by `RE_FAQ_Q`, causing its chunks to fall under `Intro`.

## Reproducing

```powershell
# Retrieval benchmark (Recall@5 + MRR)
python -m eval.run_eval

# Full benchmark including Groq LLM-as-Judge (Faithfulness & Correctness)
python -m eval.run_eval --judge
```
