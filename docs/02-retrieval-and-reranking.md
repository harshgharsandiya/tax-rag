# 2. Indexing, Hybrid Retrieval & Reranking

**Files**: [vector_store.py](../src/index/vector_store.py) · [bm25_store.py](../src/index/bm25_store.py) · [hybrid.py](../src/retrieval/hybrid.py) · [rerank.py](../src/retrieval/rerank.py)

## Why Two Indexes?

- **Vector Search (`BAAI/bge-small-en-v1.5`)** understands *meaning* (e.g., `"180 days non-payment"` matches `"one hundred and eighty days"`).
- **BM25 (`rank_bm25`)** excels at *exact identifiers* (e.g., `"Section 16(2)"`, `"Circular 248/05/2025-GST"`, `"GTA"`, `"SPL-01"`).

Neither alone is enough—combining both gives high recall on both conceptual and citation-heavy GST queries.

## Retrieval Pipeline

```text
Query ──► Vector Search (Chroma cosine, top 12) ─┐
      └── BM25 Search (BM25Okapi, top 12)       ─┴──► RRF Fusion (k=60) ──► top 12
                                                                               │
                                                                               ▼
                                                              Cross-Encoder Reranker
                                                              (BAAI/bge-reranker-base)
                                                                               │
                                                                               ▼
                                                                       Top 5 Chunks
```

1. **Reciprocal Rank Fusion (`rrf_fuse`)**:
   Instead of trying to normalize incompatible raw scores (cosine `0..1` vs BM25 `0..50`), RRF scores each chunk purely by its **rank** in each list:
   $$\text{RRF}(d) = \sum_{r \in \text{lists}} \frac{1}{60 + \text{rank}_r(d)}$$
   Chunks that appear high in *both* lists get boosted naturally.
2. **Cross-Encoder Reranking (`rerank`)**:
   - Bi-encoders (vector search) encode query and chunk *separately*—fast, but less precise.
   - `BAAI/bge-reranker-base` reads `(query, chunk)` **together** with full cross-attention for the top 12 candidates and picks the best **5** chunks.
   - In our 40-question benchmark, this improved Recall@5 from `0.875` (Vector Only) to **`0.925`** and MRR from `0.748` to **`0.838`**.
