"""Hybrid search combining Chroma vector search and BM25 via Reciprocal Rank Fusion (RRF)."""

from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.index.bm25_store import BM25_PATH, load_index, tokenize
from src.index.vector_store import CHROMA_DIR, EMBED_MODEL, get_collection

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def vector_search(
    query: str,
    top_k: int = 20,
    chroma_dir: Path = CHROMA_DIR,
    model: SentenceTransformer | None = None,
) -> list[dict]:
    """Search ChromaDB by cosine similarity."""
    embedder = model or SentenceTransformer(EMBED_MODEL)
    query_vec = embedder.encode(BGE_QUERY_PREFIX + query, normalize_embeddings=True).tolist()

    res = get_collection(chroma_dir).query(query_embeddings=[query_vec], n_results=top_k)
    return [
        {
            "chunk_id": cid,
            "text": text,
            "metadata": meta,
            "score": round(1.0 - dist, 4),
        }
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def bm25_search(
    query: str,
    top_k: int = 20,
    index_path: Path = BM25_PATH,
    payload: dict | None = None,
) -> list[dict]:
    """Search the saved BM25 index by keyword score."""
    data = payload or load_index(index_path)
    scores = data["bm25"].get_scores(tokenize(query))
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            break
        ch = data["chunks"][idx]
        results.append({
            "chunk_id": ch["chunk_id"],
            "text": ch["text"],
            "metadata": ch["metadata"],
            "score": round(float(scores[idx]), 4),
        })
    return results


def rrf_fuse(
    ranked_lists: list[list[dict]],
    top_k: int = 20,
    k: int = 60,
) -> list[dict]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    rrf_scores: dict[str, float] = {}
    docs_by_id: dict[str, dict] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            docs_by_id.setdefault(cid, item)

    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    return [{**docs_by_id[cid], "score": round(rrf_scores[cid], 6)} for cid in sorted_ids]


def hybrid_search(
    query: str,
    top_k: int = 20,
    chroma_dir: Path = CHROMA_DIR,
    bm25_path: Path = BM25_PATH,
    model: SentenceTransformer | None = None,
    bm25_payload: dict | None = None,
) -> list[dict]:
    """Run vector + BM25 search and combine them with RRF."""
    vec_hits = vector_search(query, top_k=top_k, chroma_dir=chroma_dir, model=model)
    bm25_hits = bm25_search(query, top_k=top_k, index_path=bm25_path, payload=bm25_payload)
    return rrf_fuse([vec_hits, bm25_hits], top_k=top_k)


if __name__ == "__main__":
    test_query = "What is the GST rate on Goods Transport Agency (GTA) services when input tax credit is not taken?"
    for label, hits in [
        ("VECTOR", vector_search(test_query, top_k=5)),
        ("BM25", bm25_search(test_query, top_k=5)),
        ("HYBRID (RRF)", hybrid_search(test_query, top_k=5)),
    ]:
        print(f"\n--- {label} ---")
        for rank, hit in enumerate(hits, start=1):
            meta = hit["metadata"]
            print(f"{rank}. [{hit['score']}] {meta.get('doc_name')} | {meta.get('section')} (p.{meta.get('page')})")
