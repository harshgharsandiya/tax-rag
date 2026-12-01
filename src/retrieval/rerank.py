"""Cross-encoder reranker using BAAI/bge-reranker-base."""

from sentence_transformers import CrossEncoder

RERANK_MODEL = "BAAI/bge-reranker-base"


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    model: CrossEncoder | None = None,
) -> list[dict]:
    """Re-score hybrid retrieval candidates with a cross-encoder and return top_k."""
    if not candidates:
        return []

    reranker = model or CrossEncoder(RERANK_MODEL)
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    reranked = [
        {**c, "score": round(float(score), 4)}
        for c, score in zip(candidates, scores)
    ]
    reranked.sort(key=lambda x: x["score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    from src.retrieval.hybrid import hybrid_search

    test_query = "What is the GST rate on Goods Transport Agency (GTA) services when input tax credit is not taken?"
    candidates = hybrid_search(test_query, top_k=20)
    for rank, hit in enumerate(rerank(test_query, candidates, top_k=5), start=1):
        meta = hit["metadata"]
        print(f"{rank}. [{hit['score']}] {meta.get('doc_name')} | {meta.get('section')} (p.{meta.get('page')})")
