"""Groq LLM answer generation with weak-retrieval fallback, grouped citations, and trace."""

import os
from dotenv import load_dotenv
from groq import Groq

from src.generation.prompt import build_messages

GROQ_MODEL = "openai/gpt-oss-120b"
MIN_RERANK_SCORE = 0.25
WEAK_RETRIEVAL_MSG = (
    "I don't know based on the provided GST documents. "
    "Please consult a qualified CA or tax professional.\n\n"
    "Informational only, not professional advice."
)


def extract_citations(chunks: list[dict]) -> list[dict]:
    """Group chunks by (doc_name, section) and format page ranges (e.g., 2-3)."""
    grouped: dict[tuple, dict] = {}
    for ch in chunks:
        meta = ch.get("metadata", {})
        key = (meta.get("doc_name"), meta.get("section"))
        page = meta.get("page")
        score = ch.get("score") or 0.0

        if key not in grouped:
            grouped[key] = {
                "doc_name": meta.get("doc_name"),
                "doc_type": meta.get("doc_type"),
                "section": meta.get("section"),
                "pages": [page] if page is not None else [],
                "date": meta.get("date"),
                "source_url": meta.get("source_url"),
                "score": score,
            }
        else:
            if page is not None and page not in grouped[key]["pages"]:
                grouped[key]["pages"].append(page)
            grouped[key]["score"] = max(grouped[key]["score"], score)

    citations = []
    for item in grouped.values():
        pages = sorted(item.pop("pages"))
        if not pages:
            page_str = "N/A"
        elif len(pages) == 1:
            page_str = str(pages[0])
        else:
            page_str = f"{pages[0]}-{pages[-1]}"
        citations.append({**item, "page": page_str})
    return citations


def build_trace(chunks: list[dict], weak_retrieval: bool, model: str) -> dict:
    """Build a compact retrieval & reasoning trace for the UI expander."""
    return {
        "model": model,
        "weak_retrieval": weak_retrieval,
        "min_rerank_score": MIN_RERANK_SCORE,
        "top_score": chunks[0].get("score") if chunks else 0.0,
        "retrieved_chunks": [
            {
                "doc_name": c.get("metadata", {}).get("doc_name"),
                "section": c.get("metadata", {}).get("section"),
                "page": c.get("metadata", {}).get("page"),
                "score": c.get("score"),
                "preview": c.get("text", "")[:220].replace("\n", " "),
            }
            for c in chunks
        ],
    }


def generate_answer(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    model: str = GROQ_MODEL,
) -> dict:
    """Generate a grounded answer from reranked chunks using Groq."""
    if not chunks or chunks[0].get("score", 0.0) < MIN_RERANK_SCORE:
        return {
            "answer": WEAK_RETRIEVAL_MSG,
            "citations": [],
            "weak_retrieval": True,
            "trace": build_trace(chunks, weak_retrieval=True, model=model),
        }

    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file or environment.")

    client = Groq(api_key=api_key)
    messages = build_messages(query, chunks, history=history)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
    )

    return {
        "answer": response.choices[0].message.content.strip(),
        "citations": extract_citations(chunks),
        "weak_retrieval": False,
        "trace": build_trace(chunks, weak_retrieval=False, model=model),
    }


def stream_answer(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    model: str = GROQ_MODEL,
):
    """Yield trace first, then answer tokens from Groq, then final citations."""
    weak = not chunks or chunks[0].get("score", 0.0) < MIN_RERANK_SCORE
    yield {"type": "trace", "trace": build_trace(chunks, weak_retrieval=weak, model=model)}

    if weak:
        yield {"type": "token", "text": WEAK_RETRIEVAL_MSG}
        yield {"type": "done", "citations": [], "weak_retrieval": True}
        return

    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file or environment.")

    client = Groq(api_key=api_key)
    messages = build_messages(query, chunks, history=history)
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield {"type": "token", "text": delta}

    yield {
        "type": "done",
        "citations": extract_citations(chunks),
        "weak_retrieval": False,
    }


def ask(query: str, top_k: int = 5, history: list[dict] | None = None) -> dict:
    """End-to-end RAG: hybrid search -> rerank -> Groq answer with citations."""
    from src.retrieval.hybrid import hybrid_search
    from src.retrieval.rerank import rerank

    candidates = hybrid_search(query, top_k=20)
    top_chunks = rerank(query, candidates, top_k=top_k)
    return generate_answer(query, top_chunks, history=history)


if __name__ == "__main__":
    test_query = "Has Point 6 of Circular 238/32/2024-GST regarding Section 128A been withdrawn?"
    res = ask(test_query)
    print(res["answer"])
    print("\nCitations:", res["citations"])
