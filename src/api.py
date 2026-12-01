"""FastAPI backend for the GST RAG Assistant."""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.generation.answer import generate_answer, stream_answer
from src.index.bm25_store import load_index
from src.index.vector_store import EMBED_MODEL
from src.retrieval.hybrid import hybrid_search
from src.retrieval.rerank import RERANK_MODEL, rerank

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load embedding model, BM25 index, and reranker once at startup."""
    state["embed_model"] = SentenceTransformer(EMBED_MODEL)
    state["bm25_payload"] = load_index()
    state["reranker"] = CrossEncoder(RERANK_MODEL)
    yield
    state.clear()


app = FastAPI(title="GST Assistant API", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    history: list[dict[str, str]] | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    groq_api_key: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[dict]
    weak_retrieval: bool
    trace: dict = Field(default_factory=dict)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    candidates = hybrid_search(
        req.question,
        top_k=12,
        model=state["embed_model"],
        bm25_payload=state["bm25_payload"],
    )
    top_chunks = rerank(
        req.question,
        candidates,
        top_k=req.top_k,
        model=state["reranker"],
    )
    result = generate_answer(
        req.question,
        top_chunks,
        history=req.history,
        api_key=req.groq_api_key,
    )
    return AskResponse(**result)


@app.post("/ask/stream")
def ask_stream_endpoint(req: AskRequest) -> StreamingResponse:
    """Stream status steps, retrieval trace, and LLM answer tokens as NDJSON."""
    def event_stream():
        try:
            yield json.dumps({"type": "status", "text": "Searching vector & BM25 indexes..."}) + "\n"
            candidates = hybrid_search(
                req.question,
                top_k=12,
                model=state["embed_model"],
                bm25_payload=state["bm25_payload"],
            )

            yield json.dumps({"type": "status", "text": f"Reranking {len(candidates)} candidates..."}) + "\n"
            top_chunks = rerank(
                req.question,
                candidates,
                top_k=req.top_k,
                model=state["reranker"],
            )

            for event in stream_answer(
                req.question,
                top_chunks,
                history=req.history,
                api_key=req.groq_api_key,
            ):
                yield json.dumps(event) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "text": str(exc)}) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
