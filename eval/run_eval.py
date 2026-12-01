"""Evaluate retrieval (Recall@5, MRR) across stages and optional LLM-as-judge."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.generation.answer import GROQ_MODEL, generate_answer
from src.index.bm25_store import load_index
from src.index.vector_store import EMBED_MODEL
from src.retrieval.hybrid import bm25_search, hybrid_search, vector_search
from src.retrieval.rerank import RERANK_MODEL, rerank

QUESTIONS_PATH = Path("eval/questions.json")
RESULTS_PATH = Path("eval/results.json")


def is_hit(hit: dict, gold_doc: str, gold_section: str) -> bool:
    """Check if a retrieved chunk matches the gold document and section prefix."""
    meta = hit.get("metadata", {})
    doc_match = meta.get("doc_name") == gold_doc
    sec = meta.get("section", "")
    sec_match = sec.startswith(gold_section) if gold_section else True
    return doc_match and sec_match


def score_retrieval(hits: list[dict], gold_doc: str, gold_section: str) -> tuple[float, float]:
    """Return (recall@5, mrr) for a single query's top-5 results."""
    for rank, hit in enumerate(hits[:5], start=1):
        if is_hit(hit, gold_doc, gold_section):
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def judge_answer(client: Groq, question: str, expected: str, answer: str) -> dict:
    """Use Groq as an LLM-as-judge for faithfulness and correctness (1-5 scale)."""
    prompt = (
        "Score the generated GST answer on two criteria from 1 to 5 (5 = best).\n"
        f"Question: {question}\n"
        f"Reference Answer: {expected}\n"
        f"Generated Answer: {answer}\n\n"
        'Return ONLY valid JSON: {"faithfulness": <1-5>, "correctness": <1-5>}'
    )
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = resp.choices[0].message.content.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"faithfulness": 0, "correctness": 0}


def run_eval(limit: int | None = None, use_judge: bool = False) -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if limit:
        questions = questions[:limit]

    embed_model = SentenceTransformer(EMBED_MODEL)
    bm25_payload = load_index()
    reranker = CrossEncoder(RERANK_MODEL)

    groq_client = None
    if use_judge:
        load_dotenv()
        groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

    stages = ["Vector Only", "BM25 Only", "Hybrid (BM25 + RRF)", "Hybrid + Reranker"]
    metrics = {s: {"recall": [], "mrr": []} for s in stages}
    judge_scores = {"faithfulness": [], "correctness": []}
    details = []

    for item in questions:
        q = item["question"]
        g_doc, g_sec = item["gold_doc"], item["gold_section"]

        vec_hits = vector_search(q, top_k=5, model=embed_model)
        bm25_hits = bm25_search(q, top_k=5, payload=bm25_payload)
        hyb_hits = hybrid_search(q, top_k=12, model=embed_model, bm25_payload=bm25_payload)
        rerank_hits = rerank(q, hyb_hits, top_k=5, model=reranker)

        stage_hits = {
            "Vector Only": vec_hits,
            "BM25 Only": bm25_hits,
            "Hybrid (BM25 + RRF)": hyb_hits[:5],
            "Hybrid + Reranker": rerank_hits,
        }

        row = {"id": item["id"], "question": q, "gold": f"{g_doc} | {g_sec}"}
        for name, hits in stage_hits.items():
            rec, mrr = score_retrieval(hits, g_doc, g_sec)
            metrics[name]["recall"].append(rec)
            metrics[name]["mrr"].append(mrr)
            row[name] = {"recall@5": rec, "mrr": round(mrr, 4)}

        if use_judge and groq_client:
            gen = generate_answer(q, rerank_hits)
            j = judge_answer(groq_client, q, item["expected_answer"], gen["answer"])
            judge_scores["faithfulness"].append(j.get("faithfulness", 0))
            judge_scores["correctness"].append(j.get("correctness", 0))
            row["judge"] = j

        details.append(row)
        print(f"[{item['id']:02d}/{len(questions)}] Rerank R@5={row['Hybrid + Reranker']['recall@5']} MRR={row['Hybrid + Reranker']['mrr']}")

    print("\n| Stage | Recall@5 | MRR |")
    print("| --- | --- | --- |")
    for s in stages:
        r5 = sum(metrics[s]["recall"]) / len(questions)
        mrr = sum(metrics[s]["mrr"]) / len(questions)
        print(f"| {s} | {r5:.3f} | {mrr:.3f} |")

    if use_judge and judge_scores["faithfulness"]:
        f_avg = sum(judge_scores["faithfulness"]) / len(questions)
        c_avg = sum(judge_scores["correctness"]) / len(questions)
        print(f"\nLLM-as-Judge (1-5): Faithfulness={f_avg:.2f}, Correctness={c_avg:.2f}")

    RESULTS_PATH.write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {RESULTS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Run only first N questions.")
    ap.add_argument("--judge", action="store_true", help="Also score answers with Groq LLM-as-judge.")
    args = ap.parse_args()
    run_eval(limit=args.limit, use_judge=args.judge)
