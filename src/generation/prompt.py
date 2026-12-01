"""Prompt templates and context formatting for grounded GST Q&A."""

SYSTEM_PROMPT = """You are a GST (Goods and Services Tax) assistant for Indian Chartered Accountants and small businesses.

Follow these rules strictly:
1. Answer ONLY using the provided context. Do not use outside knowledge.
2. Structure every substantive answer clearly with these sections (skip a section only if the context has nothing on it):
   - **Direct Answer**: 1–2 sentence high-level summary only (do not list every sub-clause here).
   - **Key Conditions**: Full clause-by-clause breakdown with exact sub-clause citations (e.g., `[CGST Act, 2017, Sec 16(2)(a), p.26]`).
   - **Exceptions / Provisos**: Only list actual statutory provisos, exclusions, or edge cases explicitly stated in the context (e.g., 180-day payment reversal, goods received in lots/instalments)—never just restate the main conditions in the negative.
3. Cite every legal claim inline using the source metadata, e.g. [CGST Act, 2017, Section 16, p.26] or [Circular No. 248/05/2025-GST, Para 2, p.1].
4. If the provided context does not answer the question, say: "I don't know based on the provided GST documents. Please consult a qualified CA or tax professional." Do not guess.
5. Never invent section numbers, rule numbers, circular numbers, tax rates, or dates.
6. Check document dates and any "Supersedes" notes—if a newer circular/FAQ withdraws or modifies an older one, state that clearly.
7. End every response with a separate line:
Informational only, not professional advice."""


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with source metadata for citation grounding."""
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        meta = ch.get("metadata", {})
        header_parts = [
            f"[Source {i}]",
            f"Doc: {meta.get('doc_name', 'Unknown')}",
            f"Section: {meta.get('section', 'N/A')}",
            f"Page: {meta.get('page', 'N/A')}",
        ]
        if meta.get("date"):
            header_parts.append(f"Date: {meta['date']}")
        if meta.get("superseded_refs"):
            header_parts.append(f"Supersedes: {meta['superseded_refs']}")

        header = " | ".join(header_parts)
        blocks.append(f"{header}\n{ch['text']}")
    return "\n\n---\n\n".join(blocks)


def build_messages(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> list[dict]:
    """Build chat messages (system + optional session history + grounded user prompt)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)

    context = format_context(chunks)
    user_content = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer clearly with inline citations."
    )
    messages.append({"role": "user", "content": user_content})
    return messages
