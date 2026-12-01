"""Streamlit UI for the GST Assistant."""

import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="GST Assistant", page_icon="⚖️", layout="centered")
st.title("GST Assistant")
st.caption("Ask questions over CGST/IGST Acts, Rules, CBIC Circulars, FAQs, and Return Guides.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("API Configuration")
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get a free key at https://console.groq.com/keys",
    ).strip()
    if not groq_api_key:
        st.info("Optional: enter your Groq API key for AI answers. Without a key, matching GST passages are shown.")

    st.divider()
    st.subheader("Sample Questions")
    samples = [
        "What are the conditions for claiming input tax credit under Section 16(2)?",
        "Has Point 6 of Circular 238/32/2024-GST regarding Section 128A been withdrawn?",
        "Is input tax credit allowed on demo vehicles under Section 17(5)?",
        "What is the GST rate on GTA services without input tax credit?",
    ]
    for q in samples:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def render_trace(trace: dict) -> None:
    if not trace:
        return
    with st.expander("Thinking & Retrieval Process", expanded=False):
        status = "Weak retrieval (fallback triggered)" if trace.get("weak_retrieval") else "Grounded retrieval passed"
        st.markdown(
            f"- **Status**: {status} (`top_score={trace.get('top_score')}`, "
            f"`threshold={trace.get('min_rerank_score')}`)\n"
            f"- **Model**: `{trace.get('model')}`"
        )
        for idx, ch in enumerate(trace.get("retrieved_chunks", []), start=1):
            st.markdown(
                f"**{idx}. {ch.get('doc_name')} | {ch.get('section')} (p.{ch.get('page')})** "
                f"— rerank score: `{ch.get('score')}`"
            )
            st.caption(ch.get("preview", "") + "...")


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources & Citations ({len(citations)})"):
        for c in citations:
            label = f"**{c.get('doc_name')}** | {c.get('section')} (p.{c.get('page')})"
            if c.get("date"):
                label += f" | {c['date']}"
            if c.get("source_url"):
                st.markdown(f"- [{label}]({c['source_url']}) — score: `{c.get('score')}`")
            else:
                st.markdown(f"- {label} — score: `{c.get('score')}`")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_trace(msg.get("trace", {}))
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_citations(msg.get("citations", []))

prompt = st.chat_input("Ask a GST question...") or st.session_state.pop("pending_question", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1][-6:]
    ]

    with st.chat_message("assistant"):
        trace_data: dict = {}
        citations_data: list[dict] = []
        full_answer = ""
        status_box = st.empty()
        trace_box = st.empty()
        answer_box = st.empty()

        try:
            resp = requests.post(
                f"{API_URL}/ask/stream",
                json={"question": prompt, "history": history, "groq_api_key": groq_api_key},
                stream=True,
                timeout=120,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            st.error(f"Could not reach API at {API_URL}: {exc}")
            st.stop()

        for raw_line in resp.iter_lines(chunk_size=1, decode_unicode=True):
            if not raw_line:
                continue
            event = json.loads(raw_line)
            if event["type"] == "status":
                status_box.caption(f"⏳ {event['text']}")
            elif event["type"] == "trace":
                status_box.empty()
                trace_data = event["trace"]
                with trace_box.container():
                    render_trace(trace_data)
            elif event["type"] == "token":
                full_answer += event["text"]
                answer_box.markdown(full_answer + "▌")
            elif event["type"] == "done":
                citations_data = event.get("citations", [])
            elif event["type"] == "error":
                status_box.empty()
                st.error(f"Error: {event['text']}")
                st.stop()

        status_box.empty()
        answer_box.markdown(full_answer)
        render_citations(citations_data)

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "citations": citations_data,
        "trace": trace_data,
    })
