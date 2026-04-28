"""Streamlit UI for the RAG chatbot."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.config import get_settings
from src.loader import chunks_to_documents, load_any
from src.rag import stream_answer
from src.vectorstore import index_documents


st.set_page_config(page_title="RAG Chatbot for PDFs", page_icon="📄", layout="wide")
st.title("📄 RAG Chatbot for PDFs")
st.caption("Upload PDFs, ask questions, get cited answers.")


def _ingest_uploaded_files(files, settings) -> int:
    """Save uploads to a temp dir, chunk them, and add to the vector store."""
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            path = Path(tmp) / f.name
            path.write_bytes(f.getbuffer())
            chunks = load_any(path, settings.chunk_size, settings.chunk_overlap)
            docs = chunks_to_documents(chunks)
            total += index_documents(docs, settings)
    return total


with st.sidebar:
    st.header("⚙️ Settings")
    settings = get_settings()
    st.write(f"**LLM:** `{settings.llm_model}`")
    st.write(f"**Embeddings:** `{settings.embed_model}`")
    st.write(f"**Chunk size:** {settings.chunk_size}  /  overlap {settings.chunk_overlap}")
    st.write(f"**Top-k:** {settings.top_k}")
    if not settings.openai_api_key:
        st.error("OPENAI_API_KEY not set. Add it to your .env file.")

    st.divider()
    st.header("📚 Upload PDFs")
    uploaded = st.file_uploader("Drop one or more PDFs", type=["pdf", "txt"], accept_multiple_files=True)
    if uploaded and st.button("Ingest", type="primary"):
        with st.spinner("Chunking and embedding..."):
            n = _ingest_uploaded_files(uploaded, settings)
        st.success(f"Indexed {n} chunks.")


# ---- chat ----
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**[{s['index']}]** `{s['source']}` — page {s['page']}")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


question = st.chat_input("Ask something about your documents")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full = ""
        sources = []
        for token, srcs in stream_answer(question, settings):
            full += token
            sources = srcs
            placeholder.markdown(full + "▌")
        placeholder.markdown(full)

        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"**[{s.index}]** `{s.source}` — page {s.page}")
                st.caption(s.text[:400] + ("..." if len(s.text) > 400 else ""))

    st.session_state.history.append({
        "role": "assistant",
        "content": full,
        "sources": [
            {"index": s.index, "source": s.source, "page": s.page, "text": s.text}
            for s in sources
        ],
    })
