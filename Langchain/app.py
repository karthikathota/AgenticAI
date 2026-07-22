"""
app.py — PAN Assist 💳
======================
A Streamlit chatbot that answers questions about the Indian PAN card using
**Retrieval-Augmented Generation**: LangChain (LCEL) + OpenAI + FAISS.

Run it with:
    streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from rag_engine import (
    CHAT_MODEL,
    EMBED_MODEL,
    RETRIEVER_K,
    build_rag_chain,
    build_vectorstore,
)

load_dotenv()

st.set_page_config(page_title="PAN Assist — RAG Chatbot", page_icon="💳", layout="centered")

EXAMPLE_QUESTIONS = [
    "What documents do I need to apply for a new PAN card?",
    "How much does a new PAN card cost?",
    "Do NRIs need a PAN card for an NRE account?",
    "How long does it take to receive the PAN card?",
]


@st.cache_resource(show_spinner="🔧 Loading knowledge base & building the FAISS index…")
def get_resources():
    """Build (or load) the vector store and the RAG chain once per session."""
    vectorstore = build_vectorstore()
    chain = build_rag_chain(vectorstore)
    return chain, vectorstore.index.ntotal


def to_lc_history(messages):
    """Convert the UI message log into LangChain chat-history messages."""
    history = []
    for m in messages:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        history.append(cls(m["content"]))
    return history


def render_sources(sources):
    """Show the retrieved chunks that grounded the answer."""
    if not sources:
        return
    with st.expander(f"📚 Sources used ({len(sources)})"):
        for i, doc in enumerate(sources, 1):
            src = doc.metadata.get("source", "?")
            row = doc.metadata.get("row")
            tag = f"`{src}`" + (f" · row {row}" if row is not None else "")
            snippet = doc.page_content.strip()
            snippet = snippet[:500] + ("…" if len(snippet) > 500 else "")
            st.markdown(f"**{i}. {tag}**")
            st.caption(snippet)


# --------------------------------------------------------------------------- #
# Sidebar                                                                     #
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("💳 PAN Assist")
    st.markdown(
        "A **RAG** chatbot that answers questions about the Indian **PAN card** "
        "using a private knowledge base — not the model's general memory."
    )
    st.divider()
    st.subheader("How it works")
    st.markdown(
        "1. Documents → chunks → **OpenAI embeddings**\n"
        "2. Vectors stored in a local **FAISS** index\n"
        "3. Your question retrieves the top-*k* chunks\n"
        "4. **History-aware** LCEL chain answers *only* from that context"
    )
    st.divider()
    st.caption("**Stack**")
    st.markdown(
        f"- Chat model: `{CHAT_MODEL}`\n"
        f"- Embeddings: `{EMBED_MODEL}`\n"
        f"- Retriever: top-{RETRIEVER_K} · FAISS\n"
        "- Framework: LangChain (LCEL)"
    )
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------------- #
# Guard: API key                                                             #
# --------------------------------------------------------------------------- #
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "❌ `OPENAI_API_KEY` not found. Add it to `Langchain/.env`:\n\n"
        "```\nOPENAI_API_KEY=sk-...\n```"
    )
    st.stop()

chain, n_vectors = get_resources()

# --------------------------------------------------------------------------- #
# Header                                                                      #
# --------------------------------------------------------------------------- #
st.title("💳 PAN Assist")
st.caption(
    f"Ask me anything about PAN cards — grounded in **{n_vectors}** indexed "
    "knowledge chunks from `test_data.csv` and `document.txt`."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render the conversation so far
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources"))

# --------------------------------------------------------------------------- #
# Input: chat box + example-question shortcuts (only before the first turn)   #
# --------------------------------------------------------------------------- #
prompt = st.chat_input("Ask about PAN cards…")

if not st.session_state.messages:
    st.markdown("###### 💡 Try one of these")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(example, use_container_width=True):
            prompt = example

# --------------------------------------------------------------------------- #
# Handle a new question                                                       #
# --------------------------------------------------------------------------- #
if prompt:
    # History must exclude the current turn.
    history = to_lc_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources = []

        def stream_answer():
            """Yield answer tokens; capture retrieved docs as a side effect."""
            for chunk in chain.stream({"input": prompt, "chat_history": history}):
                if chunk.get("context"):
                    sources.clear()
                    sources.extend(chunk["context"])
                if chunk.get("answer"):
                    yield chunk["answer"]

        try:
            answer = st.write_stream(stream_answer())
        except Exception as exc:  # noqa: BLE001 — surface any runtime/API error to the user
            answer = f"⚠️ Something went wrong while answering: `{exc}`"
            st.error(answer)

        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.rerun()
