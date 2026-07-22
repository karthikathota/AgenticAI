# 💳 PAN Assist — RAG Chatbot (LangChain + OpenAI + FAISS)

A compact but production-shaped **Retrieval-Augmented Generation** proof-of-concept.
It answers questions about the Indian **PAN card** grounded in a private knowledge
base (`test_data.csv` + `document.txt`) instead of the model's general memory —
so answers stay accurate and the bot admits when it doesn't know.

Built with **LangChain 1.x (LCEL)**, **OpenAI**, **FAISS**, and **Streamlit**.

---

## ✨ What it demonstrates

- **Retrieval-Augmented Generation** end to end: load → chunk → embed → index → retrieve → generate.
- **Pure LCEL composition** — the whole pipeline is one streamable `Runnable`, not glued-together imperative code.
- **History-aware retrieval** — follow-ups like *"how long does **it** take?"* are rewritten into standalone questions using chat history before retrieval (and the rewrite LLM call is skipped on the first turn).
- **Grounded answers with citations** — the model answers *only* from retrieved context and the UI shows the exact source chunks.
- **Mixed source types** — structured Q&A rows (CSV) and free-form prose (TXT) in a single FAISS index.
- **Streaming UX** and a **persisted vector index** (built once, reused).

---

## 🧠 Architecture

```
                         ┌─────────────────────────────────────────────┐
                         │              INGESTION (once)               │
  test_data.csv  ─────►  │  CSVLoader  ─┐                              │
                         │              ├─►  Documents  ─► OpenAI       │
  document.txt   ─────►  │  TextLoader ─┘   (+ splitter)   Embeddings   │
                         │                                    │         │
                         │                                    ▼         │
                         │                             FAISS index ─────┼─► faiss_index/
                         └─────────────────────────────────────────────┘

                         ┌─────────────────────────────────────────────┐
   user question  ─────► │               QUERY (per turn)              │
   + chat history        │                                             │
                         │  history-aware rewrite ─► FAISS retriever   │
                         │            │                    │ top-k     │
                         │            ▼                    ▼           │
                         │      standalone Q         context chunks    │
                         │                                │            │
                         │        grounded QA prompt ◄────┘            │
                         │                │                            │
                         │              GPT-4o  ─► streamed answer      │
                         └─────────────────────────────────────────────┘  + sources
```

The LCEL chain (see [`rag_engine.py`](rag_engine.py)):

```python
RunnablePassthrough
    .assign(context = question_rewriter | retriever)   # retrieve (history-aware)
    .assign(answer  = format_context | qa_prompt | llm | StrOutputParser())
# → {"input", "chat_history", "context": [Document...], "answer": "..."}
```

---

## 📁 Files

| File | Purpose |
|------|---------|
| [`rag_engine.py`](rag_engine.py) | Core RAG engine: loaders, splitting, embeddings, FAISS, and the LCEL chain. |
| [`app.py`](app.py) | Streamlit chat UI — streaming answers, source citations, example prompts. |
| [`ingest.py`](ingest.py) | Optional CLI to pre-build / rebuild the FAISS index. |
| `test_data.csv` | Knowledge base: 40+ PAN-card Q&A pairs. |
| `document.txt` | Knowledge base: PAN-card explainer (markdown). |
| `requirements.txt` | Pinned dependencies (verified on Python 3.13). |
| `.env.example` | Template for your `OPENAI_API_KEY`. |

---

## 🚀 Run it

From the `Langchain/` directory:

```bash
# 1. Create & activate the virtual environment
python3 -m venv ../AgentiAIGithub
source ../AgentiAIGithub/bin/activate        # Windows: ..\AgentiAIGithub\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenAI key
cp .env.example .env
#   then edit .env and set OPENAI_API_KEY=sk-...

# 4. (Optional) pre-build the vector index
python ingest.py

# 5. Launch the chatbot
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

> **Cost:** the knowledge base is tiny, so building the index costs a fraction of a
> cent with `text-embedding-3-small`. Each answer is one `gpt-4o` call.

---

## ⚙️ Configuration

Set these in `.env` to override the defaults (no code changes needed):

| Variable | Default | Meaning |
|----------|---------|---------|
| `OPENAI_API_KEY` | — | **Required.** Your OpenAI key. |
| `CHAT_MODEL` | `gpt-4o` | Chat/answering model. |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model. |
| `TEMPERATURE` | `0.0` | Lower = more deterministic, grounded answers. |
| `RETRIEVER_K` | `4` | Number of chunks retrieved per question. |

After changing the source documents or `EMBED_MODEL`, rebuild the index:
`python ingest.py --force`.
