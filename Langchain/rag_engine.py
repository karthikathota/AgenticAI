"""
rag_engine.py
=============
Core Retrieval-Augmented Generation (RAG) engine for **PAN Assist**.

Built on LangChain 1.x using **LCEL** (LangChain Expression Language) so the whole
pipeline is a single, composable, streamable `Runnable`. The engine:

  1. Loads the knowledge base — a CSV of Q&A pairs (`test_data.csv`) plus a
     free-text explainer (`document.txt`) — into LangChain `Document`s.
  2. Splits the free text into overlapping, markdown-aware chunks and embeds
     everything with OpenAI embeddings.
  3. Persists / loads the vectors in a local **FAISS** index.
  4. Assembles a *history-aware* conversational RAG chain that:
       - reformulates a follow-up question into a standalone query using the
         chat history (only when history exists — saves an LLM call on turn 1),
       - retrieves the most relevant chunks,
       - answers **strictly from the retrieved context** (grounded, low
         hallucination), while returning the source documents for citation.

The public surface is intentionally tiny: `build_vectorstore()` and
`build_rag_chain()`.
"""

from __future__ import annotations

import os
from operator import itemgetter
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableBranch, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "test_data.csv"
DOC_PATH = BASE_DIR / "document.txt"
INDEX_DIR = BASE_DIR / "faiss_index"

# Load OPENAI_API_KEY (and optional model overrides) from Langchain/.env
load_dotenv(BASE_DIR / ".env")

# A "very good" default model; override via env without touching code.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# --------------------------------------------------------------------------- #
# 1. Knowledge base -> Documents                                              #
# --------------------------------------------------------------------------- #
def load_documents() -> List[Document]:
    """Load and chunk the knowledge base into retrievable `Document`s."""
    docs: List[Document] = []

    # (a) CSV — each row becomes one self-contained Q&A document. This keeps a
    #     question and its ideal answer together in a single retrievable unit.
    csv_docs = CSVLoader(
        file_path=str(CSV_PATH),
        csv_args={"delimiter": ","},
        encoding="utf-8",
    ).load()
    for d in csv_docs:
        d.metadata["source"] = "test_data.csv"
    docs.extend(csv_docs)

    # (b) Free-text explainer — split into overlapping, markdown-aware chunks so
    #     section headers stay attached to their content.
    text_docs = TextLoader(str(DOC_PATH), encoding="utf-8").load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    for d in splitter.split_documents(text_docs):
        d.metadata["source"] = "document.txt"
        docs.append(d)

    return docs


# --------------------------------------------------------------------------- #
# 2. Vector store (FAISS)                                                     #
# --------------------------------------------------------------------------- #
def build_vectorstore(force_rebuild: bool = False) -> FAISS:
    """Load the FAISS index from disk, or build & persist it if missing."""
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

    if INDEX_DIR.exists() and not force_rebuild:
        return FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,  # index is created by us, locally
        )

    docs = load_documents()
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(str(INDEX_DIR))
    return vectorstore


# --------------------------------------------------------------------------- #
# 3. Prompts                                                                  #
# --------------------------------------------------------------------------- #
CONTEXTUALIZE_SYSTEM = (
    "Given the chat history and the latest user question — which may reference "
    "context from the chat history — rewrite it as a standalone question that is "
    "fully understandable on its own. Do NOT answer the question; only reformulate "
    "it if necessary, otherwise return it unchanged."
)

QA_SYSTEM = (
    "You are 'PAN Assist', a precise and friendly assistant that answers questions "
    "about the Indian PAN (Permanent Account Number) card, with a focus on NRIs.\n\n"
    "Answer the user's question using ONLY the context below. If the answer is not "
    "in the context, say you don't have that information rather than guessing. "
    "Never invent fees, timelines, or document requirements. Be concise and format "
    "steps or requirements as clear bullet points when helpful.\n\n"
    "Context:\n{context}"
)


# --------------------------------------------------------------------------- #
# 4. History-aware conversational RAG chain (LCEL)                            #
# --------------------------------------------------------------------------- #
def _format_docs(docs: List[Document]) -> str:
    """Render retrieved documents into a single context string with source tags."""
    return "\n\n---\n\n".join(
        f"[source: {d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs
    )


def build_rag_chain(vectorstore: FAISS) -> Runnable:
    """Compose the full conversational RAG chain.

    Input:  ``{"input": str, "chat_history": list[BaseMessage]}``
    Output: ``{"input", "chat_history", "context": list[Document], "answer": str}``
    """
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=TEMPERATURE)
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

    # (a) Turn a possibly-contextual follow-up into a standalone question.
    #     On the first turn (no history) we skip the LLM and use the input as-is.
    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUALIZE_SYSTEM),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    question_rewriter = RunnableBranch(
        (
            lambda x: bool(x.get("chat_history")),
            contextualize_prompt | llm | StrOutputParser(),
        ),
        itemgetter("input"),  # default: no history -> use the raw question
    )

    # (b) Answer strictly from retrieved context, aware of the conversation.
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", QA_SYSTEM),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    # (c) Wire it together:
    #     rewrite question -> retrieve docs -> assign as `context`,
    #     then format context + answer with the LLM, keeping the docs for citation.
    retrieve_docs = question_rewriter | retriever
    answer_chain = (
        RunnablePassthrough.assign(context=lambda x: _format_docs(x["context"]))
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    return RunnablePassthrough.assign(context=retrieve_docs).assign(answer=answer_chain)
