"""
ingest.py — build (or rebuild) the FAISS vector index from the source documents.

Usage:
    python ingest.py            # build only if the index is missing
    python ingest.py --force    # always rebuild from scratch

The Streamlit app builds the index automatically on first run, so this script is
optional — handy for pre-warming the index or refreshing it after the source
documents change.
"""

import sys

from rag_engine import INDEX_DIR, build_vectorstore

if __name__ == "__main__":
    force = "--force" in sys.argv
    print(f"Building FAISS index (force={force}) …")
    vectorstore = build_vectorstore(force_rebuild=force)
    print(f"✅ Index ready at '{INDEX_DIR}' with {vectorstore.index.ntotal} vectors.")
