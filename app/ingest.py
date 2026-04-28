"""
ingest.py — Load PDF papers, chunk them, embed with sentence-transformers,
and store in a local FAISS vector index.

Usage:
    python app/ingest.py --papers_dir data/papers/ --index_dir vectorstore/
"""

import argparse
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE      = 800   # characters per chunk
CHUNK_OVERLAP   = 100   # overlap between consecutive chunks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_pdfs(papers_dir: Path) -> list:
    """Load all PDFs from a directory into LangChain Document objects."""
    pdf_paths = list(papers_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {papers_dir}")

    all_docs = []
    for path in pdf_paths:
        print(f"  Loading: {path.name}")
        loader = PyPDFLoader(str(path))
        docs   = loader.load()
        # Tag each chunk with the source filename for citations
        for doc in docs:
            doc.metadata["source"] = path.name
        all_docs.extend(docs)

    print(f"Loaded {len(all_docs)} pages from {len(pdf_paths)} PDFs.")
    return all_docs


def chunk_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def build_vectorstore(chunks: list, index_dir: Path):
    """Embed chunks and save FAISS index to disk."""
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Building FAISS index (this may take a moment)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    print(f"FAISS index saved to: {index_dir}")
    return vectorstore


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into FAISS vector store.")
    parser.add_argument("--papers_dir", default="data/papers/", type=Path)
    parser.add_argument("--index_dir",  default="vectorstore/",  type=Path)
    args = parser.parse_args()

    print("=== ML Research Assistant — Ingestion ===")
    docs   = load_pdfs(args.papers_dir)
    chunks = chunk_documents(docs)
    build_vectorstore(chunks, args.index_dir)
    print("\n✅ Ingestion complete. Run `python app/ui.py` to start the chat interface.")


if __name__ == "__main__":
    main()
