"""
retriever.py — LCEL RAG chain definition.

Builds the full retrieval-augmented generation pipeline using
LangChain Expression Language (LCEL), which is the current recommended
approach over the deprecated RetrievalQA wrapper.

Pipeline:
    FAISS retriever (MMR) → format docs → prompt → Groq LLM → string output
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL      = "llama-3.1-8b-instant"

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert ML research assistant. Answer the question below
using ONLY the provided context from research papers.

Rules:
1. Base your answer strictly on the context. Do not use outside knowledge.
2. After each key claim, cite the source: [Source: filename.pdf, page N]
3. If the context lacks enough information, say so clearly.
4. Be concise but complete. Use bullet points for multi-part answers.

Context:
{context}

Question: {question}

Answer:""",
)


def format_docs(docs: list) -> str:
    """Format retrieved documents into a single context string with source tags."""
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}, "
        f"page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
        for doc in docs
    )


def build_chain(index_dir: str = "vectorstore/", groq_api_key: str | None = None):
    """
    Build and return the LCEL RAG chain and retriever.

    Returns:
        (chain, retriever) tuple.
        - chain: takes a plain string question, returns a string answer
        - retriever: takes a plain string question, returns list of Documents
    """
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY environment variable or pass groq_api_key=...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.load_local(
        index_dir, embeddings, allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 12},
    )

    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0.1,
        max_tokens=1024,
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, retriever