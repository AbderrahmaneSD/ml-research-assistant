"""
api.py — FastAPI wrapper around the RAG chain.

Endpoints:
    GET  /health        → liveness check
    POST /ask           → ask a question, get answer + citations
    POST /ingest        → trigger re-ingestion of papers (optional)

Run:
    uvicorn app.api:app --reload --port 8000
"""

import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.retriever import RAGChain


app = FastAPI(
    title="ML Research Assistant API",
    description="RAG over ML papers — LangChain + FAISS + Groq LLaMA 3",
    version="1.0.0",
)

INDEX_DIR = os.getenv("INDEX_DIR", "vectorstore/")

# Load chain once at startup
_chain: RAGChain | None = None


def get_chain() -> RAGChain:
    global _chain
    if _chain is None:
        if not Path(INDEX_DIR).exists():
            raise HTTPException(
                status_code=503,
                detail="Vector store not found. Run ingest.py first.",
            )
        _chain = RAGChain(index_dir=INDEX_DIR)
    return _chain


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QuestionRequest(BaseModel):
    question: str

class SourceCitation(BaseModel):
    source: str
    page: int
    snippet: str

class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceCitation]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "index_dir": INDEX_DIR}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    """
    Ask a question over the indexed ML papers.

    Example:
        curl -X POST http://localhost:8000/ask \\
             -H "Content-Type: application/json" \\
             -d '{"question": "What is LoRA?"}'
    """
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    chain  = get_chain()
    result = chain.ask(request.question)

    return AnswerResponse(
        question=request.question,
        answer=result["answer"],
        sources=[SourceCitation(**s) for s in result["sources"]],
    )
