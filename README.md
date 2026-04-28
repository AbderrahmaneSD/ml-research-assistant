# ML Research Assistant — RAG over ML Papers

Ask natural language questions over a corpus of machine learning papers, grounded strictly in the source documents with page-level citations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbderrahmaneSD/ml-research-assistant/blob/main/notebooks/01_rag_pipeline.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

![Demo](assets/demo.png)

---

## Overview

Large language models hallucinate when asked about specific technical content they were not trained on, or when precise sourcing matters. This project addresses that by building a **Retrieval-Augmented Generation (RAG)** pipeline that:

- Indexes any collection of PDF papers into a local FAISS vector store
- Retrieves the most semantically relevant chunks at query time using Maximum Marginal Relevance
- Passes only the retrieved context to the LLM, preventing hallucination
- Returns answers with explicit citations — paper name and page number

The system is evaluated quantitatively using RAGAS, covering faithfulness, answer relevancy, and context precision.

---

## Demo

Example question: *"What are the differences between BERT and GPT?"*

The assistant retrieves relevant chunks from `bert.pdf` and answers using only that content, citing the exact page. It will explicitly say when the indexed papers do not contain enough information to answer — rather than guessing.

---

## Architecture

```
PDF papers (arXiv or local)
        │
        ▼
  PyPDFLoader (LangChain)
        │  extracts text page by page, preserves metadata
        ▼
  RecursiveCharacterTextSplitter
        │  chunk_size=800, overlap=100
        ▼
  HuggingFace Embeddings
        │  sentence-transformers/all-MiniLM-L6-v2
        │  384-dimensional dense vectors, runs locally
        ▼
  FAISS Vector Store
        │  persisted to disk, reloaded between sessions
        ▼
  MMR Retriever
        │  top-k=4, fetch_k=12, diversity-aware
        ▼
  Groq LLaMA 3.1 8B
        │  ~200 tokens/s, free tier
        ▼
  Answer + source citations
        │
        ├── Gradio UI  (shareable public link via Colab)
        └── FastAPI    (REST endpoint for integration)
```

**Why LCEL instead of RetrievalQA?**
LangChain Expression Language (LCEL) is the current recommended way to compose chains. It gives explicit control over each step, easier debugging, and native streaming support — unlike the deprecated `RetrievalQA` wrapper.

---

## Quickstart — Google Colab

The fastest way to run this project with zero local setup.

**1. Open the notebook**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbderrahmaneSD/ml-research-assistant/blob/main/notebooks/01_rag_pipeline.ipynb)

**2. Get a free Groq API key**

Sign up at [console.groq.com](https://console.groq.com) — no credit card required. Create an API key and store it as a Colab Secret named `GROQ_API_KEY` (key icon in the left sidebar).

**3. Run all cells**

The notebook downloads five foundational ML papers from arXiv, builds the FAISS index, and launches a Gradio interface with a public shareable link at the bottom.

---

## Local Setup

```bash
git clone https://github.com/AbderrahmaneSD/ml-research-assistant
cd ml-research-assistant
pip install -r requirements.txt
```

Set your Groq API key:
```bash
# Windows
set GROQ_API_KEY=your_key_here

# Mac / Linux
export GROQ_API_KEY=your_key_here
```

Drop your PDFs into `data/papers/`, then:

```bash
# Step 1 — index papers
python app/ingest.py --papers_dir data/papers/

# Step 2 — launch Gradio UI
python app/ui.py

# Or launch the FastAPI service
uvicorn app.api:app --reload --port 8000
```

API usage:
```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "How does LoRA reduce trainable parameters?"}'
```

---

## Evaluation — RAGAS

A common failure mode in RAG systems is retrieval that surfaces irrelevant chunks, or generation that drifts from the retrieved context. This project uses [RAGAS](https://docs.ragas.io) to measure both.

| Metric | What it measures | Score |
|---|---|---|
| Faithfulness | Fraction of answer claims supported by retrieved context | 0.643* |
| Answer Relevancy | How directly the answer addresses the question | 0.940 |
| Context Precision | Proportion of retrieved chunks that are actually relevant | 0.722 |

*Faithfulness is computed on 2/3 questions. RAGAS evaluates faithfulness by sending
parallel generation requests to the judge LLM — Groq's free tier enforces `n=1` per
request, which caused one evaluation job to time out. Full coverage requires a paid
inference tier or batched requests with retry logic.

**Notes on the scores:**
- Answer relevancy of 0.94 is the strongest result — when relevant context is retrieved,
  the LLM answers directly and on-topic with high consistency.
- Context precision of 0.72 indicates that roughly 72% of retrieved chunks genuinely
  contributed to the answer. The remaining 28% were neighboring chunks pulled in by MMR
  that were topically adjacent but not directly useful — a known tradeoff of top-k retrieval.
- Faithfulness of 0.64 is partially affected by the rate limit issue described above.
  On the two questions that completed evaluation, the LLM stayed grounded in the
  retrieved context for the majority of its claims.
- Scores computed on a 3-question evaluation set over 5 papers using LLaMA 3.1 8B
  as the judge model.

Run evaluation yourself:
```bash
python evaluation/evaluate.py
```

---

## Project Structure

```
ml-research-assistant/
│
├── notebooks/
│   └── 01_rag_pipeline.ipynb      # Full pipeline — designed to run in Colab
│
├── app/
│   ├── ingest.py                  # PDF loading, chunking, FAISS indexing
│   ├── retriever.py               # LCEL RAG chain definition
│   ├── ui.py                      # Gradio chat interface
│   └── api.py                     # FastAPI REST wrapper
│
├── evaluation/
│   └── evaluate.py                # RAGAS evaluation script
│
├── data/
│   └── papers/                    #  PDF files 
│
├── vectorstore/                   # FAISS index (auto-created, git-ignored)
├── assets/
│   └── demo.png                   # Screenshot of running UI
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Papers Indexed

| Paper | Topic |
|---|---|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., 2017 | Transformer architecture |
| [BERT](https://arxiv.org/abs/1810.04805) — Devlin et al., 2018 | Bidirectional pretraining |
| [LoRA](https://arxiv.org/abs/2106.09685) — Hu et al., 2021 | Parameter-efficient fine-tuning |
| [InstructGPT](https://arxiv.org/abs/2203.02155) — Ouyang et al., 2022 | RLHF and instruction tuning |
| [RAG](https://arxiv.org/abs/2005.11401) — Lewis et al., 2020 | Retrieval-augmented generation |

---

## Design Decisions

**FAISS over managed vector databases** — FAISS runs entirely locally with no external API dependency, making the project fully reproducible. Switching to Pinecone or Chroma for production is a one-line change since LangChain abstracts the interface.

**Groq over OpenAI** — Groq's free tier provides LLaMA 3.1 8B at approximately 200 tokens per second with no credit card required. `ChatGroq` is a drop-in replacement for `ChatOpenAI` in LangChain.

**MMR retrieval** — Maximum Marginal Relevance balances relevance and diversity when selecting chunks. Standard similarity search can return near-identical chunks from adjacent paragraphs. MMR avoids this, improving answer coverage.

**Strict grounding prompt** — The system prompt instructs the LLM to refuse to answer when context is insufficient, rather than falling back to parametric knowledge. This is verifiable in the RAGAS faithfulness score.

---

## Potential Extensions

- [ ] Conversational memory for multi-turn dialogue
- [ ] LangGraph agent with web search fallback when papers lack the answer
- [ ] Re-ranking with Cohere Rerank to improve context precision
- [ ] Deployment to Hugging Face Spaces for a permanent public URL
- [ ] Hybrid search (dense + BM25 sparse) for better recall on technical terms

---

## License

MIT