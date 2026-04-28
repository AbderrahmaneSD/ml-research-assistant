"""
evaluate.py — Quantitative RAG evaluation using RAGAS.

Metrics computed:
  - Faithfulness:       Is the answer grounded in retrieved context?
  - Answer Relevancy:   Does the answer address the question asked?
  - Context Precision:  Are retrieved chunks actually relevant?

Usage:
    cd ml-research-assistant
    python evaluation/evaluate.py

Requirements:
    - GROQ_API_KEY environment variable must be set
    - FAISS index must exist at vectorstore/ (run app/ingest.py first)
"""

import os
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from app.retriever import build_chain


# ---------------------------------------------------------------------------
# Evaluation Q&A set
# Hand-written ground-truth answers based on the actual paper content.
# ---------------------------------------------------------------------------

EVAL_QUESTIONS = [
    {
        "question": "What is the core innovation of the Transformer architecture?",
        "ground_truth": (
            "The Transformer relies entirely on an attention mechanism to draw global "
            "dependencies between input and output, dispensing with recurrence and "
            "convolutions entirely. The self-attention mechanism allows the model to "
            "attend to all positions in the sequence simultaneously."
        ),
    },
    {
        "question": "How does LoRA reduce the number of trainable parameters?",
        "ground_truth": (
            "LoRA freezes the pre-trained model weights and injects trainable rank "
            "decomposition matrices into each layer of the Transformer architecture. "
            "Instead of updating the full weight matrix W, it represents the update "
            "as BA where B and A are low-rank matrices, greatly reducing the number "
            "of trainable parameters."
        ),
    },
    {
        "question": "What training objective does BERT use?",
        "ground_truth": (
            "BERT uses two unsupervised tasks: Masked Language Modeling (MLM), where "
            "15% of tokens are masked and the model predicts them, and Next Sentence "
            "Prediction (NSP), where the model predicts whether two sentences are "
            "consecutive in the original text."
        ),
    },
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== ML Research Assistant — RAGAS Evaluation ===\n")

    # Build LCEL chain and retriever
    print("Loading RAG chain...")
    chain, retriever = build_chain(index_dir="vectorstore/")

    # Collect RAG outputs for each question
    print("Running questions through pipeline...")
    data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    for item in EVAL_QUESTIONS:
        q = item["question"]
        print(f"  → {q[:65]}...")

        answer = chain.invoke(q)
        docs   = retriever.invoke(q)

        data["question"].append(q)
        data["answer"].append(answer)
        data["contexts"].append([doc.page_content for doc in docs])
        data["ground_truth"].append(item["ground_truth"])

    # Build RAGAS dataset
    dataset = Dataset.from_dict(data)

    # Judge LLM and embeddings for RAGAS
    judge_llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.environ["GROQ_API_KEY"],
        temperature=0,
    )
    judge_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Run evaluation
    print("\nRunning RAGAS evaluation...")
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    # Display results
    df = results.to_pandas()

    print("\n" + "=" * 50)
    print("  RAGAS Evaluation Results")
    print("=" * 50)

    metric_cols = [c for c in ["faithfulness", "answer_relevancy", "context_precision"] if c in df.columns]

    for _, row in df.iterrows():
        print(f"\n  Q: {row['user_input'][:60]}")
        for m in metric_cols:
            val = row[m]
            print(f"     {m:<25} {val:.3f}" if str(val) != "nan" else f"     {m:<25} —")

    print("\n" + "-" * 50)
    print("  Average scores:")
    aggregate = {}
    for m in metric_cols:
        score = float(df[m].mean())
        aggregate[m] = score
        bar = "█" * int(score * 20)
        print(f"  {m:<25} {score:.3f}  {bar}")

    # Save results to JSON
    output_path = Path("evaluation/results.json")
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps({
        "aggregate": aggregate,
        "per_question": df[["user_input"] + metric_cols].to_dict(orient="records"),
    }, indent=2))

    print(f"\n✅ Results saved to {output_path}")


if __name__ == "__main__":
    main()