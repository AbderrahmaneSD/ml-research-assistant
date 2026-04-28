"""
ui.py — Gradio chat interface for the ML Research Assistant.

Run:
    python app/ui.py

A public shareable link is printed to the console when share=True.
Works in Google Colab too — just run the cell and click the link.
"""

import os
import gradio as gr
from pathlib import Path
from app.retriever import RAGChain


# ---------------------------------------------------------------------------
# Load chain once at startup
# ---------------------------------------------------------------------------

INDEX_DIR = os.getenv("INDEX_DIR", "vectorstore/")

rag: RAGChain | None = None


def get_chain() -> RAGChain:
    global rag
    if rag is None:
        if not Path(INDEX_DIR).exists():
            raise RuntimeError(
                f"Vector store not found at '{INDEX_DIR}'. "
                "Run `python app/ingest.py` first."
            )
        rag = RAGChain(index_dir=INDEX_DIR)
    return rag


# ---------------------------------------------------------------------------
# Chat function
# ---------------------------------------------------------------------------

def chat(message: str, history: list) -> tuple[str, list]:
    """Process a user message and return the answer with formatted citations."""
    if not message.strip():
        return "", history

    try:
        chain  = get_chain()
        result = chain.ask(message)

        answer = result["answer"]

        # Append formatted citations block
        if result["sources"]:
            answer += "\n\n---\n**📄 Sources:**\n"
            for s in result["sources"]:
                answer += f"- **{s['source']}**, page {s['page']}\n"
                answer += f"  > _{s['snippet']}_\n"

    except RuntimeError as e:
        answer = f"⚠️ {e}"
    except Exception as e:
        answer = f"❌ Error: {e}"

    history.append((message, answer))
    return "", history


# ---------------------------------------------------------------------------
# Gradio UI layout
# ---------------------------------------------------------------------------

EXAMPLE_QUESTIONS = [
    "What is the core idea behind the Transformer architecture?",
    "How does LoRA reduce the number of trainable parameters?",
    "What is RLHF and how was it used in InstructGPT?",
    "What are the main differences between BERT and GPT pretraining?",
    "How does retrieval-augmented generation work?",
]

with gr.Blocks(title="ML Research Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 📚 ML Research Assistant
        Ask questions about machine learning papers. Answers are grounded in
        your indexed documents with source citations.

        > **Setup:** Run `python app/ingest.py --papers_dir data/papers/` to index PDFs first.
        """
    )

    chatbot = gr.Chatbot(
        label="Research Chat",
        height=480,
        show_copy_button=True,
        bubble_full_width=False,
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Ask a question about your ML papers...",
            show_label=False,
            scale=9,
        )
        submit_btn = gr.Button("Ask", variant="primary", scale=1)

    gr.Examples(
        examples=EXAMPLE_QUESTIONS,
        inputs=msg,
        label="Example questions",
    )

    clear_btn = gr.Button("Clear conversation", variant="secondary")

    # Wire up interactions
    submit_btn.click(chat, inputs=[msg, chatbot], outputs=[msg, chatbot])
    msg.submit(chat,       inputs=[msg, chatbot], outputs=[msg, chatbot])
    clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])

    gr.Markdown(
        """
        ---
        **Stack:** LangChain · FAISS · sentence-transformers · Groq LLaMA 3.1 · Gradio  
        **GitHub:** [ml-research-assistant](#)
        """
    )


if __name__ == "__main__":
    demo.launch(
        share=True,           # generates a public link — works in Colab too
        server_port=7860,
        show_error=True,
    )
