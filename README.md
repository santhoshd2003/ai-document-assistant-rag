# AI Document Assistant (Grounded Multi-PDF RAG System)

A full-stack Retrieval-Augmented Generation (RAG) web application that parses multi-page PDF documents—including complex tables and layouts—indexes them into a persistent hybrid search engine, and delivers strictly grounded answers with verifiable page-level citations and verbatim quotes.

## Key Features
* **Layout-Aware Document Parsing:** Uses **IBM Docling** to extract clean Markdown text and preserve multi-column table structures along with exact page metadata.
* **Hybrid Retrieval + Reranking:** Combines dense vector similarity (**ChromaDB**) with sparse keyword matching (**BM25**) via **Reciprocal Rank Fusion (RRF)**, followed by **FlashRank** cross-encoder reranking (`ms-marco-MiniLM-L-12-v2`).
* **Anti-Hallucination Guardrails:** Enforces **Pydantic** structured output schemas (`is_answered_from_context`, `exact_quote`, `page_number`) and strict system instructions so the model refuses to guess when information is missing from the source documents.
* **Automated RAG Evaluation:** Includes a **RAGAS** evaluation pipeline (`context_recall`, `faithfulness`, `answer_relevancy`) paired with refusal-flag verification against a golden test set.
* **Interactive Full-Stack UI:** Built with **React, TypeScript, and Vite**, supporting multi-PDF uploads, single-document or cross-document search filtering, document deletion, and expandable citation cards.

## Tech Stack
* **Backend:** Python, FastAPI, Uvicorn, Pydantic
* **AI & Retrieval:** IBM Docling, LangChain Text Splitters, ChromaDB, Rank-BM25, FlashRank, Google GenAI / OpenAI
* **Evaluation:** RAGAS, Hugging Face Datasets, LangChain Google GenAI, HuggingFace Embeddings
* **Frontend:** React, TypeScript, Vite, CSS

## Project Structure
```text
├── policy-rag-api/          # FastAPI backend & RAG pipeline
│   ├── app/
│   │   ├── main.py          # API endpoints (/upload, /documents, /ask, /delete)
│   │   ├── parser.py        # Docling PDF-to-Markdown parser & chunker
│   │   ├── rag_engine.py    # Hybrid search, FlashRank reranker & LLM grounding
│   │   └── schemas.py       # Pydantic request/response models
│   ├── evals/
│   │   ├── eval_dataset.json
│   │   └── run_eval.py      # Automated RAGAS evaluation runner
│   └── requirements.txt
└── policy-rag-ui/           # React + TypeScript frontend
    └── src/
        ├── api/             # REST API client functions
        ├── hooks/           # Custom React hook for RAG state management
        ├── components/      # Modular Sidebar, UploadButton & ChatPanel components
        └── types/           # Shared TypeScript interfaces
```

## Evaluation Results (RAGAS)

An automated evaluation suite (`evals/run_eval.py`) grades the pipeline against a 6-question golden dataset (`evals/eval_dataset.json`) covering hybrid work, leave policies, travel reimbursement codes, and an out-of-scope guardrail trap question.

| Metric | Baseline (Run 1) | Tuned (Run 3) | Notes |
| :--- | :--- | :--- | :--- |
| **Guardrail Flag Accuracy** | 5/6 | **6/6** | Fixed PDF line wrapping (`insert_textbox`) so `Form SL-02` was preserved. |
| **Context Recall** | 0.42 avg (6 scored rows) | **1.00** (6/6 scored rows) | Complete page extraction plus retry configuration eliminated dropped rows. |
| **Faithfulness** | 0.88 avg (5 answerable rows) | **1.00** (5/5 answerable rows) | Exact-term system prompt rule eliminated paraphrased claims. |
| **Answer Relevancy (Scored)** | 0.00 on sick-leave row | **0.87** (sick leave), **0.79** (travel) | Remaining rows were rate-limited (`NaN`) on the free tier. |

### Running Evaluations Locally
```bash
cd policy-rag-api
python evals/run_eval.py
```

## Local Setup & Installation

### 1. Backend Setup (`policy-rag-api`)
```bash
cd policy-rag-api
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate
# Activate virtual environment (Mac/Linux)
# source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file inside `policy-rag-api/` and add your API key:
```env
GEMINI_API_KEY=your_api_key_here
```

Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```

### 2. Frontend Setup (`policy-rag-ui`)
Open a second terminal:
```bash
cd policy-rag-ui
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser to upload PDFs and start querying your documents.
