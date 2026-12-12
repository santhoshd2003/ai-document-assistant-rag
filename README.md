AI Document Assistant (Grounded Multi-PDF RAG System)

A full-stack Retrieval-Augmented Generation (RAG) web application that parses multi-page PDF documents—including complex tables and layouts—indexes them into a persistent hybrid search engine, and delivers strictly grounded answers with verifiable page-level citations and verbatim quotes.

Key Features

• Layout-Aware Document Parsing: Uses IBM Docling to extract clean Markdown text and preserve multi-column table structures along with exact page metadata.
• Hybrid Retrieval + Reranking: Combines dense vector similarity (ChromaDB) with sparse keyword matching (BM25) via Reciprocal Rank Fusion (RRF), followed by FlashRank cross-encoder reranking (ms-marco-MiniLM-L-12-v2).
• Anti-Hallucination Guardrails: Enforces Pydantic structured output schemas (is_answered_from_context, exact_quote, page_number) and strict system instructions so the model refuses to guess when information is missing from the source documents.
• Interactive Full-Stack UI: Built with React, TypeScript, and Vite, supporting multi-PDF uploads, single-document or cross-document search filtering, document deletion, and expandable citation cards.

Tech Stack

• Backend: Python, FastAPI, Uvicorn, Pydantic
• AI & Retrieval: IBM Docling, LangChain Text Splitters, ChromaDB, Rank-BM25, FlashRank, Google GenAI / OpenAI
• Frontend: React, TypeScript, Vite, CSS

Project Structure
├── policy-rag-api/          # FastAPI backend & RAG pipeline
│   ├── app/
│   │   ├── main.py          # API endpoints (/upload, /documents, /ask, /delete)
│   │   ├── parser.py        # Docling PDF-to-Markdown parser & chunker
│   │   ├── rag_engine.py    # Hybrid search, FlashRank reranker & LLM grounding
│   │   └── schemas.py       # Pydantic request/response models
│   └── requirements.txt
└── policy-rag-ui/           # React + TypeScript frontend
    └── src/
        ├── api/             # REST API client functions
        ├── hooks/           # Custom React hook for RAG state management
        ├── components/      # Modular Sidebar, UploadButton & ChatPanel components
        └── types/           # Shared TypeScript interfaces


Local Setup & Installation


1. Backend Setup (policy-rag-api)

bash
cd policy-rag-api
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate
# Activate virtual environment (Mac/Linux)
# source venv/bin/activate

pip install -r requirements.txt
Use code with caution.
Create a .env file inside policy-rag-api/ and add your API key:
env
GEMINI_API_KEY=your_api_key_here
Use code with caution.
Start the FastAPI server:
bash
uvicorn app.main:app --reload
Use code with caution.

2. Frontend Setup (policy-rag-ui)

Open a second terminal:
bash
cd policy-rag-ui
npm install
npm run dev
Use code with caution.
Open http://localhost:5173 in your browser to upload PDFs and start querying your documents.