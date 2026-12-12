import os
import shutil
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import GroundedResponse, QuestionRequest
from app.parser import parse_and_chunk_pdf
from app.rag_engine import (
    rag_state,
    sync_bm25_from_db,
    index_chunks,
    get_stored_documents,
    delete_document_from_db,
    generate_grounded_answer,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    sync_bm25_from_db()
    yield

app = FastAPI(
    title="AI Document Assistant API",
    lifespan=lifespan
)

# Enable CORS so your React frontend (localhost:5173) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_policy_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    os.makedirs("uploaded_pdfs", exist_ok=True)
    file_path = os.path.join("uploaded_pdfs", file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks = parse_and_chunk_pdf(file_path)
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in this PDF.")

    index_chunks(chunks)

    return {
        "status": "success",
        "filename": file.filename,
        "chunks_indexed": len(chunks),
        "total_chunks_in_db": len(rag_state["chunks"])
    }

@app.get("/documents")
async def list_documents():
    return {
        "stored_documents": get_stored_documents(),
        "total_chunks": len(rag_state["chunks"])
    }

@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    deleted_count = delete_document_from_db(filename)
    if deleted_count == 0:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")

    # Also remove the raw PDF from uploaded_pdfs folder if it exists
    raw_path = os.path.join("uploaded_pdfs", filename)
    if os.path.exists(raw_path):
        os.remove(raw_path)

    return {"status": "deleted", "filename": filename, "chunks_removed": deleted_count}

@app.post("/ask", response_model=GroundedResponse)
async def ask_policy_question(payload: QuestionRequest):
    if not rag_state["chunks"]:
        raise HTTPException(status_code=400, detail="Database is empty. Please upload a PDF first.")

    return generate_grounded_answer(
        question=payload.question,
        filter_by_file=payload.filter_by_file
    )
