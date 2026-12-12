import os
import re
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest
from google import genai
from google.genai import types
from app.schemas import GroundedResponse

# Load OPENAI_API_KEY from the .env file in the root directory
load_dotenv()

# 1. Initialize Persistent ChromaDB (saves vectors permanently in ./chroma_db folder)
DB_PATH = "./chroma_db"
chroma_client = chromadb.PersistentClient(path=DB_PATH)

# Configure OpenAI embedding model (used for both indexing documents and embedding user queries)
# openai_ef = OpenAIEmbeddingFunction(
#     api_key=os.environ.get("OPENAI_API_KEY"),
#     model_name="text-embedding-3-small"
# )

# Load existing collection from disk or create it if this is the first run
collection = chroma_client.get_or_create_collection(
    name="company_policies_local"
    # embedding_function=openai_ef
)

# 2. Global runtime state holding the keyword index and local CPU reranker
rag_state = {
    "chunks": [],
    "bm25": None,
    "ranker": Ranker(model_name="ms-marco-MiniLM-L-12-v2")  # ~40MB fast local reranker
}

# Helper function to clean and split text into lowercase words for BM25 keyword search
def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

# 3. Sync BM25 Index with ChromaDB Disk Storage
def sync_bm25_from_db():
    """Fetches all stored chunks from ChromaDB on disk and rebuilds the BM25 keyword index."""
    stored_data = collection.get()

    if not stored_data["ids"]:
        rag_state["chunks"] = []
        rag_state["bm25"] = None
        return

    loaded_chunks = []
    for doc_id, text, meta in zip(stored_data["ids"], stored_data["documents"], stored_data["metadatas"]):
        loaded_chunks.append({"id": doc_id, "text": text, "metadata": meta})

    rag_state["chunks"] = loaded_chunks
    tokenized_corpus = [_tokenize(c["text"]) for c in loaded_chunks]
    rag_state["bm25"] = BM25Okapi(tokenized_corpus)
    print(f"Synced {len(loaded_chunks)} chunks from disk into BM25.")

# 4. Save New PDF Chunks to Persistent Storage
def index_chunks(chunks: list[dict]):
    """Upserts new chunks into ChromaDB on disk and refreshes the BM25 keyword index."""
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks]
    )
    sync_bm25_from_db()

# 5. Get List of All Stored PDF Filenames
def get_stored_documents() -> list[str]:
    return sorted({c["metadata"]["source"] for c in rag_state["chunks"]})

# Delete all chunks belonging to a specific PDF and refresh BM25
def delete_document_from_db(filename: str) -> int:
    """Deletes all chunks matching source == filename from ChromaDB and rebuilds BM25."""
    # Find all chunk IDs belonging to this file
    existing = collection.get(where={"source": filename})
    ids_to_delete = existing["ids"]

    if not ids_to_delete:
        return 0

    # Delete from persistent ChromaDB on disk
    collection.delete(ids=ids_to_delete)

    # Rebuild in-memory BM25 index so deleted chunks are no longer searchable
    sync_bm25_from_db()
    return len(ids_to_delete)

# 6. Hybrid Search + Rerank + Grounded OpenAI Generation
def generate_grounded_answer(question: str, filter_by_file: str | None = None) -> GroundedResponse:
    chunks = rag_state["chunks"]
    bm25 = rag_state["bm25"]

    # Optional filter if user only wants to search inside one specific PDF
    where_filter = {"source": filter_by_file} if filter_by_file else None

    # Step A: Vector Similarity Search (finds semantic meaning)
    vec_results = collection.query(
        query_texts=[question],
        n_results=min(10, len(chunks)),
        where=where_filter
    )
    vec_ids = vec_results["ids"][0]

    # Step B: BM25 Keyword Search (finds exact policy codes, numbers, and acronyms)
    bm25_scores = bm25.get_scores(_tokenize(question))
    valid_indices = [
        i for i, score in enumerate(bm25_scores)
        if score > 0 and (not filter_by_file or chunks[i]["metadata"]["source"] == filter_by_file)
    ]
    top_bm25_indices = sorted(valid_indices, key=lambda i: bm25_scores[i], reverse=True)[:10]
    bm25_ids = [chunks[i]["id"] for i in top_bm25_indices]

    # Step C: Merge Vector + Keyword rankings using Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    for rank, doc_id in enumerate(vec_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (60 + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (60 + rank + 1)

    chunk_lookup = {c["id"]: c for c in chunks}
    candidate_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:15]
    passages = [
        {"id": cid, "text": chunk_lookup[cid]["text"], "meta": chunk_lookup[cid]["metadata"]}
        for cid in candidate_ids
    ]

    # Step D: FlashRank Cross-Encoder Reranking (picks top 3 most accurate passages)
    reranked = rag_state["ranker"].rerank(RerankRequest(query=question, passages=passages))[:3]

    # Format the top 3 passages with clear file and page headers for the LLM
    context_blocks = [
        f"[File: {item['meta']['source']} | Page {item['meta']['page']}]\n{item['text']}"
        for item in reranked
    ]
    formatted_context = "\n\n---\n\n".join(context_blocks)

    # Step E: Call Google Gemini (Free Tier) with strict grounding & Pydantic schema
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    # system_prompt = (
    #     "You are a strict company policy assistant. Answer questions using ONLY the provided PDF excerpts. "
    #     "Do not guess or use outside knowledge. Every claim must include exact source_file, page_number, "
    #     "and exact_quote in citations. If the context does not answer the question, set 'is_answered_from_context' to False."
    # )
    system_prompt = (
    "You are a helpful and knowledgeable HR assistant. Answer the employee's question clearly. "
    "Use the provided PDF excerpts as a starting point, and feel free to use general corporate HR best practices "
    "to give a complete, helpful answer if the document doesn't cover everything."
    )


    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"PDF Excerpts:\n{formatted_context}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=GroundedResponse,
            temperature=0.0,
        ),
    )

    return response.parsed
