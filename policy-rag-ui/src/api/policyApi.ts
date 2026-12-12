import type { DocumentsListResponse, GroundedResponse } from "../types/rag";

const API_BASE = "http://127.0.0.1:8000";

export async function fetchDocumentsApi(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/documents`);
  if (!res.ok) {
    throw new Error("Failed to fetch stored documents.");
  }
  const data: DocumentsListResponse = await res.json();
  return data.stored_documents || [];
}

export async function uploadPolicyPdfApi(file: File): Promise<void> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Upload failed.");
  }
}

export async function deletePolicyPdfApi(filename: string): Promise<void> {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
    method: "DELETE",
  });

  if (!res.ok) {
    throw new Error(`Failed to delete ${filename}.`);
  }
}

export async function askPolicyQuestionApi(
  question: string,
  filterByFile: string | null
): Promise<GroundedResponse> {
  const res = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      filter_by_file: filterByFile,
    }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to get an answer.");
  }

  return res.json();
}
