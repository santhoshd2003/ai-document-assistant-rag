import { useState, useEffect, useCallback } from "react";
import type { ChatMessage } from "../types/rag";
import {
  fetchDocumentsApi,
  uploadPolicyPdfApi,
  deletePolicyPdfApi,
  askPolicyQuestionApi,
} from "../api/policyApi";

export function usePolicyRag() {
  const [documents, setDocuments] = useState<string[]>([]);
  const [selectedFile, setSelectedFile] = useState<string>("ALL");
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isAsking, setIsAsking] = useState<boolean>(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [error, setError] = useState<string | null>(null);

  const loadDocuments = useCallback(async () => {
    try {
      const docs = await fetchDocumentsApi();
      setDocuments(docs);
    } catch {
      setError("Cannot connect to FastAPI backend on port 8000.");
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  const handleUpload = async (file: File) => {
    setIsUploading(true);
    setError(null);
    try {
      await uploadPolicyPdfApi(file);
      await loadDocuments();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Error uploading file.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (filename: string) => {
    setError(null);
    try {
      await deletePolicyPdfApi(filename);
      if (selectedFile === filename) {
        setSelectedFile("ALL");
      }
      await loadDocuments();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : `Failed to delete ${filename}.`);
    }
  };

  const handleAsk = async (questionText: string) => {
    const trimmed = questionText.trim();
    if (!trimmed || isAsking) return;

    setError(null);
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setIsAsking(true);

    try {
      const filter = selectedFile === "ALL" ? null : selectedFile;
      const response = await askPolicyQuestionApi(trimmed, filter);

      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: response.answer, groundedData: response },
      ]);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Error querying assistant.");
    } finally {
      setIsAsking(false);
    }
  };

  return {
    documents,
    selectedFile,
    setSelectedFile,
    isUploading,
    isAsking,
    messages,
    error,
    handleUpload,
    handleDelete,
    handleAsk,
  };
}
