export interface Citation {
  source_file: string;
  page_number: number;
  exact_quote: string;
}

export interface GroundedResponse {
  is_answered_from_context: boolean;
  answer: string;
  citations: Citation[];
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  groundedData?: GroundedResponse;
}

export interface DocumentsListResponse {
  stored_documents: string[];
  total_chunks: number;
}
