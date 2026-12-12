import React, { useState } from "react";
import type { ChatMessage } from "../types/rag";

interface ChatPanelProps {
  selectedFile: string;
  messages: ChatMessage[];
  isAsking: boolean;
  error: string | null;
  onAsk: (question: string) => Promise<void>;
}

export function ChatPanel({
  selectedFile,
  messages,
  isAsking,
  error,
  onAsk,
}: ChatPanelProps) {
  const [question, setQuestion] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || isAsking) return;

    const currentQ = question;
    setQuestion("");
    await onAsk(currentQ);
  };

  return (
    <main className="chat-panel">
      <header className="chat-header">
        <span>
          Searching:{" "}
          <strong>
            {selectedFile === "ALL" ? "All Uploaded PDFs" : selectedFile}
          </strong>
        </span>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <div className="messages">
        {messages.length === 0 && (
          <div className="empty-state">
            Upload a PDF on the left and ask any question. Every answer is
            verified against your document with exact page citations.
          </div>
        )}

        {messages.map((msg, idx) => (
          <div key={idx} className={`message ${msg.role}`}>
            {msg.role === "assistant" && msg.groundedData && (
              <div
                className={`badge ${
                  msg.groundedData.is_answered_from_context
                    ? "verified"
                    : "unverified"
                }`}
              >
                {msg.groundedData.is_answered_from_context
                  ? "✓ Verified from Document"
                  : "⚠ Not Found in Document"}
              </div>
            )}

            <p className="msg-text">{msg.content}</p>

            {msg.groundedData && msg.groundedData.citations.length > 0 && (
              <div className="citations">
                <h4>Sources & Verbatim Quotes:</h4>
                {msg.groundedData.citations.map((cit, cIdx) => (
                  <div key={cIdx} className="citation-card">
                    <div className="citation-meta">
                      <span>📄 {cit.source_file}</span>
                      <span className="page-pill">Page {cit.page_number}</span>
                    </div>
                    <blockquote>"{cit.exact_quote}"</blockquote>
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}

        {isAsking && (
          <div className="message assistant loading">
            Searching hybrid index & reranking passages...
          </div>
        )}
      </div>

      <form className="input-bar" onSubmit={handleSubmit}>
        <input
          type="text"
          placeholder="Ask a question about your uploaded PDFs..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={isAsking}
        />
        <button type="submit" disabled={isAsking || !question.trim()}>
          Ask
        </button>
      </form>
    </main>
  );
}
