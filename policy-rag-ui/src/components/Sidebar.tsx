import { UploadButton } from "./UploadButton";

interface SidebarProps {
  documents: string[];
  selectedFile: string;
  isUploading: boolean;
  onSelectFile: (filename: string) => void;
  onUpload: (file: File) => Promise<void>;
  onDelete: (filename: string) => Promise<void>;
}

export function Sidebar({
  documents,
  selectedFile,
  isUploading,
  onSelectFile,
  onUpload,
  onDelete,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <h2>AI PDF Assistant</h2>
      <p className="subtitle">Grounded RAG with Citations</p>

      <UploadButton isUploading={isUploading} onUpload={onUpload} />

      <div className="doc-section">
        <h3>Search Scope</h3>
        <button
          className={`doc-item ${selectedFile === "ALL" ? "active" : ""}`}
          onClick={() => onSelectFile("ALL")}
        >
          All Documents ({documents.length})
        </button>

        {documents.map((doc) => (
          <div
            key={doc}
            className={`doc-row ${selectedFile === doc ? "active" : ""}`}
          >
            <button
              className="doc-name"
              onClick={() => onSelectFile(doc)}
              title={doc}
            >
              {doc}
            </button>
            <button
              className="delete-btn"
              onClick={() => onDelete(doc)}
              title="Delete PDF"
            >
              ✕
            </button>
          </div>
        ))}
      </div>
    </aside>
  );
}
