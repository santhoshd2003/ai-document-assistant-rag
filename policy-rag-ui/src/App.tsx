import "./App.css";
import { usePolicyRag } from "./hooks/usePolicyRag";
import { Sidebar } from "./components/Sidebar";
import { ChatPanel } from "./components/ChatPanel";

export default function App() {
  const {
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
  } = usePolicyRag();

  return (
    <div className="layout">
      <Sidebar
        documents={documents}
        selectedFile={selectedFile}
        isUploading={isUploading}
        onSelectFile={setSelectedFile}
        onUpload={handleUpload}
        onDelete={handleDelete}
      />

      <ChatPanel
        selectedFile={selectedFile}
        messages={messages}
        isAsking={isAsking}
        error={error}
        onAsk={handleAsk}
      />
    </div>
  );
}
