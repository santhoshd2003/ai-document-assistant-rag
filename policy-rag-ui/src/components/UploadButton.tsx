import React from "react";

interface UploadButtonProps {
  isUploading: boolean;
  onUpload: (file: File) => Promise<void>;
}

export function UploadButton({ isUploading, onUpload }: UploadButtonProps) {
  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    await onUpload(file);
    e.target.value = "";
  };

  return (
    <label className="upload-btn">
      {isUploading ? "Indexing PDF..." : "+ Upload Policy PDF"}
      <input
        type="file"
        accept=".pdf"
        onChange={handleFileChange}
        disabled={isUploading}
        hidden
      />
    </label>
  );
}
