import React, { useRef, useState } from "react";

export default function UploadDropzone({ files, onChange }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  const addFiles = (fileList) => {
    const incoming = Array.from(fileList).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!incoming.length) return;
    const existingKeys = new Set(files.map((f) => `${f.name}:${f.size}`));
    const merged = [...files, ...incoming.filter((f) => !existingKeys.has(`${f.name}:${f.size}`))];
    onChange(merged);
  };

  const removeAt = (idx) => {
    const copy = files.slice();
    copy.splice(idx, 1);
    onChange(copy);
  };

  return (
    <div>
      <div
        className={`dropzone${dragging ? " drag" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          addFiles(e.dataTransfer.files);
        }}
      >
        <div style={{ fontSize: 28, marginBottom: 6 }}>📄</div>
        <strong>Drop PDFs here, or click to browse</strong>
        <div className="hint" style={{ marginTop: 4 }}>You can select multiple files - each one will be processed as a separate document.</div>
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf"
          multiple
          hidden
          onChange={(e) => { addFiles(e.target.files); e.target.value = ""; }}
        />
      </div>

      {files.length > 0 && (
        <div className="file-chip-list">
          {files.map((f, i) => (
            <div className="file-chip" key={`${f.name}-${i}`}>
              <span>{f.name}</span>
              <span className="hint">{(f.size / 1024 / 1024).toFixed(1)} MB</span>
              <button type="button" onClick={() => removeAt(i)} title="Remove">✕</button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
