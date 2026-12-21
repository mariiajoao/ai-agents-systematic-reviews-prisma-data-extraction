import React, { useEffect, useMemo, useState } from "react";
import { api } from "../api.js";

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatTime(timestamp) {
  if (!Number.isFinite(timestamp)) return "";
  return new Date(timestamp * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export default function RunFiles({ runId, active = true }) {
  const [files, setFiles] = useState([]);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [limit, setLimit] = useState(500);
  const [total, setTotal] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const load = () => api.listRunFiles(runId, limit)
      .then((payload) => {
        if (!cancelled) {
          setFiles(payload.files || []);
          setTotal(payload.total ?? payload.files?.length ?? 0);
          setError("");
        }
      })
      .catch((e) => { if (!cancelled) setError(e.message); });
    load();
    const timer = active ? setInterval(load, 10000) : null;
    return () => { cancelled = true; clearInterval(timer); };
  }, [runId, active, limit]);

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const visible = q ? files.filter((f) => f.path.toLowerCase().includes(q)) : files;
    return [...visible].sort((a, b) => (b.modified_at || 0) - (a.modified_at || 0));
  }, [files, filter]);

  return (
    <section className="run-files-card" aria-label="Files created by this run">
      <div className="run-files-head">
        <div>
          <div className="run-files-title-row">
            <h2>Run files</h2>
            <span className="run-files-count">{files.length} / {total}</span>
            <span className="run-files-live"><span /> live</span>
          </div>
          <p>{active ? "Files appear here as the run creates them." : "All files from this run, newest first."}</p>
        </div>
        {!active && <a className="btn primary" href={api.runArchiveUrl(runId)} download>Download ZIP</a>}
      </div>

      <div className="run-files-toolbar">
        <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter files…" aria-label="Filter run files" />
        <span>{filtered.length} shown</span>
      </div>

      {error && <div className="alert danger">Could not list run files: {error}</div>}
      {!error && !files.length && <div className="run-files-empty">Files will appear here as they are created.</div>}

      {files.length < total && <button className="btn" onClick={() => setLimit((previous) => previous + 500)}>Load more files</button>}
      {!!filtered.length && (
        <div className="run-files-list">
          {filtered.map((file) => (
            <div className="run-file-row" key={file.path}>
              <div className="run-file-main">
                <span className="mono run-file-path" title={file.path}>{file.path}</span>
                <span className="run-file-meta">{formatBytes(file.size_bytes)} · {formatTime(file.modified_at)}</span>
              </div>
              <a className="btn ghost run-file-download" href={api.runFileUrl(runId, file.path)} download title={`Download ${file.path}`}>Download</a>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
