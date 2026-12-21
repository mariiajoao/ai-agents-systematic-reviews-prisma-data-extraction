import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api.js";
import SchemaBuilder, { emptySchema, schemaToPayload, validateSchema } from "../components/SchemaBuilder.jsx";
import UploadDropzone from "../components/UploadDropzone.jsx";
import { RUN_STATUS_META } from "../utils.js";

export default function ProjectPage() {
  const { projectId } = useParams();
  const navigate = useNavigate();

  const [project, setProject] = useState(null);
  const [runs, setRuns] = useState(null);
  const [error, setError] = useState("");
  const [showForm, setShowForm] = useState(false);

  const [runName, setRunName] = useState("");
  const [modelName, setModelName] = useState("");
  const [modelOptions, setModelOptions] = useState([]);
  const [baseUrl, setBaseUrl] = useState("");
  const [schema, setSchema] = useState(emptySchema());
  const [files, setFiles] = useState([]);
  const [submitting, setSubmitting] = useState(false);
  const [formErrors, setFormErrors] = useState([]);

  const load = () => {
    api.getConfig().then((cfg) => {
      setModelOptions(cfg.ollama_models || []);
      setModelName((current) => current || cfg.default_model || "qwen2.5:14b");
      setBaseUrl((current) => current || cfg.ollama_base_url || "http://ollama:11434");
    }).catch((e) => setError(e.message));
    api.getProject(projectId).then(setProject).catch((e) => setError(e.message));
    api.listRuns(projectId).then(setRuns).catch((e) => setError(e.message));
  };

  useEffect(() => { load(); }, [projectId]);

  const submit = async (e) => {
    e.preventDefault();
    const errs = validateSchema(schema);
    if (!runName.trim()) errs.push("Give this run a name.");
    if (files.length === 0) errs.push("Upload at least one PDF.");
    setFormErrors(errs);
    if (errs.length) return;

    setSubmitting(true);
    try {
      const fd = new FormData();
      fd.append("name", runName.trim());
      const schemaPayload = schemaToPayload(schema);
      // The selected model is stored in extract.json and is the schema source of truth.
      schemaPayload.model = modelName.trim();
      delete schemaPayload.model_name;
      fd.append("schema", JSON.stringify(schemaPayload));
      fd.append("base_url", baseUrl.trim());
      files.forEach((f) => fd.append("files", f));

      const run = await api.createRun(projectId, fd);
      navigate(`/runs/${run.id}`);
    } catch (e) {
      setFormErrors([e.message]);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="container wide">
      <div className="crumbs" style={{ marginBottom: 8 }}>
        <Link to="/" style={{ color: "var(--ink-faint)" }}>Projects</Link>
        <span style={{ color: "var(--ink-faint)" }}>/</span>
      </div>
      <div className="page-header">
        <div>
          <h1>{project?.name || "…"}</h1>
          {project?.description && <p className="sub">{project.description}</p>}
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <button className="btn ghost" onClick={() => navigate(-1)} title="Go back to the previous page">← Back</button>
          <button className="btn primary" onClick={() => setShowForm((s) => !s)}>
            {showForm ? "Cancel" : "+ New run"}
          </button>
        </div>
      </div>

      {error && <div className="alert danger" style={{ marginBottom: 18 }}>{error}</div>}

      {showForm && (
        <form className="card card-pad" onSubmit={submit} style={{ marginBottom: 28 }}>
          <div className="section-label">1. Run details</div>
          <div className="row-2">
            <div className="field">
              <label>Run name</label>
              <input type="text" value={runName} onChange={(e) => setRunName(e.target.value)} placeholder="e.g. Batch 1 - 20 sample PDFs" />
            </div>
            <div />
          </div>
          <div className="row-2">
            <div className="field">
              <label>Ollama model</label>
              <select value={modelName} onChange={(e) => { setModelName(e.target.value); setSchema((current) => ({ ...current, model: e.target.value })); }}>
                {(modelOptions.length ? modelOptions : [{ name: "qwen2.5:14b", label: "Qwen 2.5 14B (default)", description: "Current default" }]).map((m) => (
                  <option key={m.name} value={m.name}>{m.label || m.name}</option>
                ))}
              </select>
              {modelOptions.find((m) => m.name === modelName)?.description && (
                <div className="hint" style={{ marginTop: 6 }}>{modelOptions.find((m) => m.name === modelName).description}</div>
              )}
            </div>
            <div className="field">
              <label>Ollama base URL</label>
              <input type="text" value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder="http://ollama:11434" />
            </div>
          </div>

          <div className="divider" />
          <div className="section-label">2. Upload PDFs</div>
          <UploadDropzone files={files} onChange={setFiles} />

          <div className="divider" />
          <div className="section-label">3. Build the extraction schema for this run</div>
          <p className="hint" style={{ marginBottom: 16 }}>
            Define exactly what should be extracted from every PDF in this run. This becomes the run's <code>extract.json</code> and drives the agent pipeline field-by-field.
          </p>
          <SchemaBuilder value={schema} onChange={(updated) => { setSchema(updated); if (updated.model || updated.model_name) setModelName(updated.model || updated.model_name); }} />

          {formErrors.length > 0 && (
            <div className="alert danger" style={{ marginTop: 16 }}>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {formErrors.map((e, i) => <li key={i}>{e}</li>)}
              </ul>
            </div>
          )}

          <div className="divider" />
          <button className="btn primary block" type="submit" disabled={submitting}>
            {submitting ? "Starting run…" : `Start run · ${files.length} PDF${files.length === 1 ? "" : "s"} · ${schema.fields.length} field${schema.fields.length === 1 ? "" : "s"}`}
          </button>
        </form>
      )}

      <div className="section-label">Run history</div>
      {runs === null ? (
        <p className="sub">Loading…</p>
      ) : runs.length === 0 ? (
        <div className="empty-state">
          <div className="glyph">🧪</div>
          <h3>No runs yet</h3>
          <p>Start a run to upload PDFs and extract structured data from them.</p>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="results" style={{ minWidth: 0 }}>
            <thead>
              <tr>
                <th><div className="th-btn" style={{ cursor: "default" }}>Run</div></th>
                <th><div className="th-btn" style={{ cursor: "default" }}>Status</div></th>
                <th><div className="th-btn" style={{ cursor: "default" }}>Documents</div></th>
                <th><div className="th-btn" style={{ cursor: "default" }}>Created</div></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const meta = RUN_STATUS_META[r.status] || { label: r.status, badge: "neutral" };
                return (
                  <tr key={r.id} onClick={() => navigate(`/runs/${r.id}`)} style={{ cursor: "pointer" }}>
                    <td style={{ padding: "12px 14px", fontWeight: 600 }}>{r.name}</td>
                    <td style={{ padding: "12px 14px" }}><span className={`badge ${meta.badge}`}>{meta.label}</span></td>
                    <td style={{ padding: "12px 14px" }}>{r.done_count}/{r.document_count} done{r.failed_count ? `, ${r.failed_count} failed` : ""}</td>
                    <td style={{ padding: "12px 14px", color: "var(--ink-faint)" }}>{new Date(r.created_at).toLocaleString()}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
