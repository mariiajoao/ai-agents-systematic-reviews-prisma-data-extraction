import React, { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api.js";

export default function ProjectsPage() {
  const navigate = useNavigate();
  const [projects, setProjects] = useState(null);
  const [error, setError] = useState("");
  const [showForm, setShowForm] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const importInputRef = useRef(null);
  const [importing, setImporting] = useState(false);

  const load = () => {
    api.listProjects().then(setProjects).catch((e) => setError(e.message));
  };

  useEffect(load, []);

  const importCompletedRun = async (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".zip")) {
      setError("Please select a .zip archive containing outputs/, pdfs/ and extraction.json.");
      return;
    }
    setImporting(true);
    setError("");
    try {
      const run = await api.importCompletedRun(file);
      navigate(`/runs/${run.id}`);
    } catch (e) {
      setError(e.message);
    } finally {
      setImporting(false);
      if (importInputRef.current) importInputRef.current.value = "";
    }
  };

  const submit = async (e) => {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    try {
      await api.createProject({ name: name.trim(), description: description.trim() });
      setName("");
      setDescription("");
      setShowForm(false);
      load();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const removeProject = async (id, projName) => {
    if (!window.confirm(`Delete project "${projName}" and everything in it (runs, PDFs, extracted data)? This cannot be undone.`)) return;
    try {
      await api.deleteProject(id);
      load();
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="container">
      <div className="page-header">
        <div>
          <h1>Projects</h1>
          <p className="sub">Group related extraction runs together - one project per review, dataset, or paper collection.</p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <input
            ref={importInputRef}
            type="file"
            accept=".zip,application/zip"
            hidden
            onChange={(e) => importCompletedRun(e.target.files?.[0])}
          />
          <button className="btn" onClick={() => importInputRef.current?.click()} disabled={importing}>
            {importing ? "Importing…" : "Import completed run"}
          </button>
          <button className="btn primary" onClick={() => setShowForm((s) => !s)}>
            {showForm ? "Cancel" : "+ New project"}
          </button>
        </div>
      </div>

      {error && <div className="alert danger" style={{ marginBottom: 18 }}>{error}</div>}

      {showForm && (
        <form className="card card-pad" onSubmit={submit} style={{ marginBottom: 24, maxWidth: 520 }}>
          <div className="field">
            <label>Project name</label>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Document extraction review" autoFocus />
          </div>
          <div className="field">
            <label>Description (optional)</label>
            <textarea value={description} onChange={(e) => setDescription(e.target.value)} placeholder="What is this project for?" />
          </div>
          <button className="btn primary" type="submit" disabled={busy || !name.trim()}>
            {busy ? "Creating…" : "Create project"}
          </button>
        </form>
      )}

      {projects === null ? (
        <p className="sub">Loading…</p>
      ) : projects.length === 0 ? (
        <div className="empty-state">
          <div className="glyph">📁</div>
          <h3>No projects yet</h3>
          <p>Create a project to start a new extraction, or import a completed terminal run as a ZIP.</p>
        </div>
      ) : (
        <div className="grid-cards">
          {projects.map((p) => (
            <div key={p.id} style={{ position: "relative" }}>
              <Link to={`/projects/${p.id}`} className="project-card">
                <h3>{p.name}</h3>
                <p>{p.description || "No description"}</p>
                <div className="meta">
                  <span>{p.run_count} run{p.run_count === 1 ? "" : "s"}</span>
                  <span>Created {new Date(p.created_at).toLocaleDateString()}</span>
                </div>
              </Link>
              <button
                className="btn ghost sm"
                style={{ position: "absolute", top: 12, right: 12 }}
                title="Delete project"
                onClick={(e) => {
                  e.preventDefault();
                  removeProject(p.id, p.name);
                }}
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
