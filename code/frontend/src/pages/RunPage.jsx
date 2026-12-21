import React, { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api.js";
import { RUN_STATUS_META } from "../utils.js";
import ProgressPanel from "../components/ProgressPanel.jsx";
import ResultsTable from "../components/ResultsTable.jsx";
import RunFiles from "../components/RunFiles.jsx";

const ACTIVE_STATES = ["created", "queued", "running"];

export default function RunPage() {
  const { runId } = useParams();
  const navigate = useNavigate();

  const [run, setRun] = useState(null);
  const [table, setTable] = useState(null);
  const [error, setError] = useState("");
  const [view, setView] = useState("progress"); // progress | table
  const [busy, setBusy] = useState(false);
  const pollRef = useRef(null);

  const [refreshVersion, setRefreshVersion] = useState(0);
  const loadAll = useCallback(async () => {
    try {
      const [updatedRun, updatedTable] = await Promise.all([api.getRun(runId), api.getRunTable(runId)]);
      setRun(updatedRun); setTable(updatedTable); setError("");
      return updatedRun;
    } catch (failure) { setError(failure.message); return null; }
  }, [runId]);

  useEffect(() => {
    let stopped = false;
    const poll = async () => {
      const updated = await loadAll();
      if (!stopped && (!updated || ACTIVE_STATES.includes(updated.status))) pollRef.current = setTimeout(poll, 4000);
    };
    poll();
    return () => { stopped = true; clearTimeout(pollRef.current); };
  }, [loadAll, refreshVersion]);

  if (error) {
    return (
      <div className="container">
        <div className="alert danger">{error}</div>
      </div>
    );
  }

  if (!run) {
    return <div className="container"><p className="sub">Loading run…</p></div>;
  }

  const meta = RUN_STATUS_META[run.status] || { label: run.status, badge: "neutral" };
  const isActive = ACTIVE_STATES.includes(run.status);
  const failedCount = run.documents.filter((d) => d.status === "failed").length;
  const doneCount = run.documents.filter((d) => d.status === "done").length;

  const retry = async () => {
    setBusy(true);
    try {
      await api.retryRun(runId);
      setRefreshVersion((version) => version + 1);
      loadAll();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async () => {
    if (!window.confirm(`Delete run "${run.name}"? All uploaded PDFs and extracted data for this run will be removed.`)) return;
    try {
      await api.deleteRun(runId);
      navigate(`/projects/${run.project_id}`);
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="container wide">
      <div className="crumbs" style={{ marginBottom: 8 }}>
        <Link to="/" style={{ color: "var(--ink-faint)" }}>Projects</Link>
        <span style={{ color: "var(--ink-faint)" }}>/</span>
        <Link to={`/projects/${run.project_id}`} style={{ color: "var(--ink-faint)" }}>Project</Link>
        <span style={{ color: "var(--ink-faint)" }}>/</span>
      </div>

      <div className="page-header">
        <div>
          <h1>{run.name}</h1>
          <p className="sub">
            {run.schema?.schema_name} · {run.schema?.fields?.length} fields · model {run.model_name}
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <button className="btn ghost" onClick={() => navigate(-1)} title="Go back to the previous page">← Back</button>
          <span className={`badge ${meta.badge}`}>{meta.label}</span>
          {failedCount > 0 && (
            <button className="btn" onClick={retry} disabled={busy}>Retry {failedCount} failed</button>
          )}
          <button className="btn danger" onClick={remove} disabled={isActive || busy} title={isActive ? "A running run cannot be deleted." : "Delete run"}>Delete run</button>
        </div>
      </div>

      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap" }}>
        <SummaryStat label="Documents" value={run.documents.length} />
        <SummaryStat label="Done" value={doneCount} tone="ok" />
        <SummaryStat label="Failed" value={failedCount} tone={failedCount ? "danger" : undefined} />
        <SummaryStat label="Fields" value={run.schema?.fields?.length || 0} />
      </div>

      <div className="tabs">
        <button className={`tab${view === "progress" ? " active" : ""}`} onClick={() => setView("progress")}>
          Processing progress
        </button>
        <button className={`tab${view === "table" ? " active" : ""}`} onClick={() => setView("table")}>
          Results table
        </button>
      </div>

      {view === "progress" && (
        <>
          {isActive && (
            <div className="alert info" style={{ marginBottom: 16 }}>
              Documents are processed one at a time (ingestion → RAG indexing → agentic extraction). This page refreshes automatically.
            </div>
          )}
          <ProgressPanel runId={runId} documents={run.documents} totalFields={run.schema?.fields?.length || 0} />
        </>
      )}

      {view === "table" && (
        table ? (
          <>
            <ResultsTable runId={runId} table={table} onUpdate={loadAll} />
            {!isActive && doneCount > 0 && (
              <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 18 }}>
                <a className="btn primary" href={api.runExtractionUrl(runId)} download title="Download the final schema-driven extraction JSON">Download final JSON</a>
                <a className="btn" href={api.runFullUrl(runId)} download title="Download the full final_response.json">Download full JSON</a>
              </div>
            )}
          </>
        ) : (
          <p className="sub">Loading results…</p>
        )
      )}

      <RunFiles runId={runId} active={isActive} />
    </div>
  );
}

function SummaryStat({ label, value, tone }) {
  return (
    <div className="card" style={{ padding: "12px 18px", minWidth: 110 }}>
      <div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--ink-faint)" }}>{label}</div>
      <div style={{ fontSize: 22, fontFamily: "var(--font-serif)", fontWeight: 600, color: tone === "ok" ? "var(--ok)" : tone === "danger" ? "var(--danger)" : "var(--brand-strong)" }}>
        {value}
      </div>
    </div>
  );
}
