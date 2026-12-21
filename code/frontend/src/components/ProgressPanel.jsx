import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { STATUS_META, STAGE_ORDER } from "../utils.js";

const STAGE_LABELS = {
  queued: "Queued",
  ingesting: "Ingestion",
  rag_indexing: "RAG index",
  extracting: "Agents",
  done: "Done",
};

const STATUS_TO_LOG_STAGE = {
  ingesting: "ingestion",
  rag_indexing: "rag",
  extracting: "agents",
};

const LOG_STAGES = [
  { key: "ingestion", label: "Ingestion log" },
  { key: "rag", label: "RAG log" },
  { key: "agents", label: "Agents log" },
];

function StageSteps({ status }) {
  const idx = STAGE_ORDER.indexOf(status);
  return (
    <div className="stage-steps">
      {STAGE_ORDER.map((s, i) => (
        <React.Fragment key={s}>
          {i > 0 && <span className="arrow">→</span>}
          <span className={`step${status === "failed" ? "" : i === idx ? " active" : i < idx ? " done" : ""}`}>
            {STAGE_LABELS[s]}
          </span>
        </React.Fragment>
      ))}
      {status === "failed" && <span className="step failed" style={{ marginLeft: 4 }}>Failed</span>}
    </div>
  );
}

function LiveLog({ runId, docId, docStatus }) {
  const [open, setOpen] = useState(false);
  const [logStage, setLogStage] = useState("agents");
  const [text, setText] = useState("");
  const [lastFetched, setLastFetched] = useState(null);
  const boxRef = useRef(null);
  const isActive = ["ingesting", "rag_indexing", "extracting"].includes(docStatus);

  // Follow whichever stage is currently active, unless the user has clicked a different tab themselves.
  const [userPicked, setUserPicked] = useState(false);
  useEffect(() => {
    if (!userPicked && STATUS_TO_LOG_STAGE[docStatus]) {
      setLogStage(STATUS_TO_LOG_STAGE[docStatus]);
    }
  }, [docStatus, userPicked]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    let timer;
    const poll = () => {
      api.getLog(runId, docId, logStage).then((t) => {
        if (!cancelled) {
          setText(t || "(log is empty so far)");
          setLastFetched(new Date());
        }
      }).catch((e) => {
        if (!cancelled) setText(`Could not load log: ${e.message}`);
      });
      timer = setTimeout(poll, 3000);
    };
    poll();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [open, runId, docId, logStage]);

  useEffect(() => {
    if (boxRef.current) boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [text]);

  return (
    <div style={{ marginTop: 10 }}>
      <button type="button" className="link-btn" onClick={() => setOpen((o) => !o)}>
        {open ? "Hide live log" : "Show live log"}
      </button>
      {open && (
        <div style={{ marginTop: 8 }}>
          <div style={{ display: "flex", gap: 6, marginBottom: 6, flexWrap: "wrap", alignItems: "center" }}>
            {LOG_STAGES.map((s) => (
              <button
                key={s.key}
                type="button"
                className={`btn sm ${logStage === s.key ? "primary" : ""}`}
                onClick={() => { setLogStage(s.key); setUserPicked(true); }}
              >
                {s.label}
              </button>
            ))}
            {isActive && (
              <span className="hint" style={{ marginLeft: 4 }}>
                auto-refreshing every 3s{lastFetched ? ` · updated ${lastFetched.toLocaleTimeString()}` : ""}
              </span>
            )}
          </div>
          <pre
            ref={boxRef}
            className="mono"
            style={{
              background: "#151312", color: "#e7e2d4", borderRadius: "var(--radius)",
              padding: "12px 14px", fontSize: 11.5, lineHeight: 1.5, maxHeight: 260, overflow: "auto",
              whiteSpace: "pre-wrap", wordBreak: "break-word", margin: 0,
            }}
          >
            {text || "Loading…"}
          </pre>
        </div>
      )}
    </div>
  );
}

function DocumentProgressRow({ runId, doc, totalFields }) {
  const [progress, setProgress] = useState(null);

  useEffect(() => {
    let cancelled = false;
    let timer;
    const poll = () => {
      api.getProgress(runId, doc.id).then((p) => {
        if (!cancelled) setProgress(p);
      }).catch(() => {});
      timer = setTimeout(poll, 4000);
    };
    if (doc.status === "extracting" || doc.status === "queued" || doc.status === "ingesting" || doc.status === "rag_indexing") {
      poll();
    }
    return () => { cancelled = true; clearTimeout(timer); };
  }, [runId, doc.id, doc.status]);

  const meta = STATUS_META[doc.status] || { label: doc.status, badge: "neutral" };
  const done = progress?.completed_fields?.length || 0;
  const pct = totalFields ? Math.round((done / totalFields) * 100) : 0;

  return (
    <div className="card card-pad" style={{ marginBottom: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10, gap: 12, flexWrap: "wrap" }}>
        <strong style={{ fontSize: 14 }}>{doc.original_filename}</strong>
        <span className={`badge ${meta.badge}`}>{meta.label}</span>
      </div>
      <StageSteps status={doc.status} />
      {doc.status === "extracting" && (
        <div style={{ marginTop: 10 }}>
          <div className="progress-track"><div className="progress-fill" style={{ width: `${pct}%` }} /></div>
          <p className="hint" style={{ marginTop: 6 }}>{done} / {totalFields} fields extracted</p>
        </div>
      )}
      {doc.status === "failed" && (
        <div className="alert danger" style={{ marginTop: 10, whiteSpace: "pre-wrap", fontFamily: "var(--font-mono)", fontSize: 11.5 }}>
          {doc.stage_error?.slice(0, 600) || "Unknown error."}
        </div>
      )}
      <LiveLog runId={runId} docId={doc.id} docStatus={doc.status} />
    </div>
  );
}

export default function ProgressPanel({ runId, documents, totalFields }) {
  return (
    <div>
      {documents.map((doc) => (
        <DocumentProgressRow key={doc.id} runId={runId} doc={doc} totalFields={totalFields} />
      ))}
    </div>
  );
}
