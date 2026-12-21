import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { STATUS_META, confidenceTier, formatConfidence, formatValue } from "../utils.js";
import FieldDefModal from "./FieldDefModal.jsx";
import CellModal from "./CellModal.jsx";

export default function ResultsTable({ runId, table, onUpdate }) {
  const [openField, setOpenField] = useState(null);
  const [openCell, setOpenCell] = useState(null); // { documentId, fieldName }
  const tableScrollRef = useRef(null);
  const topScrollRef = useRef(null);
  const bottomScrollRef = useRef(null);
  const topInnerRef = useRef(null);
  const bottomInnerRef = useRef(null);
  const [tableWidth, setTableWidth] = useState(0);

  const { fields, documents, cells } = table;

  useEffect(() => {
    const updateWidth = () => {
      const el = tableScrollRef.current;
      if (el) setTableWidth(el.scrollWidth);
    };
    updateWidth();
    const el = tableScrollRef.current;
    const observer = typeof ResizeObserver !== "undefined" && el
      ? new ResizeObserver(updateWidth)
      : null;
    if (observer) observer.observe(el);
    window.addEventListener("resize", updateWidth);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", updateWidth);
    };
  }, [fields.length, documents.length]);

  const syncScrollbars = (source) => {
    const left = source?.scrollLeft || 0;
    [tableScrollRef.current, topScrollRef.current, bottomScrollRef.current].forEach((el) => {
      if (el && el !== source) el.scrollLeft = left;
    });
  };

  return (
    <div className="results-table-shell">
      <div
        ref={topScrollRef}
        className="table-scrollbar-top"
        onScroll={(e) => syncScrollbars(e.currentTarget)}
        aria-label="Horizontal table scrollbar (top)"
      >
        <div ref={topInnerRef} style={{ width: `${Math.max(tableWidth, 1)}px`, height: 1 }} />
      </div>
      <div ref={tableScrollRef} className="table-scroll" onScroll={(e) => syncScrollbars(e.currentTarget)}>
      <table className="results">
        <thead>
          <tr>
            <th className="doc-col">
              <div className="th-btn" style={{ cursor: "default" }}>Document</div>
            </th>
            {fields.map((f) => (
              <th key={f.field_name}>
                <button className="th-btn" onClick={() => setOpenField(f)} title="View field definition">
                  {f.field_name}
                  <span className={`th-priority ${f.priority_level}`}>{f.priority_level}</span>
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {documents.map((doc) => {
            const row = cells[doc.id] || {};
            const meta = STATUS_META[doc.status] || { label: doc.status, badge: "neutral" };
            return (
              <tr key={doc.id}>
                <td className="doc-col">
                  <a
                    className="doc-cell-link"
                    href={api.pdfUrl(runId, doc.id)}
                    target="_blank"
                    rel="noreferrer"
                    title="Open PDF"
                  >
                    <span className="name">{doc.original_filename}</span>
                    <span className="status-row">
                      <span className={`badge ${meta.badge}`}>{meta.label}</span>
                      {doc.page_count ? <span className="hint">{doc.page_count}p</span> : null}
                    </span>
                    {doc.status === "failed" && doc.stage_error && (
                      <span className="hint" style={{ color: "var(--danger)" }}>
                        {doc.stage_error.split("\n")[0].slice(0, 90)}
                      </span>
                    )}
                  </a>
                </td>
                {fields.map((f) => {
                  const cell = row[f.field_name] || { state: "pending" };
                  return (
                    <td key={f.field_name}>
                      <Cell
                        cell={cell}
                        onClick={() => setOpenCell({ documentId: doc.id, fieldName: f.field_name })}
                      />
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
      <div
        ref={bottomScrollRef}
        className="table-scrollbar-bottom"
        onScroll={(e) => syncScrollbars(e.currentTarget)}
        aria-label="Horizontal table scrollbar (bottom)"
      >
        <div ref={bottomInnerRef} style={{ width: `${Math.max(tableWidth, 1)}px`, height: 1 }} />
      </div>

      {openField && <FieldDefModal field={openField} onClose={() => setOpenField(null)} />}
      {openCell && (
        <CellModal
          runId={runId}
          documentId={openCell.documentId}
          fieldName={openCell.fieldName}
          fieldDef={fields.find((f) => f.field_name === openCell.fieldName)}
          onClose={() => setOpenCell(null)}
          onSaved={onUpdate}
        />
      )}
    </div>
  );
}

function Cell({ cell, onClick }) {
  if (cell.state === "pending") {
    return (
      <button className="data-cell pending" onClick={onClick} disabled>
        <span className="value empty">Not processed yet</span>
      </button>
    );
  }

  const isEmpty = cell.state === "empty" || cell.final_value == null;
  const status = cell.status || (cell.state === "failed" ? "failed" : null);
  const statusClass = cell.needs_human_review ? "review" : (isEmpty ? "empty" : "resolved");

  return (
    <button className={`data-cell ${statusClass}`} onClick={onClick} title="Click for details">
      <span className={`value${isEmpty ? " empty" : ""}`}>
        {isEmpty
          ? (status === "not_reported" ? "Not reported" : status === "failed" ? "Extraction failed" : "Not found in document")
          : formatValue(cell.final_value)}
      </span>
      <span className="meta-row">
        {!isEmpty && (
          <span className={`confidence-chip ${confidenceTier(cell.confidence)}`}>{formatConfidence(cell.confidence)}</span>
        )}
        {cell.needs_human_review && <span className="badge warn">review</span>}
        {!cell.needs_human_review && cell.human_verified && <span className="badge ok">human verified</span>}
        {cell.has_relevant_alternative && <span className="badge neutral">alternative candidate</span>}
        {cell.recovered && <span className="badge danger">recovered</span>}
        {cell.has_alternatives && <span className="badge neutral">alternatives</span>}
      </span>
    </button>
  );
}
