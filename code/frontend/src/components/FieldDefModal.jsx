import React from "react";

export default function FieldDefModal({ field, onClose }) {
  if (!field) return null;
  const vc = field.validation_constraints || {};

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="eyebrow">Schema field definition</div>
            <h2>{field.field_name}</h2>
          </div>
          <button className="modal-close" onClick={onClose}>✕</button>
        </div>
        <div className="modal-body">
          <div className="section-label">Description</div>
          <p>{field.description || <em>No description provided.</em>}</p>

          {field.normalisation_rules && (
            <>
              <div className="section-label">Normalisation rules</div>
              <p>{field.normalisation_rules}</p>
            </>
          )}

          <div className="section-label">Properties</div>
          <dl className="kv-list">
            <dt>Priority</dt>
            <dd><span className={`badge ${field.priority_level === "critical" ? "danger" : field.priority_level === "optional" ? "neutral" : "info"}`}>{field.priority_level}</span></dd>
            <dt>Depends on</dt>
            <dd>{field.depends_on?.length ? field.depends_on.join(", ") : <em>none</em>}</dd>
            <dt>Evidence preference</dt><dd>{field.evidence_preference || "auto"}</dd>
          </dl>

          <div className="section-label">Validation constraints</div>
          <dl className="kv-list">
            <dt>Type</dt><dd>{vc.type}</dd>
            <dt>Required</dt><dd>{vc.required ? "Yes" : "No"}</dd>
            {vc.pattern && <><dt>Pattern</dt><dd className="mono">{vc.pattern}</dd></>}
            {Object.entries(vc).filter(([key, value]) => !["type", "required", "pattern"].includes(key) && value != null).map(([key, value]) => <React.Fragment key={key}><dt>{key.replaceAll("_", " ")}</dt><dd className="mono">{typeof value === "object" ? JSON.stringify(value) : String(value)}</dd></React.Fragment>)}
          </dl>
        </div>
        <div className="modal-footer">
          <button className="btn primary" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
