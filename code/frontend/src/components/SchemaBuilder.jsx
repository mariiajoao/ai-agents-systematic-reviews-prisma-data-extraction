import React, { useState } from "react";
import { schemaToPayload, validateSchema } from "../schema.js";
export { emptySchema, schemaToPayload, validateSchema } from "../schema.js";

const PRIORITIES = ["critical", "standard", "optional"];
const TYPES = ["string", "integer", "number", "boolean", "array", "object", "int", "float"];

function emptyField() {
  return {
    field_name: "",
    description: "",
    normalisation_rules: "",
    priority_level: "standard",
    depends_on: [],
    validation_constraints: {
      type: "string",
      required: true,
    },
  };
}

export default function SchemaBuilder({ value, onChange }) {
  const [openConstraints, setOpenConstraints] = useState({});
  const [importError, setImportError] = useState("");
  const [enumText, setEnumText] = useState({});

  const setMeta = (key, v) => onChange({ ...value, [key]: v });

  const setField = (idx, patch) => {
    const fields = value.fields.slice();
    fields[idx] = { ...fields[idx], ...patch };
    onChange({ ...value, fields });
  };

  const setConstraint = (idx, patch) => {
    const fields = value.fields.slice();
    fields[idx] = {
      ...fields[idx],
      validation_constraints: { ...fields[idx].validation_constraints, ...patch },
    };
    onChange({ ...value, fields });
  };

  const addField = () => onChange({ ...value, fields: [...value.fields, emptyField()] });

  const removeField = (idx) => {
    const fields = value.fields.slice();
    fields.splice(idx, 1);
    onChange({ ...value, fields });
  };

  const moveField = (idx, dir) => {
    const fields = value.fields.slice();
    const j = idx + dir;
    if (j < 0 || j >= fields.length) return;
    [fields[idx], fields[j]] = [fields[j], fields[idx]];
    onChange({ ...value, fields });
  };

  const toggleDependsOn = (idx, otherName) => {
    const fields = value.fields.slice();
    const cur = new Set(fields[idx].depends_on || []);
    cur.has(otherName) ? cur.delete(otherName) : cur.add(otherName);
    fields[idx] = { ...fields[idx], depends_on: Array.from(cur) };
    onChange({ ...value, fields });
  };

  return (
    <div>
      <div className="field">
        <label>Import extraction schema JSON</label>
        <input type="file" accept=".json,application/json" onChange={async (event) => {
          const file = event.target.files?.[0];
          if (!file) return;
          try {
            const imported = schemaToPayload(JSON.parse(await file.text()));
            const problems = validateSchema(imported);
            if (problems.length) throw new Error(problems.join(" "));
            onChange(imported); setOpenConstraints({}); setEnumText({}); setImportError("");
          } catch (error) { setImportError(error.message); }
          event.target.value = "";
        }} />
        {importError && <div className="alert danger">{importError}</div>}
      </div>
      <div className="row-2">
        <div className="field">
          <label>Schema name</label>
          <input
            type="text"
            value={value.schema_name}
            onChange={(e) => setMeta("schema_name", e.target.value)}
            placeholder="e.g. Study_Extraction"
          />
        </div>
        <div className="field">
          <label>Version</label>
          <input type="text" value={value.version} onChange={(e) => setMeta("version", e.target.value)} placeholder="1.0" />
        </div>
      </div>
      <div className="field">
        <label>Schema description</label>
        <textarea
          value={value.description}
          onChange={(e) => setMeta("description", e.target.value)}
          placeholder="What is this extraction schema for?"
        />
      </div>

      <div className="section-label">Fields ({value.fields.length})</div>

      {value.fields.map((f, idx) => {
        const otherNames = value.fields.filter((_, i) => i !== idx).map((x) => x.field_name).filter(Boolean);
        const constraintsOpen = !!openConstraints[idx];
        return (
          <div className="field-row" key={idx}>
            <div className="field-row-head">
              <span className="field-index">#{idx + 1}</span>
              <div style={{ display: "flex", gap: 6 }}>
                <button type="button" className="btn sm ghost" onClick={() => moveField(idx, -1)} disabled={idx === 0}>↑</button>
                <button type="button" className="btn sm ghost" onClick={() => moveField(idx, 1)} disabled={idx === value.fields.length - 1}>↓</button>
                <button type="button" className="btn sm danger" onClick={() => removeField(idx)}>Remove</button>
              </div>
            </div>

            <div className="row-2">
              <div className="field">
                <label>Field name</label>
                <input
                  type="text"
                  value={f.field_name}
                  onChange={(e) => setField(idx, { field_name: e.target.value })}
                  placeholder="e.g. sample_size"
                />
              </div>
              <div className="field">
                <label>Priority level</label>
                <select value={f.priority_level} onChange={(e) => setField(idx, { priority_level: e.target.value })}>
                  {PRIORITIES.map((p) => <option key={p} value={p}>{p}</option>)}
                </select>
              </div>
            </div>

            <div className="field">
              <label>Description</label>
              <textarea
                value={f.description}
                onChange={(e) => setField(idx, { description: e.target.value })}
                placeholder="What should be extracted for this field?"
              />
            </div>

            <div className="field">
              <label>Normalisation rules (optional)</label>
              <textarea
                value={f.normalisation_rules}
                onChange={(e) => setField(idx, { normalisation_rules: e.target.value })}
                placeholder="How should the extracted value be formatted / normalised?"
              />
            </div>

            <div className="row-2">
              <div className="field">
                <label>Evidence preference</label>
                <select value={f.evidence_preference || "auto"} onChange={(e) => setField(idx, { evidence_preference: e.target.value })}>
                  {["auto", "narrative", "structured", "balanced"].map((preference) => <option key={preference}>{preference}</option>)}
                </select>
                <label>Depends on other fields</label>
                {otherNames.length === 0 ? (
                  <p className="hint" style={{ marginTop: 8 }}>No other fields defined yet.</p>
                ) : (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 8, paddingTop: 4 }}>
                    {otherNames.map((n) => (
                      <label key={n} className="checkline">
                        <input
                          type="checkbox"
                          checked={(f.depends_on || []).includes(n)}
                          onChange={() => toggleDependsOn(idx, n)}
                        />
                        {n}
                      </label>
                    ))}
                  </div>

                )}
              </div>
            </div>

            <div className="constraints-box">
              <button type="button" className="constraints-toggle" onClick={() => setOpenConstraints((s) => ({ ...s, [idx]: !s[idx] }))}>
                {constraintsOpen ? "▾" : "▸"} Validation constraints
              </button>
              {constraintsOpen && (
                <div style={{ marginTop: 12 }}>
                  <div className="row-2">
                    <div className="field">
                      <label>Type</label>
                      <select
                        value={f.validation_constraints.type}
                        onChange={(e) => setConstraint(idx, { type: e.target.value })}
                      >
                        {TYPES.map((t) => <option key={t} value={t}>{t}</option>)}
                      </select>
                    </div>
                    <div className="field">
                      <label>Required</label>
                      <select
                        value={f.validation_constraints.required ? "true" : "false"}
                        onChange={(e) => setConstraint(idx, { required: e.target.value === "true" })}
                      >
                        <option value="true">Required</option>
                        <option value="false">Optional</option>
                      </select>
                    </div>
                  </div>
                  <div className="row-2">
                    {["minimum", "maximum", "min_length", "max_length"].map((key) => <div className="field" key={key}>
                      <label>{key.replaceAll("_", " ")}</label>
                      <input type="number" step={key.includes("length") ? "1" : "any"} value={f.validation_constraints[key] ?? ""} onChange={(event) => setConstraint(idx, { [key]: event.target.value === "" ? null : Number(event.target.value) })} />
                    </div>)}
                  </div>
                  <div className="field"><label>Pattern</label><input value={f.validation_constraints.pattern ?? ""} onChange={(event) => setConstraint(idx, { pattern: event.target.value || null })} /></div>
                  <div className="field"><label>Allowed values (JSON array)</label><textarea value={enumText[idx] ?? (f.validation_constraints.enum == null ? "" : JSON.stringify(f.validation_constraints.enum))} onChange={(event) => {
                    const text = event.target.value; setEnumText((previous) => ({ ...previous, [idx]: text }));
                    try { const parsed = text.trim() ? JSON.parse(text) : null; if (parsed != null && !Array.isArray(parsed)) throw new Error("Expected a JSON array"); setConstraint(idx, { enum: parsed }); setImportError(""); }
                    catch { setConstraint(idx, { enum: text }); setImportError("Allowed values must be a JSON array."); }
                  }} /></div>
                </div>
              )}
            </div>
          </div>
        );
      })}

      <button type="button" className="btn block" onClick={addField}>
        + Add field
      </button>
    </div>
  );
}
