import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { confidenceTier, formatConfidence, locationSummary, formatValue } from "../utils.js";

function isVisual(record) {
  return record?.location?.content_type === "figure_vlm" || record?.selected_source === "VLM";
}

function missingValueMessage(status) {
  return ({ not_reported: "Not reported in the scanned text and tables",
    failed: "Extraction failed", ambiguous: "Evidence is ambiguous",
    low_relevance: "Insufficient relevant evidence",
    not_found: "No supported value found; absence has not been verified" })[status]
    || "No supported value available";
}

function overrideInputValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") {
    try { return JSON.stringify(value); } catch { return String(value); }
  }
  return String(value);
}

function Candidate({ candidate, chosen }) {
  return (
    <div className={`candidate${chosen ? " chosen" : ""}`}>
      <div className="cand-head">
        <span>Rank #{candidate.rank}{candidate.confidence != null ? ` · confidence ${formatConfidence(candidate.confidence)}` : ""}</span>
        {candidate.location && <span>{locationSummary(candidate.location).join(" · ")}</span>}
      </div>
      {candidate.value !== null && candidate.value !== undefined && <div className="cand-value">{formatValue(candidate.value)}</div>}
      {candidate.evidence_excerpt && <div className="cand-excerpt" style={{ marginBottom: 5 }}><strong>{isVisual(candidate) ? "Visual observation:" : "Evidence:"}</strong> {candidate.evidence_excerpt}</div>}
      <div className="cand-excerpt"><strong>{isVisual(candidate) ? "Generated visual description:" : "Verbatim:"}</strong> {candidate.verbatim}</div>
      {candidate.reasoning && <div className="cand-excerpt" style={{ marginTop: 6, fontStyle: "italic" }}>{candidate.reasoning}</div>}
    </div>
  );
}

function OptionCard({ option }) {
  const value = option.option_value ?? option.value ?? option.assessment_value;
  const reasoning = option.option_reasoning ?? option.reasoning ?? option.assessment_reasoning;
  const confidence = option.confidence ?? option.attempt_confidence;
  const location = option.location ?? option.attempt_location;
  return (
    <div className="candidate">
      <div className="cand-head">
        <span style={{ fontWeight: 600, color: "var(--brand-strong)" }}>
          {option.source}{option.rank != null ? ` · rank #${option.rank}` : ""}
        </span>
        <span style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {confidence != null && <span className={`confidence-chip ${confidenceTier(confidence)}`}>{formatConfidence(confidence)}</span>}
          {option.score != null && <span className="badge neutral">score {Number(option.score).toFixed(3)}</span>}
          {option.relevant === false && <span className="badge danger">not relevant</span>}
          {option.relevant === true && <span className="badge ok">relevant</span>}
        </span>
      </div>
      <div className="cand-value">{value != null ? formatValue(value) : <em>No value proposed</em>}</div>
      {reasoning && <div className="cand-excerpt" style={{ marginTop: 4, whiteSpace: "pre-wrap" }}>{reasoning}</div>}
      {option.evidence_excerpt && (
        <div className="cand-excerpt" style={{ marginTop: 6 }}><strong>{isVisual(option) ? "Visual observation:" : "Evidence:"}</strong> {option.evidence_excerpt}</div>
      )}
      {option.assessment_verbatim && option.assessment_verbatim !== option.verbatim && (
        <details style={{ marginTop: 6 }}>
          <summary style={{ cursor: "pointer", fontSize: 12, color: "var(--ink-faint)" }}>Assessment context</summary>
          <div className="cand-excerpt" style={{ marginTop: 6, whiteSpace: "pre-wrap" }}>{option.assessment_verbatim}</div>
        </details>
      )}
      {option.verbatim && (
        <details style={{ marginTop: 6 }}>
          <summary style={{ cursor: "pointer", fontSize: 12, color: "var(--ink-faint)" }}>{isVisual(option) ? "Generated visual description" : "Verbatim excerpt"}</summary>
          <div className="cand-excerpt" style={{ marginTop: 6, whiteSpace: "pre-wrap" }}>{option.verbatim}</div>
        </details>
      )}
      {location && (
        <div className="location-tags">
          {locationSummary(location).map((t, i) => <span className="tag" key={i}>{t}</span>)}
        </div>
      )}
      {option.attempt_needs_human_review && <span className="badge warn" style={{ marginTop: 8 }}>fallback flagged for review</span>}
    </div>
  );
}

function AttemptCard({ attempt }) {
  return (
    <div className="candidate">
      <div className="cand-head">
        <span style={{ fontWeight: 600, color: "var(--brand-strong)" }}>{attempt.source}</span>
        {attempt.confidence != null && (
          <span className={`confidence-chip ${confidenceTier(attempt.confidence)}`}>{formatConfidence(attempt.confidence)}</span>
        )}
      </div>
      <div className="cand-value" style={{ fontSize: 14.5 }}>{formatValue(attempt.value)}</div>
      {attempt.reasoning && <div className="cand-excerpt" style={{ marginTop: 4 }}>{attempt.reasoning}</div>}
      {attempt.location && (
        <div className="location-tags">{locationSummary(attempt.location).map((t, i) => <span className="tag" key={i}>{t}</span>)}</div>
      )}
      {attempt.evidence_excerpt && <div className="cand-excerpt" style={{ marginTop: 6 }}><strong>{isVisual(attempt) ? "Visual observation:" : "Evidence:"}</strong> {attempt.evidence_excerpt}</div>}
      {attempt.verbatim && (
        <details style={{ marginTop: 6 }}>
          <summary style={{ cursor: "pointer", fontSize: 12, color: "var(--ink-faint)" }}>{isVisual(attempt) ? "Generated visual description" : "Verbatim excerpt"}</summary>
          <div className="cand-excerpt" style={{ marginTop: 6, whiteSpace: "pre-wrap" }}>{attempt.verbatim}</div>
        </details>
      )}
      {attempt.needs_human_review && <span className="badge warn" style={{ marginTop: 8 }}>flagged for review</span>}
    </div>
  );
}

function ExtractorColumn({ label, extractor }) {
  if (!extractor) {
    return (
      <div className="compare-col">
        <h4>Extractor {label}</h4>
        <p className="hint">No data available.</p>
      </div>
    );
  }
  return (
    <div className="compare-col">
      <h4>Extractor {label}</h4>
      <div className="val">
        {extractor.final_value != null ? formatValue(extractor.final_value) : <span style={{ color: "var(--ink-faint)", fontWeight: 400, fontStyle: "italic" }}>No value found</span>}
      </div>
      <div style={{ display: "flex", gap: 6, marginBottom: 8, flexWrap: "wrap" }}>
        <span className={`badge ${extractor.status === "found" ? "ok" : "neutral"}`}>{extractor.status}</span>
        <span className={`confidence-chip ${confidenceTier(extractor.confidence)}`}>{formatConfidence(extractor.confidence)}</span>
        {extractor.needs_human_review && <span className="badge warn">review</span>}
        {extractor.extraction_mode && <span className="badge neutral">mode: {extractor.extraction_mode}</span>}
      </div>
      {extractor.retrieval_diagnostics && (
        <details style={{ marginBottom: 10 }}>
          <summary style={{ cursor: "pointer", fontSize: 12, color: "var(--ink-faint)" }}>Retrieval diagnostics</summary>
          <div className="cand-excerpt" style={{ marginTop: 6 }}>
            {extractor.retrieval_diagnostics.query_count != null && <div>Queries: {extractor.retrieval_diagnostics.query_count}</div>}
            {extractor.retrieval_diagnostics.candidate_count != null && <div>Candidate pool: {extractor.retrieval_diagnostics.candidate_count}</div>}
            {extractor.retrieval_diagnostics.neighbour_candidates != null && <div>Neighbour candidates: {extractor.retrieval_diagnostics.neighbour_candidates}</div>}
            {extractor.retrieval_diagnostics.fallback && <div>Fallback source: {extractor.retrieval_diagnostics.source || "full document"}</div>}
          </div>
        </details>
      )}
      <div className="reasoning">{extractor.reasoning}</div>
      {extractor.candidate_discoveries?.length > 0 && (
        <>
          <div className="section-label">Candidate discovery</div>
          <div className="candidate-list">
            {extractor.candidate_discoveries.map((c, i) => (
              <div className="candidate" key={i}>
                <div className="cand-head">
                  <span>Rank #{c.rank ?? "?"}</span>
                  {c.location && <span>{locationSummary(c.location).join(" · ")}</span>}
                </div>
                <div className="cand-value">{c.candidate_value == null ? "No candidate value" : formatValue(c.candidate_value)}</div>
                {c.evidence_excerpt && <div className="cand-excerpt"><strong>Evidence:</strong> {c.evidence_excerpt}</div>}
                {c.verbatim && <div className="cand-excerpt"><strong>{isVisual(c) ? "Generated visual description:" : "Verbatim:"}</strong> {c.verbatim}</div>}
                {c.reasoning && <div className="cand-excerpt" style={{ marginTop: 6 }}>{c.reasoning}</div>}
              </div>
            ))}
          </div>
        </>
      )}
      {extractor.top_candidates?.length > 0 && (
        <>
          <div className="section-label">Top retrieved evidence</div>
          <div className="candidate-list">
            {extractor.top_candidates.map((c, i) => <Candidate candidate={c} key={i} />)}
          </div>
        </>
      )}
    </div>
  );
}

export default function CellModal({ runId, documentId, fieldName, fieldDef, onClose, onSaved }) {
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState("");
  const [tab, setTab] = useState("result");
  const [editing, setEditing] = useState(false);
  const [overrideValue, setOverrideValue] = useState("");
  const [overrideRationale, setOverrideRationale] = useState("");
  const [overrideEvidence, setOverrideEvidence] = useState("");
  const [overridePage, setOverridePage] = useState("");
  const [overrideSource, setOverrideSource] = useState("");
  const [verifiedAbsence, setVerifiedAbsence] = useState(false);
  const [savingOverride, setSavingOverride] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setDetail(null);
    setError("");
    setTab("result");
    setEditing(false);
    setOverrideValue("");
    setOverrideRationale("");
    setOverrideEvidence("");
    api.getFieldDetail(runId, documentId, fieldName).then((value) => { if (!cancelled) setDetail(value); }).catch((e) => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, [runId, documentId, fieldName]);

  const adj = detail?.adjudicated;
  const quality = detail?.quality;
  const fieldCheck = quality?.checks?.find((c) => c.field_name === fieldName);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal wide" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="eyebrow">{detail?.document?.original_filename || "Document"}</div>
            <h2>{fieldName}</h2>
          </div>
          <button className="modal-close" onClick={onClose}>✕</button>
        </div>

        <div className="modal-body">
          {error && <div className="alert danger">{error}</div>}

          {!detail && !error && (
            <div style={{ display: "flex", alignItems: "center", gap: 10, color: "var(--ink-soft)" }}>
              <span className="spinner" /> Loading extraction detail…
            </div>
          )}

          {detail && (
            <>
              <div className="tabs">
                <button className={`tab${tab === "result" ? " active" : ""}`} onClick={() => setTab("result")}>Result</button>
                <button className={`tab${tab === "compare" ? " active" : ""}`} onClick={() => setTab("compare")}>
                  Alternatives (A vs B)
                </button>
                {detail.other_attempts?.length > 0 && (
                  <button className={`tab${tab === "attempts" ? " active" : ""}`} onClick={() => setTab("attempts")}>
                    Other attempts ({detail.other_attempts.length})
                  </button>
                )}
                {detail.all_options?.length > 0 && (
                  <button className={`tab${tab === "all-options" ? " active" : ""}`} onClick={() => setTab("all-options")}>
                    All options ({detail.all_options.length})
                  </button>
                )}
              </div>

              {tab === "result" && (
                <div>
                  {!adj && (
                    <div className="alert info">This field hasn't been resolved for this document yet - processing may still be in progress.</div>
                  )}

                  {adj && (
                    <>
                      {adj.needs_human_review && (
                        <div className="alert warn" style={{ marginBottom: 14 }}>
                          <span>⚠️</span>
                          <span>This field is flagged for human review.</span>
                        </div>
                      )}
                      {adj.has_relevant_alternative && (
                        <div className="alert info" style={{ marginBottom: 14 }}>
                          <span>ℹ️</span>
                          <span>The adjudicator found another relevant candidate with a different value and had to choose between competing proposals.</span>
                        </div>
                      )}
                      {fieldCheck && !fieldCheck.passed && (
                        <div className="alert danger" style={{ marginBottom: 14 }}>
                          <span>⚠️</span>
                          <span>Quality check failed: {fieldCheck.issues.join("; ") || "see rationale below"}</span>
                        </div>
                      )}

                      <div className="section-label">Final value</div>
                      <p style={{ fontSize: 16, fontWeight: 600 }}>
                        {adj.final_value != null ? formatValue(adj.final_value) : <em style={{ fontWeight: 400 }}>{missingValueMessage(adj.status)}</em>}
                      </p>
                      <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
                        <span className={`confidence-chip ${confidenceTier(adj.confidence)}`}>confidence {formatConfidence(adj.confidence)}</span>
                        <span className="confidence-chip">completeness {formatConfidence(adj.completeness_confidence)}</span>
                        <span className="badge brand">source: {adj.selected_source}</span>
                        <span className="badge neutral">status: {adj.status}</span>
                        {adj.needs_human_review && <span className="badge warn">needs review</span>}
                        {!adj.needs_human_review && adj.human_verified && <span className="badge ok">human verified</span>}
                        {adj.has_relevant_alternative && <span className="badge neutral">alternative candidate</span>}
                      </div>

                      <div style={{ marginTop: 14 }}>
                        {!editing ? (
                          <button className="btn" onClick={() => { setOverrideValue(overrideInputValue(adj.final_value)); setOverrideRationale(""); setOverrideEvidence(adj.evidence_excerpt ?? ""); setOverridePage(adj.location?.page ?? ""); setOverrideSource(adj.location?.source_file ?? ""); setVerifiedAbsence(false); setEditing(true); }}>Edit / Human override</button>
                        ) : (
                          <div className="candidate" style={{ marginTop: 8 }}>
                            <div className="section-label">Human override</div>
                            <input value={overrideValue} onChange={(e) => setOverrideValue(e.target.value)} placeholder="Corrected value" style={{ width: "100%", marginBottom: 8 }} />
                            {!overrideValue.trim() && <label className="checkline"><input type="checkbox" checked={verifiedAbsence} onChange={(event) => setVerifiedAbsence(event.target.checked)} />I verified this value is not reported in the source.</label>}
                            <textarea value={overrideEvidence} onChange={(e) => setOverrideEvidence(e.target.value)} placeholder="Optional exact supporting evidence" rows={4} style={{ width: "100%", marginBottom: 8 }} />
                            <div className="row-2">
                              <div className="field"><label>Evidence page</label><input type="number" min="1" step="1" value={overridePage} onChange={(event) => setOverridePage(event.target.value)} /></div>
                              <div className="field"><label>Source file</label><input value={overrideSource} onChange={(event) => setOverrideSource(event.target.value)} placeholder="Optional source identifier" /></div>
                            </div>
                            <textarea value={overrideRationale} onChange={(e) => setOverrideRationale(e.target.value)} placeholder="Why is the automated result incorrect?" rows={3} style={{ width: "100%", marginBottom: 8 }} />
                            <div style={{ display: "flex", gap: 8 }}>
                              <button className="btn primary" disabled={savingOverride || !overrideRationale.trim()} onClick={async () => {
                                setSavingOverride(true);
                                try {
                                  if (overridePage && (!Number.isInteger(Number(overridePage)) || Number(overridePage) < 1)) throw new Error("Evidence page must be a positive integer.");
                                  const location = overridePage || overrideSource.trim() ? { ...(overrideEvidence === adj.evidence_excerpt ? adj.location : {}), page: overridePage ? Number(overridePage) : null, source_file: overrideSource.trim() || null } : null;
                                  await api.saveHumanOverride(runId, documentId, fieldName, { final_value: overrideValue, rationale: overrideRationale, evidence_excerpt: overrideEvidence || null, location, verified_absence: verifiedAbsence });
                                  setDetail(await api.getFieldDetail(runId, documentId, fieldName));
                                  setError(""); onSaved?.();
                                  setEditing(false);
                                } catch (e) { setError(e.message); } finally { setSavingOverride(false); }
                              }}>{savingOverride ? "Saving…" : "Save override"}</button>
                              <button className="btn" onClick={() => setEditing(false)}>Cancel</button>
                            </div>
                          </div>
                        )}
                      </div>

                      {adj.verbatim && (
                        <>
                          <div className="section-label">{isVisual(adj) ? "Generated visual description of the figure" : "Verbatim context from the paper"}</div>
                          <div className="evidence-box">{adj.verbatim}</div>
                          {adj.evidence_excerpt && <div className="evidence-box" style={{ marginTop: 8 }}><strong>{isVisual(adj) ? "Visual observation:" : "Direct evidence:"}</strong> {adj.evidence_excerpt}</div>}
                          <div className="location-tags">
                            {locationSummary(adj.location).map((t, i) => <span className="tag" key={i}>{t}</span>)}
                          </div>
                        </>
                      )}

                      <div className="section-label">Agent reasoning</div>
                      <p style={{ color: "var(--ink-soft)", lineHeight: 1.6 }}>{adj.rationale}</p>
                      {adj.review_reasons?.length > 0 && <p className="hint">Review reasons: {adj.review_reasons.join(", ")}</p>}
                      {(detail.supporting_evidence || adj.supporting_evidence)?.length > 0 && <>
                        <div className="section-label">Supporting evidence for all answer components</div>
                        {(detail.supporting_evidence || adj.supporting_evidence).map((evidence, index) => <Candidate candidate={evidence} key={index} />)}
                      </>}

                      {detail.chosen_evidence?.length > 0 && (
                        <>
                          <div className="section-label">Chosen evidence</div>
                          <div className="candidate-list">
                            {detail.chosen_evidence.map((evidence, i) => (
                              <div className="candidate" key={i}>
                                <div className="cand-head">
                                  <span>Rank #{evidence.rank ?? "?"}</span>
                                  {evidence.location && <span>{locationSummary(evidence.location).join(" · ")}</span>}
                                </div>
                                <div className="cand-value">{evidence.value != null ? formatValue(evidence.value) : (adj.final_value != null ? formatValue(adj.final_value) : "No value")}</div>
                                {evidence.evidence_excerpt && <div className="cand-excerpt"><strong>{isVisual(evidence) ? "Visual observation:" : "Evidence:"}</strong> {evidence.evidence_excerpt}</div>}
                                {evidence.verbatim && <div className="cand-excerpt"><strong>{isVisual(evidence) ? "Generated visual description:" : "Verbatim:"}</strong> {evidence.verbatim}</div>}
                                {evidence.reasoning && <div className="cand-excerpt" style={{ marginTop: 6 }}>{evidence.reasoning}</div>}
                              </div>
                            ))}
                          </div>
                        </>
                      )}

                      {fieldDef && (
                        <>
                          <div className="section-label">Schema instruction for this field</div>
                          <p style={{ color: "var(--ink-soft)" }}>{fieldDef.description}</p>
                        </>
                      )}
                    </>
                  )}
                </div>
              )}

              {tab === "compare" && (
                <div className="compare-grid">
                  <ExtractorColumn label="A" extractor={detail.extractor_a} />
                  <ExtractorColumn label="B" extractor={detail.extractor_b} />
                </div>
              )}

              {tab === "attempts" && (
                <div>
                  <p className="hint" style={{ marginBottom: 12 }}>
                    Every extraction attempt found for this field, including per-batch retries and fallback
                    re-extraction. Nothing is truncated.
                  </p>
                  <div className="candidate-list">
                    {detail.other_attempts.map((a, i) => <AttemptCard attempt={a} key={i} />)}
                  </div>
                </div>
              )}

              {tab === "all-options" && (
                <div>
                  <p className="hint" style={{ marginBottom: 12 }}>
                    Complete option set proposed by Extractor A, Extractor B and all fallback/retry paths.
                    Each option keeps its value, reasoning, verbatim evidence, confidence/score and PDF location when available.
                  </p>
                  <div className="candidate-list">
                    {detail.all_options.map((option, i) => <OptionCard option={option} key={i} />)}
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        <div className="modal-footer">
          <button className="btn primary" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
