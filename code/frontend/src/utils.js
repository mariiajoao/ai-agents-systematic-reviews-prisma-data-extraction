export function confidenceTier(confidence) {
  if (confidence === null || confidence === undefined) return "mid";
  if (confidence >= 0.75) return "high";
  if (confidence >= 0.45) return "mid";
  return "low";
}

export function formatConfidence(confidence) {
  if (confidence === null || confidence === undefined) return "-";
  return `${Math.round(confidence * 100)}%`;
}


export function formatValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }
  return String(value);
}

export function locationSummary(location) {
  if (!location) return [];
  const tags = [];
  if (location.page != null) tags.push(`p. ${location.page}`);
  if (location.section) tags.push(location.section);
  if (location.table_id) tags.push(location.table_id);
  if (location.table_row != null) tags.push(`row ${location.table_row}`);
  if (location.table_column != null) tags.push(`col ${location.table_column}`);
  if (location.fig_id) tags.push(location.fig_id);
  if (location.source_file) tags.push(location.source_file);
  if (location.chunk_index != null) tags.push(`chunk ${location.chunk_index}`);
  if (location.content_type) tags.push(location.content_type);
  return tags;
}

export const STATUS_META = {
  queued: { label: "Queued", badge: "neutral" },
  ingesting: { label: "Ingesting PDF", badge: "info" },
  rag_indexing: { label: "Indexing (RAG)", badge: "info" },
  extracting: { label: "Extracting (agents)", badge: "info" },
  done: { label: "Done", badge: "ok" },
  failed: { label: "Failed", badge: "danger" },
};

export const RUN_STATUS_META = {
  created: { label: "Created", badge: "neutral" },
  running: { label: "Running", badge: "info" },
  completed: { label: "Completed", badge: "ok" },
  completed_with_errors: { label: "Completed with errors", badge: "warn" },
  failed: { label: "Failed", badge: "danger" },
};

export const STAGE_ORDER = ["queued", "ingesting", "rag_indexing", "extracting", "done"];
