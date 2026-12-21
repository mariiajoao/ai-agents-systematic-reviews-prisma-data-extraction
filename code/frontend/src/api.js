const BASE = "/api";

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : detail;
    } catch {
      /* noop */
    }
    const err = new Error(detail || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  if (res.status === 204) return null;
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res.text();
}

export const api = {
  getConfig: () => fetch(`${BASE}/config`).then(handle),
  // Projects
  listProjects: () => fetch(`${BASE}/projects`).then(handle),
  importCompletedRun: (file) => {
    const fd = new FormData();
    fd.append("archive", file);
    return fetch(`${BASE}/projects/import`, { method: "POST", body: fd }).then(handle);
  },
  createProject: (payload) =>
    fetch(`${BASE}/projects`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(handle),
  getProject: (id) => fetch(`${BASE}/projects/${id}`).then(handle),
  deleteProject: (id) => fetch(`${BASE}/projects/${id}`, { method: "DELETE" }).then(handle),

  // Runs
  listRuns: (projectId) => fetch(`${BASE}/projects/${projectId}/runs`).then(handle),
  createRun: (projectId, formData) =>
    fetch(`${BASE}/projects/${projectId}/runs`, { method: "POST", body: formData }).then(handle),
  getRun: (runId) => fetch(`${BASE}/runs/${runId}`).then(handle),
  deleteRun: (runId) => fetch(`${BASE}/runs/${runId}`, { method: "DELETE" }).then(handle),
  retryRun: (runId) => fetch(`${BASE}/runs/${runId}/retry`, { method: "POST" }).then(handle),
  getRunTable: (runId) => fetch(`${BASE}/runs/${runId}/table`).then(handle),
  runExtractionUrl: (runId) => `${BASE}/runs/${runId}/extraction/file`,
  runFullUrl: (runId) => `${BASE}/runs/${runId}/full/file`,
  listRunFiles: (runId, limit = 500) => fetch(`${BASE}/runs/${runId}/files?limit=${limit}`).then(handle),
  runFileUrl: (runId, filePath) => `${BASE}/runs/${runId}/files/${encodeURIComponent(filePath).replace(/%2F/g, "/")}`,
  runArchiveUrl: (runId) => `${BASE}/runs/${runId}/archive.zip`,

  // Documents
  pdfUrl: (runId, docId) => `${BASE}/runs/${runId}/documents/${docId}/pdf`,
  getFieldDetail: (runId, docId, fieldName) =>
    fetch(`${BASE}/runs/${runId}/documents/${docId}/field/${encodeURIComponent(fieldName)}`).then(handle),
  getProgress: (runId, docId) =>
    fetch(`${BASE}/runs/${runId}/documents/${docId}/progress`).then(handle),
  saveHumanOverride: (runId, docId, fieldName, payload) =>
    fetch(`${BASE}/runs/${runId}/documents/${docId}/field/${encodeURIComponent(fieldName)}/override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(handle),
  getLog: (runId, docId, stage) =>
    fetch(`${BASE}/runs/${runId}/documents/${docId}/log/${stage}`).then(handle),
};
