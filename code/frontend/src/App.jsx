import React from "react";
import { Routes, Route, Link, useParams } from "react-router-dom";
import ProjectsPage from "./pages/ProjectsPage.jsx";
import ProjectPage from "./pages/ProjectPage.jsx";
import RunPage from "./pages/RunPage.jsx";

function Topbar() {
  return (
    <div className="topbar">
      <Link to="/" className="brand">
        <span className="brand-mark">🔍</span>
        <span className="brand-text">Extraction Studio</span>
      </Link>
      <div className="crumbs">
        <span>Systematic-review extraction pipeline</span>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <div className="shell">
      <Topbar />
      <Routes>
        <Route path="/" element={<ProjectsPage />} />
        <Route path="/projects/:projectId" element={<ProjectPage />} />
        <Route path="/runs/:runId" element={<RunPage />} />
        <Route path="*" element={<NotFound />} />
      </Routes>
    </div>
  );
}

function NotFound() {
  const params = useParams();
  return (
    <div className="container">
      <div className="empty-state">
        <div className="glyph">🧭</div>
        <h3>Page not found</h3>
        <p>
          <Link to="/">Back to projects</Link>
        </p>
      </div>
    </div>
  );
}
