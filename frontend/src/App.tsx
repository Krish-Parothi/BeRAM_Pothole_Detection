import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { Camera, Cpu, MapPin } from "lucide-react";

interface HealthStatus {
  status: string;
  model_loaded: boolean;
  weights_path: string;
  cuda_available: boolean;
  device: string;
  gpu_name: string | null;
  torch_version: string;
  cuda_version: string | null;
}

function DashboardPlaceholder({
  health,
  error,
}: {
  health: HealthStatus | null;
  error: string | null;
}) {
  return (
    <div className="card">
      <h2>System Status &amp; Dashboard Setup</h2>
      <p style={{ color: "#94a3b8", fontSize: "0.92rem" }}>
        Client-server foundation is connected. Map dashboard and image upload UI
        will be built here after model training &amp; core API setup.
      </p>

      {error && (
        <p className="badge-err" style={{ marginTop: "0.85rem" }}>
          Backend unreachable: {error}
        </p>
      )}

      {health && (
        <div className="status-grid">
          <div className="stat-box">
            <div className="stat-label">API Status</div>
            <div className="stat-value badge-ok">{health.status.toUpperCase()}</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Compute Device</div>
            <div className={`stat-value ${health.cuda_available ? "badge-ok" : "badge-warn"}`}>
              {health.cuda_available
                ? `CUDA (${health.gpu_name ?? health.device})`
                : "CPU"}
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">PyTorch / CUDA</div>
            <div className="stat-value">
              {health.torch_version} {health.cuda_version ? `(cu${health.cuda_version})` : ""}
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Segmentation Weights</div>
            <div className={`stat-value ${health.model_loaded ? "badge-ok" : "badge-warn"}`}>
              {health.model_loaded ? "Loaded (best.pt)" : "Pending training"}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function ScannerPlaceholder() {
  return (
    <div className="card">
      <h2>Live Phone Camera Scanner</h2>
      <p style={{ color: "#94a3b8", fontSize: "0.92rem" }}>
        Live rear camera stream, mask overlay, GPS tracking, severity scoring,
        and duplicate suppression will live on this route.
      </p>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<HealthStatus>;
      })
      .then(setHealth)
      .catch((err: Error) => setError(err.message));
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Cpu size={20} color="#38bdf8" />
          <span>BeRAM Road Inspector</span>
        </div>
        <nav className="nav-links">
          <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <MapPin size={16} />
            Dashboard
          </NavLink>
          <NavLink to="/scan" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <Camera size={16} />
            Live Scan
          </NavLink>
        </nav>
      </header>

      <main className="main-content">
        <Routes>
          <Route path="/" element={<DashboardPlaceholder health={health} error={error} />} />
          <Route path="/scan" element={<ScannerPlaceholder />} />
        </Routes>
      </main>
    </div>
  );
}

