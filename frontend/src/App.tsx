import { useCallback, useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { Camera, CloudOff, ImagePlus, MapPin, Radar } from "lucide-react";
import DashboardPage from "./pages/DashboardPage";
import LiveScanPage from "./pages/LiveScanPage";
import UploadInspectPage from "./pages/UploadInspectPage";
import type { HealthStatus, RoadReport } from "./types";
import { loadOfflineQueue } from "./utils/geo";

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [reports, setReports] = useState<RoadReport[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [offlineCount, setOfflineCount] = useState(() => loadOfflineQueue().length);
  const [toast, setToast] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((curr) => (curr === msg ? null : curr));
    }, 3500);
  }, []);

  const fetchReports = useCallback(async () => {
    try {
      const res = await fetch("/api/reports");
      if (!res.ok) return;
      const data = await res.json();
      setReports(data.reports || []);
    } catch {
      // Ignore transient network errors
    }
  }, []);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? (r.json() as Promise<HealthStatus>) : null))
      .then((d) => d && setHealth(d))
      .catch(() => null);
    void fetchReports();
  }, [fetchReports]);

  // Fallback polling every 3s if WebSocket is blocked by mobile carrier/proxy
  useEffect(() => {
    if (wsConnected) return;
    const timer = window.setInterval(() => {
      void fetchReports();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [wsConnected, fetchReports]);

  // Live dashboard WebSocket for zero-refresh pin updates
  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws/dashboard`);

      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (!disposed) {
          retryTimer = window.setTimeout(connect, 2500);
        }
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "new_report" && msg.report) {
          const rep = msg.report as RoadReport;
          setReports((prev) =>
            prev.some((p) => p.id === rep.id) ? prev : [rep, ...prev]
          );
          showToast(`New ${rep.severity} ${rep.defect_type} pinned!`);
        } else if (msg.type === "delete_report" && msg.id) {
          setReports((prev) => prev.filter((p) => p.id !== msg.id));
        } else if (msg.type === "clear_reports") {
          setReports([]);
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, [showToast]);

  const handleClearAll = async () => {
    await fetch("/api/reports", { method: "DELETE" });
    setReports([]);
  };

  const handleDeleteOne = async (id: string) => {
    await fetch(`/api/reports/${id}`, { method: "DELETE" });
    setReports((prev) => prev.filter((p) => p.id !== id));
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <NavLink to="/" className="brand">
            <div className="brand-icon">
              <Radar size={20} />
            </div>
            <div>
              <div className="brand-title">BeRAM RoadAI</div>
              <div className="brand-sub">YOLOv8s-seg Pothole &amp; Crack Inspector</div>
            </div>
          </NavLink>

          <nav className="segmented-nav" aria-label="Main navigation">
            <NavLink to="/" end className={({ isActive }) => `seg-link ${isActive ? "active" : ""}`}>
              <MapPin size={15} />
              <span>Map Dashboard</span>
            </NavLink>
            <NavLink to="/scan" className={({ isActive }) => `seg-link ${isActive ? "active" : ""}`}>
              <Camera size={15} />
              <span>Live Camera</span>
            </NavLink>
            <NavLink to="/upload" className={({ isActive }) => `seg-link ${isActive ? "active" : ""}`}>
              <ImagePlus size={15} />
              <span>Photo Inspect</span>
            </NavLink>
          </nav>

          <div className="topbar-meta">
            {offlineCount > 0 && (
              <span className="status-pill" title="Offline queued reports">
                <CloudOff size={14} color="#f59e0b" />
                {offlineCount} queued
              </span>
            )}
            <span className="status-pill">
              <span className={`dot ${health?.model_loaded ? "ok" : "warn"}`} />
              {health?.cuda_available ? "CUDA GPU" : "CPU Mode"}
            </span>
            <span className="status-pill">
              <span className={`dot ${wsConnected ? "ok" : "err"}`} />
              {wsConnected ? "Live Sync" : "Offline"}
            </span>
          </div>
        </div>
      </header>

      <main className="main-content">
        <Routes>
          <Route
            path="/"
            element={
              <DashboardPage
                reports={reports}
                wsConnected={wsConnected}
                onClearAll={handleClearAll}
                onDeleteOne={handleDeleteOne}
              />
            }
          />
          <Route
            path="/scan"
            element={
              <LiveScanPage
                dedupDistanceM={health?.dedup_distance_m ?? 8}
                dedupCooldownSec={health?.dedup_cooldown_sec ?? 15}
                onReportCreated={() => void fetchReports()}
                onQueueCountChange={setOfflineCount}
              />
            }
          />
          <Route path="/upload" element={<UploadInspectPage />} />
        </Routes>
      </main>

      {toast && (
        <div className="live-toast">
          <div className="kpi-icon magenta" style={{ width: 32, height: 32 }}>
            <MapPin size={16} />
          </div>
          <div style={{ fontSize: "0.83rem", fontWeight: 700 }}>{toast}</div>
        </div>
      )}
    </div>
  );
}
