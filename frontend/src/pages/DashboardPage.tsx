import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import {
  Activity,
  AlertTriangle,
  MapPin,
  Navigation,
  Route,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import type { RoadReport, Severity } from "../types";
import { formatTimestamp, haversineMeters } from "../utils/geo";

interface DashboardPageProps {
  reports: RoadReport[];
  wsConnected: boolean;
  onClearAll: () => Promise<void>;
  onDeleteOne: (id: string) => Promise<void>;
}

const SEVERITY_COLORS: Record<Severity, string> = {
  minor: "#10b981",
  moderate: "#f59e0b",
  severe: "#e11d48",
};

function computeRoadHealth(reports: RoadReport[]): { score: number; label: string } {
  if (reports.length === 0) return { score: 100, label: "No Damage Logged" };
  const penalty = reports.reduce((acc, r) => {
    if (r.severity === "severe") return acc + 12;
    if (r.severity === "moderate") return acc + 6;
    return acc + 2.5;
  }, 0);
  const score = Math.max(12, Math.round(100 - Math.min(88, penalty)));
  const label = score >= 80 ? "Good" : score >= 55 ? "Fair" : "Needs Repair";
  return { score, label };
}

export default function DashboardPage({
  reports,
  wsConnected,
  onClearAll,
  onDeleteOne,
}: DashboardPageProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const markersLayerRef = useRef<L.LayerGroup | null>(null);
  const healthLayerRef = useRef<L.LayerGroup | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showHealthPath, setShowHealthPath] = useState(true);
  const [autoFollow, setAutoFollow] = useState(true);

  const stats = useMemo(() => {
    let potholes = 0;
    let cracks = 0;
    let minor = 0;
    let moderate = 0;
    let severe = 0;
    for (const r of reports) {
      if (r.defect_type.includes("pothole")) potholes += 1;
      if (r.defect_type.includes("crack")) cracks += 1;
      if (r.severity === "minor") minor += 1;
      else if (r.severity === "moderate") moderate += 1;
      else severe += 1;
    }
    return {
      total: reports.length,
      potholes,
      cracks,
      minor,
      moderate,
      severe,
      health: computeRoadHealth(reports),
    };
  }, [reports]);

  const selectedReport = useMemo(
    () => reports.find((r) => r.id === selectedId) ?? reports[0] ?? null,
    [reports, selectedId]
  );

  // Initialize Leaflet map once
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;
    const map = L.map(mapContainerRef.current, {
      center: [28.6139, 77.209],
      zoom: 15,
      zoomControl: true,
    });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    }).addTo(map);

    markersLayerRef.current = L.layerGroup().addTo(map);
    healthLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Render pins & road health segments when reports update
  useEffect(() => {
    const map = mapRef.current;
    const markersLayer = markersLayerRef.current;
    const healthLayer = healthLayerRef.current;
    if (!map || !markersLayer || !healthLayer) return;

    markersLayer.clearLayers();
    healthLayer.clearLayers();

    // Road health polyline segments connecting chronologically ordered nearby points (< 250m)
    if (showHealthPath && reports.length >= 2) {
      const chrono = [...reports].reverse();
      for (let i = 0; i < chrono.length - 1; i += 1) {
        const a = chrono[i];
        const b = chrono[i + 1];
        const dist = haversineMeters(a.latitude, a.longitude, b.latitude, b.longitude);
        if (dist <= 250) {
          const worstSev: Severity =
            a.severity === "severe" || b.severity === "severe"
              ? "severe"
              : a.severity === "moderate" || b.severity === "moderate"
                ? "moderate"
                : "minor";
          L.polyline(
            [
              [a.latitude, a.longitude],
              [b.latitude, b.longitude],
            ],
            {
              color: SEVERITY_COLORS[worstSev],
              weight: 6,
              opacity: 0.65,
            }
          ).addTo(healthLayer);
        }
      }
    }

    for (const r of reports) {
      const color = SEVERITY_COLORS[r.severity] ?? "#d916a8";
      const marker = L.circleMarker([r.latitude, r.longitude], {
        radius: r.severity === "severe" ? 10 : r.severity === "moderate" ? 8 : 7,
        color: "#ffffff",
        weight: 2.5,
        fillColor: color,
        fillOpacity: 0.95,
      });

      const popupHtml = `
        <div style="width:225px;font-family:'Plus Jakarta Sans',sans-serif;">
          <img src="${r.image_url}" alt="defect" style="width:100%;height:125px;object-fit:cover;border-radius:10px;margin-bottom:6px;background:#14101f;" />
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <strong style="text-transform:capitalize;font-size:13px;">${r.defect_type}</strong>
            <span style="padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;background:${color}22;color:${color};text-transform:capitalize;">${r.severity}</span>
          </div>
          <div style="font-size:11px;color:#52525b;line-height:1.45;">
            <div>Confidence: <b>${Math.round(r.confidence * 100)}%</b> · Area: <b>${r.mask_area_pct}%</b></div>
            <div>GPS: ${r.latitude.toFixed(5)}, ${r.longitude.toFixed(5)}</div>
            <div>Time: ${formatTimestamp(r.created_at)}</div>
          </div>
        </div>
      `;
      marker.bindPopup(popupHtml, { maxWidth: 250 });
      marker.on("click", () => setSelectedId(r.id));
      marker.addTo(markersLayer);
    }

    if (autoFollow && reports.length > 0) {
      const latest = reports[0];
      map.panTo([latest.latitude, latest.longitude], { animate: true });
    }
  }, [reports, showHealthPath, autoFollow]);

  const flyToReport = (r: RoadReport) => {
    setSelectedId(r.id);
    mapRef.current?.flyTo([r.latitude, r.longitude], 18, { duration: 0.5 });
  };

  return (
    <div>
      {/* KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div>
            <div className="kpi-label">Defects Mapped</div>
            <div className="kpi-value">{stats.total}</div>
            <div className="kpi-foot">
              {stats.potholes} potholes · {stats.cracks} cracks
            </div>
          </div>
          <div className="kpi-icon magenta">
            <MapPin size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Severe / Moderate</div>
            <div className="kpi-value">
              {stats.severe} <span style={{ fontSize: "0.95rem", color: "#6c6582" }}>/ {stats.moderate}</span>
            </div>
            <div className="kpi-foot">{stats.minor} minor detections</div>
          </div>
          <div className="kpi-icon rose">
            <AlertTriangle size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Road Health Score</div>
            <div className="kpi-value">{stats.health.score}%</div>
            <div className="kpi-foot">{stats.health.label}</div>
          </div>
          <div className="kpi-icon emerald">
            <ShieldCheck size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Live Map Stream</div>
            <div className="kpi-value" style={{ fontSize: "1.1rem", marginTop: "0.35rem" }}>
              {wsConnected ? "Connected" : "Reconnecting"}
            </div>
            <div className="kpi-foot">Zero-refresh WebSocket pins</div>
          </div>
          <div className="kpi-icon violet">
            <Activity size={20} />
          </div>
        </div>
      </div>

      {/* Map + Live Feed */}
      <div className="dashboard-grid">
        <div className="card">
          <div className="section-header" style={{ flexWrap: "wrap" }}>
            <div>
              <div className="section-title">Live Road Defect Map</div>
              <div className="section-sub">
                Click any pin to inspect mask photo, severity, GPS &amp; timestamp
              </div>
            </div>
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              <button
                type="button"
                className={`btn ${showHealthPath ? "btn-primary" : "btn-soft"}`}
                style={{ padding: "0.4rem 0.8rem", fontSize: "0.78rem" }}
                onClick={() => setShowHealthPath((v) => !v)}
              >
                <Route size={14} />
                Road Health
              </button>
              <button
                type="button"
                className={`btn ${autoFollow ? "btn-primary" : "btn-soft"}`}
                style={{ padding: "0.4rem 0.8rem", fontSize: "0.78rem" }}
                onClick={() => setAutoFollow((v) => !v)}
              >
                <Navigation size={14} />
                Auto-Pan
              </button>
              {reports.length > 0 && (
                <button
                  type="button"
                  className="btn btn-danger-soft"
                  style={{ padding: "0.4rem 0.8rem", fontSize: "0.78rem" }}
                  onClick={() => {
                    if (window.confirm("Clear all logged road defect pins?")) {
                      void onClearAll();
                    }
                  }}
                >
                  <Trash2 size={14} />
                  Clear
                </button>
              )}
            </div>
          </div>

          <div className="map-wrapper">
            <div ref={mapContainerRef} className="leaflet-container" />
          </div>

          {/* Severity Legend */}
          <div
            style={{
              display: "flex",
              gap: "1rem",
              flexWrap: "wrap",
              marginTop: "0.7rem",
              fontSize: "0.77rem",
              color: "#6c6582",
            }}
          >
            <span>
              <span className="dot" style={{ display: "inline-block", background: "#10b981", marginRight: 6 }} />
              Minor
            </span>
            <span>
              <span className="dot" style={{ display: "inline-block", background: "#f59e0b", marginRight: 6 }} />
              Moderate
            </span>
            <span>
              <span className="dot" style={{ display: "inline-block", background: "#e11d48", marginRight: 6 }} />
              Severe
            </span>
            <span style={{ marginLeft: "auto" }}>
              Updates appear automatically within ~1–2s
            </span>
          </div>
        </div>

        {/* Right Side: Selected Pin Inspector + Live Feed */}
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
          <div className="section-header" style={{ marginBottom: 0 }}>
            <div>
              <div className="section-title">Live Incident Feed</div>
              <div className="section-sub">{reports.length} total captured reports</div>
            </div>
          </div>

          {selectedReport ? (
            <div
              style={{
                background: "#f7f4fb",
                borderRadius: 16,
                padding: "0.7rem",
                border: "1px solid rgba(98, 70, 145, 0.1)",
              }}
            >
              <img
                src={selectedReport.image_url}
                alt={selectedReport.defect_type}
                style={{
                  width: "100%",
                  height: 165,
                  objectFit: "cover",
                  borderRadius: 12,
                  background: "#14101f",
                }}
              />
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginTop: "0.55rem",
                  gap: "0.4rem",
                }}
              >
                <strong style={{ textTransform: "capitalize", fontSize: "0.92rem" }}>
                  {selectedReport.defect_type}
                </strong>
                <span className={`badge ${selectedReport.severity}`}>{selectedReport.severity}</span>
              </div>
              <div style={{ fontSize: "0.76rem", color: "#6c6582", marginTop: "0.28rem", lineHeight: 1.45 }}>
                <div>
                  Confidence: <b>{Math.round(selectedReport.confidence * 100)}%</b> · Mask Area:{" "}
                  <b>{selectedReport.mask_area_pct}%</b>
                </div>
                <div>
                  GPS: {selectedReport.latitude.toFixed(6)}, {selectedReport.longitude.toFixed(6)}
                </div>
                <div>Logged: {formatTimestamp(selectedReport.created_at)}</div>
              </div>
            </div>
          ) : (
            <div
              style={{
                padding: "1.6rem 1rem",
                textAlign: "center",
                background: "#f7f4fb",
                borderRadius: 16,
                color: "#6c6582",
                fontSize: "0.85rem",
              }}
            >
              No road defects reported yet. Open <b>Live Camera</b> while walking to stream detections onto this map.
            </div>
          )}

          <div className="feed-list">
            {reports.map((r) => (
              <div
                key={r.id}
                className={`feed-item ${selectedReport?.id === r.id ? "selected" : ""}`}
                onClick={() => flyToReport(r)}
              >
                <img className="feed-thumb" src={r.image_url} alt={r.defect_type} />
                <div style={{ minWidth: 0 }}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.4rem",
                    }}
                  >
                    <span className={`badge ${r.defect_type.includes("pothole") ? "pothole" : "crack"}`}>
                      {r.defect_type}
                    </span>
                    <span className={`badge ${r.severity}`}>{r.severity}</span>
                  </div>
                  <div
                    style={{
                      fontSize: "0.75rem",
                      color: "#6c6582",
                      marginTop: "0.35rem",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {r.latitude.toFixed(5)}, {r.longitude.toFixed(5)} · {Math.round(r.confidence * 100)}%
                  </div>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      marginTop: "0.2rem",
                      fontSize: "0.71rem",
                      color: "#8a829e",
                    }}
                  >
                    <span>{formatTimestamp(r.created_at)}</span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void onDeleteOne(r.id);
                      }}
                      title="Delete pin"
                      style={{
                        border: "none",
                        background: "transparent",
                        color: "#be123c",
                        cursor: "pointer",
                        padding: 2,
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

