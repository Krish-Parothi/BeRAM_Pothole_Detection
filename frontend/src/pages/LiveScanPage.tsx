import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CloudOff,
  Compass,
  Crosshair,
  Gauge,
  RefreshCw,
  Shield,
  Square,
  Wifi,
} from "lucide-react";
import type { Detection, QueuedOfflineReport } from "../types";
import {
  dataUrlToBlob,
  enqueueOfflineReport,
  haversineMeters,
  loadOfflineQueue,
  saveOfflineQueue,
} from "../utils/geo";

interface LiveScanPageProps {
  dedupDistanceM: number;
  dedupCooldownSec: number;
  onReportCreated: () => void;
  onQueueCountChange: (count: number) => void;
}

interface LastReportedEntry {
  lat: number;
  lon: number;
  timeMs: number;
}

const DEFECT_COLORS: Record<string, { fill: string; stroke: string }> = {
  pothole: { fill: "rgba(217, 22, 168, 0.34)", stroke: "#e11d9d" },
  crack: { fill: "rgba(249, 115, 22, 0.34)", stroke: "#f97316" },
};

export default function LiveScanPage({
  dedupDistanceM,
  dedupCooldownSec,
  onReportCreated,
  onQueueCountChange,
}: LiveScanPageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const transportModeRef = useRef<"ws" | "http">("ws");
  const wsFallbackTimerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const runningRef = useRef(false);
  const reportingLockRef = useRef(false);
  const lastReportByTypeRef = useRef<Record<string, LastReportedEntry>>({});
  const fpsTimestampsRef = useRef<number[]>([]);

  const [scanning, setScanning] = useState(false);
  const [fps, setFps] = useState(0);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [confThreshold, setConfThreshold] = useState(0.32);
  const [blurPrivacy, setBlurPrivacy] = useState(true);
  const [autoReport, setAutoReport] = useState(true);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [statusMessage, setStatusMessage] = useState("Tap Start Live Scan to open rear camera");
  const [cameraError, setCameraError] = useState<string | null>(null);

  // GPS state
  const [gps, setGps] = useState<{ lat: number; lon: number; acc: number } | null>(null);
  const [gpsError, setGpsError] = useState<string | null>(null);
  const [useSimulatedGps, setUseSimulatedGps] = useState(false);
  const [simLat, setSimLat] = useState(28.6139);
  const [simLon, setSimLon] = useState(77.209);

  // Offline queue state
  const [isOnline, setIsOnline] = useState<boolean>(navigator.onLine);
  const [offlineCount, setOfflineCount] = useState<number>(() => loadOfflineQueue().length);

  const confRef = useRef(confThreshold);
  confRef.current = confThreshold;
  const autoReportRef = useRef(autoReport);
  autoReportRef.current = autoReport;
  const blurRef = useRef(blurPrivacy);
  blurRef.current = blurPrivacy;

  const activeCoords = useSimulatedGps
    ? { lat: simLat, lon: simLon, acc: 5 }
    : gps;
  const activeCoordsRef = useRef(activeCoords);
  activeCoordsRef.current = activeCoords;

  // Watch browser online/offline & flush queued reports
  const flushOfflineQueue = useCallback(async () => {
    if (!navigator.onLine) return;
    const queue = loadOfflineQueue();
    if (queue.length === 0) return;

    const remaining: QueuedOfflineReport[] = [];
    for (const item of queue) {
      try {
        const blob = await dataUrlToBlob(item.imageDataUrl);
        const form = new FormData();
        form.append("image", blob, `offline_${item.id}.jpg`);
        form.append("latitude", String(item.latitude));
        form.append("longitude", String(item.longitude));
        form.append("conf", String(item.conf));
        form.append("blur_privacy", String(item.blurPrivacy));
        form.append("created_at", item.createdAt);

        const res = await fetch("/api/reports", { method: "POST", body: form });
        if (!res.ok) {
          remaining.push(item);
        } else {
          onReportCreated();
        }
      } catch {
        remaining.push(item);
      }
    }
    saveOfflineQueue(remaining);
    setOfflineCount(remaining.length);
    onQueueCountChange(remaining.length);
    if (queue.length > remaining.length) {
      setStatusMessage(`Synced ${queue.length - remaining.length} offline report(s) to map`);
    }
  }, [onQueueCountChange, onReportCreated]);

  useEffect(() => {
    const onOnline = () => {
      setIsOnline(true);
      void flushOfflineQueue();
    };
    const onOffline = () => setIsOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, [flushOfflineQueue]);

  // Watch live GPS position
  useEffect(() => {
    if (!("geolocation" in navigator)) {
      setGpsError("Geolocation not supported; enable Simulated GPS for testing.");
      return;
    }
    const watchId = navigator.geolocation.watchPosition(
      (pos) => {
        setGps({
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          acc: Math.round(pos.coords.accuracy),
        });
        setGpsError(null);
      },
      (err) => {
        setGpsError(err.message);
      },
      { enableHighAccuracy: true, maximumAge: 2000, timeout: 10000 }
    );
    return () => navigator.geolocation.clearWatch(watchId);
  }, []);

  const drawOverlay = useCallback((dets: Detection[]) => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    // Align normalized coords to object-fit: cover rendering
    const scale = Math.max(cw / vw, ch / vh);
    const drawnW = vw * scale;
    const drawnH = vh * scale;
    const offsetX = (cw - drawnW) / 2;
    const offsetY = (ch - drawnH) / 2;

    for (const det of dets) {
      const palette = DEFECT_COLORS[det.label] ?? {
        fill: "rgba(139, 44, 245, 0.34)",
        stroke: "#8b2cf5",
      };

      if (det.polygon && det.polygon.length >= 3) {
        ctx.beginPath();
        det.polygon.forEach(([px, py], idx) => {
          const x = offsetX + px * drawnW;
          const y = offsetY + py * drawnH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fillStyle = palette.fill;
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = palette.stroke;
        ctx.stroke();
      }

      const [bx1, by1, bx2, by2] = det.bbox_norm;
      const x1 = offsetX + bx1 * drawnW;
      const y1 = offsetY + by1 * drawnH;
      const bw = (bx2 - bx1) * drawnW;
      const bh = (by2 - by1) * drawnH;
      ctx.strokeStyle = palette.stroke;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1, y1, bw, bh);

      const tag = `${det.label} ${Math.round(det.confidence * 100)}% · ${det.severity}`;
      ctx.font = "600 12px 'Plus Jakarta Sans', sans-serif";
      const textW = ctx.measureText(tag).width;
      const tagY = Math.max(20, y1);
      ctx.fillStyle = palette.stroke;
      ctx.fillRect(x1, tagY - 20, textW + 14, 20);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, x1 + 7, tagY - 6);
    }
  }, []);

  const submitReportSnapshot = useCallback(
    async (dets: Detection[], forceReport = false) => {
      const coords = activeCoordsRef.current;
      const video = videoRef.current;
      if (!coords || !video || video.readyState < 2) {
        if (forceReport && !coords) {
          setStatusMessage("Waiting for GPS lock (or enable Simulated GPS for indoor test)");
        }
        return;
      }
      if (dets.length === 0 || reportingLockRef.current) return;

      const primaryType = dets[0].label;
      const nowMs = Date.now();
      const prev = lastReportByTypeRef.current[primaryType];

      if (!forceReport && prev) {
        const elapsedSec = (nowMs - prev.timeMs) / 1000;
        const distM = haversineMeters(prev.lat, prev.lon, coords.lat, coords.lon);
        if (elapsedSec < dedupCooldownSec && distM < dedupDistanceM) {
          setStatusMessage(
            `Dedup active: same ${primaryType} (${distM.toFixed(1)}m / ${elapsedSec.toFixed(0)}s)`
          );
          return;
        }
      }

      reportingLockRef.current = true;
      try {
        const snapCanvas = document.createElement("canvas");
        snapCanvas.width = video.videoWidth || 640;
        snapCanvas.height = video.videoHeight || 480;
        const sctx = snapCanvas.getContext("2d");
        if (!sctx) return;
        sctx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height);

        // Optimistically reserve dedup slot so consecutive frames never double-fire
        lastReportByTypeRef.current[primaryType] = {
          lat: coords.lat,
          lon: coords.lon,
          timeMs: nowMs,
        };

        if (!navigator.onLine) {
          const dataUrl = snapCanvas.toDataURL("image/jpeg", 0.85);
          const next = enqueueOfflineReport({
            id: Math.random().toString(36).slice(2, 10),
            imageDataUrl: dataUrl,
            latitude: coords.lat,
            longitude: coords.lon,
            conf: confRef.current,
            blurPrivacy: blurRef.current,
            createdAt: new Date().toISOString(),
            defectHint: primaryType,
          });
          setOfflineCount(next.length);
          onQueueCountChange(next.length);
          setStatusMessage(`Offline: queued ${primaryType} (${next.length} pending sync)`);
          return;
        }

        const blob = await new Promise<Blob | null>((resolve) =>
          snapCanvas.toBlob((b) => resolve(b), "image/jpeg", 0.86)
        );
        if (!blob) return;

        const form = new FormData();
        form.append("image", blob, "live_capture.jpg");
        form.append("latitude", String(coords.lat));
        form.append("longitude", String(coords.lon));
        form.append("conf", String(confRef.current));
        form.append("blur_privacy", String(blurRef.current));
        form.append("force", String(forceReport));

        const res = await fetch("/api/reports", { method: "POST", body: form });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.created && data.report) {
          setStatusMessage(
            `Pin added: ${data.report.defect_type} (${data.report.severity})`
          );
          onReportCreated();
        } else if (data.duplicate) {
          setStatusMessage(data.reason || "Server dedup skipped duplicate pin");
        }
      } catch {
        // Fallback to offline queue if request drops mid-walk
        const snapCanvas = document.createElement("canvas");
        snapCanvas.width = video.videoWidth || 640;
        snapCanvas.height = video.videoHeight || 480;
        const sctx = snapCanvas.getContext("2d");
        if (sctx) {
          sctx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height);
          const next = enqueueOfflineReport({
            id: Math.random().toString(36).slice(2, 10),
            imageDataUrl: snapCanvas.toDataURL("image/jpeg", 0.82),
            latitude: coords.lat,
            longitude: coords.lon,
            conf: confRef.current,
            blurPrivacy: blurRef.current,
            createdAt: new Date().toISOString(),
            defectHint: primaryType,
          });
          setOfflineCount(next.length);
          onQueueCountChange(next.length);
          setStatusMessage(`Network lost: saved ${primaryType} to offline queue`);
        }
      } finally {
        reportingLockRef.current = false;
      }
    },
    [dedupCooldownSec, dedupDistanceM, onQueueCountChange, onReportCreated]
  );

  const handleInferenceResult = useCallback(
    (dets: Detection[], inferenceMs: number | null) => {
      setDetections(dets);
      setLatencyMs(inferenceMs);
      drawOverlay(dets);

      const now = performance.now();
      fpsTimestampsRef.current = fpsTimestampsRef.current.filter((t) => now - t < 1500);
      fpsTimestampsRef.current.push(now);
      const spanSec =
        fpsTimestampsRef.current.length > 1
          ? (now - fpsTimestampsRef.current[0]) / 1000
          : 1;
      setFps(
        fpsTimestampsRef.current.length > 1
          ? Number(((fpsTimestampsRef.current.length - 1) / spanSec).toFixed(1))
          : 0
      );

      if (dets.length > 0 && autoReportRef.current) {
        void submitReportSnapshot(dets, false);
      }
    },
    [drawOverlay, submitReportSnapshot]
  );

  const sendNextFrame = useCallback(() => {
    if (!runningRef.current || inFlightRef.current) return;
    const video = videoRef.current;
    if (!video || video.readyState < 2) {
      window.setTimeout(sendNextFrame, 80);
      return;
    }

    let cap = captureCanvasRef.current;
    if (!cap) {
      cap = document.createElement("canvas");
      captureCanvasRef.current = cap;
    }
    const targetW = 480;
    const aspect = (video.videoHeight || 480) / Math.max(1, video.videoWidth || 640);
    cap.width = targetW;
    cap.height = Math.round(targetW * aspect);

    const ctx = cap.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, cap.width, cap.height);

    if (transportModeRef.current === "ws") {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        window.setTimeout(sendNextFrame, 80);
        return;
      }
      inFlightRef.current = true;
      const dataUrl = cap.toDataURL("image/jpeg", 0.72);
      ws.send(JSON.stringify({ image_b64: dataUrl, conf: confRef.current }));
      return;
    }

    // HTTP fallback streaming via POST /predict?live=true
    inFlightRef.current = true;
    cap.toBlob(
      async (blob) => {
        if (!blob || !runningRef.current) {
          inFlightRef.current = false;
          return;
        }
        try {
          const form = new FormData();
          form.append("image", blob, "frame.jpg");
          form.append("conf", String(confRef.current));
          form.append("include_annotated", "false");
          form.append("blur_privacy", "false");
          form.append("live", "true");
          const res = await fetch("/predict", { method: "POST", body: form });
          if (res.ok) {
            const data = await res.json();
            handleInferenceResult(data.detections || [], data.inference_ms ?? null);
          }
        } catch {
          // Transient mobile drop; keep loop alive
        } finally {
          inFlightRef.current = false;
          if (runningRef.current) {
            requestAnimationFrame(sendNextFrame);
          }
        }
      },
      "image/jpeg",
      0.72
    );
  }, [handleInferenceResult]);

  const stopScan = useCallback(() => {
    runningRef.current = false;
    inFlightRef.current = false;
    setScanning(false);
    setFps(0);
    setDetections([]);
    drawOverlay([]);

    if (wsFallbackTimerRef.current) {
      window.clearTimeout(wsFallbackTimerRef.current);
      wsFallbackTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setStatusMessage("Scanner stopped");
  }, [drawOverlay]);

  const startHttpStreaming = useCallback(() => {
    if (!runningRef.current && !streamRef.current) return;
    if (wsFallbackTimerRef.current) {
      window.clearTimeout(wsFallbackTimerRef.current);
      wsFallbackTimerRef.current = null;
    }
    transportModeRef.current = "http";
    runningRef.current = true;
    inFlightRef.current = false;
    setCameraError(null);
    setScanning(true);
    setStatusMessage("Scanning live (HTTPS fallback mode)...");
    sendNextFrame();
  }, [sendNextFrame]);

  const startScan = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        "Camera requires HTTPS or localhost. Open this site via HTTPS on your phone."
      );
      return;
    }
    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });
      } catch (camErr) {
        // Retry generic video constraints if exact/ideal rear constraint fails on device
        if (camErr instanceof DOMException && camErr.name === "NotAllowedError") {
          throw camErr;
        }
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      transportModeRef.current = "ws";
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);
      wsRef.current = ws;

      wsFallbackTimerRef.current = window.setTimeout(() => {
        if (ws.readyState !== WebSocket.OPEN && streamRef.current) {
          ws.close();
          startHttpStreaming();
        }
      }, 2500);

      ws.onopen = () => {
        if (wsFallbackTimerRef.current) {
          window.clearTimeout(wsFallbackTimerRef.current);
          wsFallbackTimerRef.current = null;
        }
        runningRef.current = true;
        inFlightRef.current = false;
        setScanning(true);
        setStatusMessage("Scanning road surface live...");
        sendNextFrame();
      };

      ws.onmessage = (event) => {
        inFlightRef.current = false;
        const data = JSON.parse(event.data);
        handleInferenceResult(data.detections || [], data.inference_ms ?? null);
        if (runningRef.current) {
          requestAnimationFrame(sendNextFrame);
        }
      };

      ws.onerror = () => {
        if (transportModeRef.current === "ws" && streamRef.current) {
          startHttpStreaming();
        }
      };

      ws.onclose = () => {
        if (transportModeRef.current === "ws" && streamRef.current && runningRef.current) {
          startHttpStreaming();
        }
      };
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : "Could not open camera");
      stopScan();
    }
  };

  useEffect(() => {
    return () => {
      stopScan();
    };
  }, [stopScan]);

  return (
    <div className="scan-layout">
      <div className="card">
        <div className="section-header">
          <div>
            <div className="section-title">Live Road Camera Scanner</div>
            <div className="section-sub">
              Real-time segmentation masks, GPS tagging &amp; anti-duplicate reporting
            </div>
          </div>
          <span className={`badge ${scanning ? "minor" : "moderate"}`}>
            {scanning ? `${fps} FPS` : "Standby"}
          </span>
        </div>

        <div className="camera-stage">
          <video ref={videoRef} className="camera-video" playsInline muted />
          <canvas ref={overlayRef} className="camera-overlay" />

          <div className="hud-top">
            <div className="hud-chip">
              <Gauge size={13} />
              {scanning ? `${fps} FPS` : "0 FPS"}
              {latencyMs !== null ? ` · ${latencyMs}ms` : ""}
            </div>
            <div className="hud-chip">
              <Compass size={13} />
              {activeCoords
                ? `${activeCoords.lat.toFixed(5)}, ${activeCoords.lon.toFixed(5)} (±${activeCoords.acc}m)`
                : "Acquiring GPS..."}
            </div>
            <div className="hud-chip">
              {isOnline ? <Wifi size={13} /> : <CloudOff size={13} />}
              {isOnline ? "Online" : "Offline"}
              {offlineCount > 0 ? ` · ${offlineCount} queued` : ""}
            </div>
          </div>

          <div className="hud-bottom-toast">
            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {statusMessage}
            </span>
            {detections.length > 0 && (
              <span className={`badge ${detections[0].severity}`}>
                {detections.length} defect{detections.length > 1 ? "s" : ""}
              </span>
            )}
          </div>
        </div>

        {cameraError && (
          <div
            style={{
              marginTop: "0.75rem",
              padding: "0.65rem 0.9rem",
              borderRadius: 12,
              background: "rgba(225, 29, 72, 0.1)",
              color: "#be123c",
              fontSize: "0.82rem",
              fontWeight: 600,
            }}
          >
            {cameraError}
          </div>
        )}

        <div className="control-dock">
          <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
            {!scanning ? (
              <button type="button" className="btn btn-primary" onClick={() => void startScan()}>
                <Camera size={16} />
                Start Live Scan
              </button>
            ) : (
              <button type="button" className="btn btn-danger-soft" onClick={stopScan}>
                <Square size={15} />
                Stop Scan
              </button>
            )}
            <button
              type="button"
              className="btn btn-soft"
              disabled={!scanning || detections.length === 0}
              onClick={() => void submitReportSnapshot(detections, true)}
            >
              <Crosshair size={15} />
              Snap &amp; Report Now
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "0.9rem", flexWrap: "wrap" }}>
            <label style={{ fontSize: "0.78rem", fontWeight: 600, color: "#6c6582" }}>
              Conf: {confThreshold.toFixed(2)}
              <input
                type="range"
                min={0.2}
                max={0.65}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(Number(e.target.value))}
                style={{ marginLeft: 8, verticalAlign: "middle", accentColor: "#d916a8" }}
              />
            </label>
          </div>
        </div>
      </div>

      {/* Right Settings & Anti-Duplicate Card */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
        <div className="section-title">Scanner Controls &amp; Safety</div>

        <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: "0.86rem", fontWeight: 600 }}>
          <span>Auto-Report Detections to Map</span>
          <input
            type="checkbox"
            checked={autoReport}
            onChange={(e) => setAutoReport(e.target.checked)}
            style={{ width: 18, height: 18, accentColor: "#d916a8" }}
          />
        </label>

        <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: "0.86rem", fontWeight: 600 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Shield size={15} color="#d916a8" />
            Blur Faces &amp; Plates (Bonus)
          </span>
          <input
            type="checkbox"
            checked={blurPrivacy}
            onChange={(e) => setBlurPrivacy(e.target.checked)}
            style={{ width: 18, height: 18, accentColor: "#d916a8" }}
          />
        </label>

        <div
          style={{
            background: "#f7f4fb",
            borderRadius: 14,
            padding: "0.85rem",
            fontSize: "0.8rem",
            color: "#6c6582",
            lineHeight: 1.5,
          }}
        >
          <strong style={{ color: "#161124" }}>No-Duplicate Guard:</strong> Same defect type within{" "}
          <b>{dedupDistanceM}m</b> and <b>{dedupCooldownSec}s</b> is suppressed both on-device and on the
          server so walking past one pothole creates only 1 map pin.
        </div>

        <div style={{ borderTop: "1px solid rgba(98, 70, 145, 0.1)", paddingTop: "0.75rem" }}>
          <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: "0.84rem", fontWeight: 600 }}>
            <span>Simulate GPS (Indoor Testing)</span>
            <input
              type="checkbox"
              checked={useSimulatedGps}
              onChange={(e) => setUseSimulatedGps(e.target.checked)}
              style={{ width: 18, height: 18, accentColor: "#d916a8" }}
            />
          </label>
          {gpsError && !useSimulatedGps && (
            <div style={{ fontSize: "0.76rem", color: "#b45309", marginTop: "0.35rem" }}>
              GPS warning: {gpsError}
            </div>
          )}
          {useSimulatedGps && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.5rem", marginTop: "0.55rem" }}>
              <input
                type="number"
                step="0.0001"
                className="input-field"
                value={simLat}
                onChange={(e) => setSimLat(Number(e.target.value))}
                placeholder="Latitude"
              />
              <input
                type="number"
                step="0.0001"
                className="input-field"
                value={simLon}
                onChange={(e) => setSimLon(Number(e.target.value))}
                placeholder="Longitude"
              />
            </div>
          )}
        </div>

        {offlineCount > 0 && (
          <button
            type="button"
            className="btn btn-soft"
            onClick={() => void flushOfflineQueue()}
            disabled={!isOnline}
          >
            <RefreshCw size={15} />
            Sync {offlineCount} Offline Report{offlineCount > 1 ? "s" : ""}
          </button>
        )}

        <div>
          <div style={{ fontSize: "0.8rem", fontWeight: 700, marginBottom: "0.45rem" }}>
            Live Detections ({detections.length})
          </div>
          {detections.length === 0 ? (
            <div style={{ fontSize: "0.79rem", color: "#8a829e" }}>
              Point camera at road surface to segment potholes and cracks.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
              {detections.map((d, idx) => (
                <div
                  key={`${d.label}-${idx}`}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    background: "#f7f4fb",
                    padding: "0.5rem 0.7rem",
                    borderRadius: 12,
                    fontSize: "0.8rem",
                  }}
                >
                  <span style={{ fontWeight: 700, textTransform: "capitalize" }}>{d.label}</span>
                  <div style={{ display: "flex", gap: "0.4rem", alignItems: "center" }}>
                    <span style={{ color: "#6c6582" }}>{Math.round(d.confidence * 100)}%</span>
                    <span className={`badge ${d.severity}`}>{d.severity}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

