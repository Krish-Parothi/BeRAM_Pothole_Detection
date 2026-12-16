import { useRef, useState } from "react";
import { Code2, ImagePlus, Shield, Sparkles } from "lucide-react";
import type { PredictResponse } from "../types";

export default function UploadInspectPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [latInput, setLatInput] = useState("");
  const [lonInput, setLonInput] = useState("");
  const [conf, setConf] = useState(0.3);
  const [blurPrivacy, setBlurPrivacy] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [showRawJson, setShowRawJson] = useState(false);

  const handleFile = (file: File) => {
    setSelectedFile(file);
    setResult(null);
    setError(null);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const runPrediction = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("image", selectedFile);
      if (latInput.trim()) form.append("latitude", latInput.trim());
      if (lonInput.trim()) form.append("longitude", lonInput.trim());
      form.append("conf", String(conf));
      form.append("blur_privacy", String(blurPrivacy));
      form.append("include_annotated", "true");

      const res = await fetch("/predict", { method: "POST", body: form });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      const data = (await res.json()) as PredictResponse;
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="upload-grid">
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
        <div>
          <div className="section-title">Photo Inspect (`/predict` API)</div>
          <div className="section-sub">
            Upload a road photo to inspect segmentation masks, confidence &amp; severity
          </div>
        </div>

        <div
          className="dropzone"
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f) handleFile(f);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFile(f);
            }}
          />
          <div
            className="kpi-icon magenta"
            style={{ margin: "0 auto 0.65rem", width: 48, height: 48 }}
          >
            <ImagePlus size={22} />
          </div>
          <div style={{ fontWeight: 700, fontSize: "0.92rem" }}>
            {selectedFile ? selectedFile.name : "Tap or drop a road photo"}
          </div>
          <div style={{ fontSize: "0.78rem", color: "#6c6582", marginTop: "0.2rem" }}>
            Supports JPG, PNG, WEBP
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.55rem" }}>
          <input
            className="input-field"
            type="number"
            step="any"
            placeholder="Latitude (optional)"
            value={latInput}
            onChange={(e) => setLatInput(e.target.value)}
          />
          <input
            className="input-field"
            type="number"
            step="any"
            placeholder="Longitude (optional)"
            value={lonInput}
            onChange={(e) => setLonInput(e.target.value)}
          />
        </div>

        <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "0.83rem", fontWeight: 600 }}>
          <span>Confidence Threshold ({conf.toFixed(2)})</span>
          <input
            type="range"
            min={0.15}
            max={0.75}
            step={0.05}
            value={conf}
            onChange={(e) => setConf(Number(e.target.value))}
            style={{ accentColor: "#d916a8" }}
          />
        </label>

        <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "0.83rem", fontWeight: 600 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Shield size={15} color="#d916a8" />
            Privacy Blur (Faces &amp; Plates)
          </span>
          <input
            type="checkbox"
            checked={blurPrivacy}
            onChange={(e) => setBlurPrivacy(e.target.checked)}
            style={{ width: 17, height: 17, accentColor: "#d916a8" }}
          />
        </label>

        <button
          type="button"
          className="btn btn-primary"
          disabled={!selectedFile || loading}
          onClick={() => void runPrediction()}
        >
          <Sparkles size={16} />
          {loading ? "Running Segmentation..." : "Detect Potholes & Cracks"}
        </button>

        {error && (
          <div style={{ color: "#be123c", fontSize: "0.82rem", fontWeight: 600 }}>
            Error: {error}
          </div>
        )}
      </div>

      {/* Results Column */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
        <div className="section-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="section-title">Segmentation Output</div>
            <div className="section-sub">
              {result
                ? `${result.count} detection(s) in ${result.inference_ms}ms`
                : "Upload an image to inspect predicted masks and JSON output"}
            </div>
          </div>
          {result && (
            <button
              type="button"
              className="btn btn-soft"
              style={{ padding: "0.35rem 0.75rem", fontSize: "0.76rem" }}
              onClick={() => setShowRawJson((v) => !v)}
            >
              <Code2 size={14} />
              {showRawJson ? "Hide JSON" : "View JSON"}
            </button>
          )}
        </div>

        {result?.annotated_image_base64 ? (
          <img
            className="preview-frame"
            src={`data:image/jpeg;base64,${result.annotated_image_base64}`}
            alt="Segmented prediction"
          />
        ) : previewUrl ? (
          <img className="preview-frame" src={previewUrl} alt="Uploaded preview" />
        ) : (
          <div
            style={{
              height: 300,
              borderRadius: 16,
              background: "#f7f4fb",
              display: "grid",
              placeItems: "center",
              color: "#8a829e",
              fontSize: "0.86rem",
            }}
          >
            Predicted mask preview will appear here
          </div>
        )}

        {result && (
          <>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
              {result.detections.length === 0 ? (
                <div style={{ fontSize: "0.84rem", color: "#6c6582" }}>
                  No potholes or cracks detected above confidence {conf.toFixed(2)}.
                </div>
              ) : (
                result.detections.map((d, i) => (
                  <div
                    key={`${d.label}-${i}`}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      background: "#f7f4fb",
                      padding: "0.65rem 0.85rem",
                      borderRadius: 14,
                    }}
                  >
                    <div>
                      <span className={`badge ${d.label === "pothole" ? "pothole" : "crack"}`}>
                        {d.label}
                      </span>
                      <span style={{ marginLeft: 10, fontSize: "0.82rem", color: "#6c6582" }}>
                        Mask area: <b>{d.mask_area_pct}%</b>
                      </span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      <strong style={{ fontSize: "0.85rem" }}>
                        {Math.round(d.confidence * 100)}%
                      </strong>
                      <span className={`badge ${d.severity}`}>{d.severity}</span>
                    </div>
                  </div>
                ))
              )}
            </div>

            {showRawJson && (
              <pre
                style={{
                  background: "#14101f",
                  color: "#e2dff0",
                  padding: "0.85rem",
                  borderRadius: 14,
                  fontSize: "0.74rem",
                  overflowX: "auto",
                  maxHeight: 260,
                }}
              >
                {JSON.stringify(
                  { ...result, annotated_image_base64: result.annotated_image_base64 ? "<base64_jpeg>" : null },
                  null,
                  2
                )}
              </pre>
            )}
          </>
        )}
      </div>
    </div>
  );
}

