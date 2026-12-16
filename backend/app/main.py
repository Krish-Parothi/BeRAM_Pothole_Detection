"""FastAPI application for real-time pothole & crack segmentation, GPS reports, and live map."""

from __future__ import annotations

import base64
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import (
    CAPTURES_DIR,
    DB_PATH,
    DEDUP_COOLDOWN_SECONDS,
    DEDUP_DISTANCE_METERS,
    DEFAULT_CONF,
    FRONTEND_DIST_DIR,
)
from .database import ReportRepository
from .detector import RoadDefectDetector, SEVERITY_ORDER


class ConnectionManager:
    """Broadcasts live report updates to connected map dashboard clients."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)


def decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    return img


manager = ConnectionManager()
repo = ReportRepository(DB_PATH)
detector: RoadDefectDetector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    detector = RoadDefectDetector()
    yield


app = FastAPI(
    title="BeRAM Road Defect Detection API",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_detector() -> RoadDefectDetector:
    if detector is None or not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Trained weights not found at backend/weights/best.pt.",
        )
    return detector


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    status = detector.get_status() if detector else {"model_loaded": False}
    return {
        "status": "ok",
        "reports_count": repo.count_reports(),
        "dedup_distance_m": DEDUP_DISTANCE_METERS,
        "dedup_cooldown_sec": DEDUP_COOLDOWN_SECONDS,
        **status,
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    conf: float = Form(default=DEFAULT_CONF),
    include_annotated: bool = Form(default=True),
    blur_privacy: bool = Form(default=True),
    live: bool = Form(default=False),
) -> dict[str, Any]:
    """Run segmentation inference on an uploaded image (and optional GPS coordinates)."""
    det = get_detector()
    raw = await image.read()
    img_bgr = decode_image_bytes(raw)

    result = det.predict(
        img_bgr,
        conf=conf,
        live=live,
        blur_privacy=blur_privacy,
        render_annotated=include_annotated,
    )

    return {
        "filename": image.filename,
        "latitude": latitude,
        "longitude": longitude,
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "inference_ms": result["inference_ms"],
        "count": result["count"],
        "overall_severity": result["overall_severity"],
        "detections": result["detections"],
        "annotated_image_base64": result["annotated_image_base64"],
    }


@app.get("/api/reports")
async def list_reports(limit: int = 500) -> dict[str, Any]:
    reports = repo.list_reports(limit=limit)
    return {"count": len(reports), "reports": reports}


@app.post("/api/reports")
async def create_report(
    image: UploadFile = File(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    conf: float = Form(default=DEFAULT_CONF),
    blur_privacy: bool = Form(default=True),
    force: bool = Form(default=False),
    created_at: str | None = Form(default=None),
) -> dict[str, Any]:
    """Verify defect on snapshot, save mask-annotated photo, deduplicate, and push live pin."""
    det = get_detector()
    raw = await image.read()
    img_bgr = decode_image_bytes(raw)

    result = det.predict(
        img_bgr,
        conf=conf,
        live=False,
        blur_privacy=blur_privacy,
        render_annotated=True,
    )
    detections = result["detections"]
    if not detections:
        return {"created": False, "reason": "no_defect_detected", "detections": []}

    top_det = max(
        detections,
        key=lambda d: (SEVERITY_ORDER.get(d["severity"], 0), d["confidence"]),
    )
    classes_present = {d["label"] for d in detections}
    defect_type = "pothole & crack" if len(classes_present) > 1 else top_det["label"]
    severity = result["overall_severity"] or top_det["severity"]
    max_conf = max(d["confidence"] for d in detections)
    total_area_pct = sum(d["mask_area_pct"] for d in detections)

    if not force:
        dup = repo.find_recent_duplicate(
            latitude=latitude,
            longitude=longitude,
            defect_type=defect_type,
            max_distance_m=DEDUP_DISTANCE_METERS,
            cooldown_sec=DEDUP_COOLDOWN_SECONDS,
        )
        if dup is not None:
            return {
                "created": False,
                "duplicate": True,
                "reason": (
                    f"Duplicate {defect_type} within {dup['distance_m']}m "
                    f"({dup['age_sec']}s ago)"
                ),
                "existing_id": dup["id"],
            }

    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    img_name = f"defect_{uuid.uuid4().hex[:12]}.jpg"
    img_path = CAPTURES_DIR / img_name
    annotated = result["annotated_bgr"] if result["annotated_bgr"] is not None else img_bgr
    cv2.imwrite(str(img_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    report = repo.create_report(
        defect_type=defect_type,
        severity=severity,
        confidence=max_conf,
        mask_area_pct=total_area_pct,
        latitude=latitude,
        longitude=longitude,
        image_url=f"/captures/{img_name}",
        detections=detections,
        created_at=created_at,
    )

    await manager.broadcast({"type": "new_report", "report": report})
    return {"created": True, "duplicate": False, "report": report}


@app.delete("/api/reports/{report_id}")
async def delete_report(report_id: str) -> dict[str, Any]:
    deleted = repo.delete_report(report_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Report not found")
    await manager.broadcast({"type": "delete_report", "id": report_id})
    return {"deleted": True, "id": report_id}


@app.delete("/api/reports")
async def clear_reports() -> dict[str, Any]:
    count = repo.clear_reports()
    await manager.broadcast({"type": "clear_reports"})
    return {"cleared": count}


@app.websocket("/ws/stream")
async def stream_inference_websocket(websocket: WebSocket) -> None:
    """Low-latency live camera stream: receives JPEG bytes or JSON frame -> returns mask polygons."""
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            conf = DEFAULT_CONF
            raw_bytes: bytes | None = msg.get("bytes")
            if raw_bytes is None and msg.get("text"):
                payload = json.loads(msg["text"])
                conf = float(payload.get("conf", DEFAULT_CONF))
                b64 = payload.get("image_b64", "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64)

            if not raw_bytes:
                continue

            det = detector
            if det is None or not det.is_loaded:
                await websocket.send_json({"error": "model_not_loaded", "detections": []})
                continue

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                await websocket.send_json({"error": "bad_frame", "detections": []})
                continue

            res = det.predict(img_bgr, conf=conf, live=True, blur_privacy=False, render_annotated=False)
            await websocket.send_json(
                {
                    "image_width": res["image_width"],
                    "image_height": res["image_height"],
                    "inference_ms": res["inference_ms"],
                    "count": res["count"],
                    "overall_severity": res["overall_severity"],
                    "detections": res["detections"],
                }
            )
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/dashboard")
async def dashboard_websocket(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/captures", StaticFiles(directory=CAPTURES_DIR), name="captures")

if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST_DIR.resolve()):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
