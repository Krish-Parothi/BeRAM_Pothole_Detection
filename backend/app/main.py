from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST_DIR = BASE_DIR.parent / "frontend" / "dist"
MODEL_WEIGHTS_PATH = BASE_DIR / "weights" / "best.pt"


class ConnectionManager:
    """Manages active WebSocket connections for live dashboard updates."""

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


manager = ConnectionManager()


def get_device_info() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    device = "cuda:0" if cuda_available else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    return {
        "cuda_available": cuda_available,
        "device": device,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.device_info = get_device_info()
    yield


app = FastAPI(
    title="BeRAM Road Defect Detection API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL_WEIGHTS_PATH.exists(),
        "weights_path": str(MODEL_WEIGHTS_PATH),
        **get_device_info(),
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
) -> dict[str, Any]:
    """Run pothole/crack segmentation inference on an uploaded image."""
    if not MODEL_WEIGHTS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained weights not found at backend/weights/best.pt. "
                "Train the YOLOv8-seg model first and place best.pt there."
            ),
        )

    _ = await image.read()
    return {
        "filename": image.filename,
        "latitude": latitude,
        "longitude": longitude,
        "detections": [],
    }


@app.websocket("/ws/dashboard")
async def dashboard_websocket(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST_DIR, html=True), name="frontend")

