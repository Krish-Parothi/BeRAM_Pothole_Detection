"""YOLOv8s-seg inference, severity scoring, mask rendering, and privacy blurring."""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .config import DEFAULT_CONF, LIVE_IMGSZ, STATIC_IMGSZ, WEIGHTS_PT_PATH


MODELS_DIR = Path(__file__).resolve().parent / "models"
CLASS_COLORS_BGR = {
    "pothole": (168, 50, 232),   # Vibrant magenta-purple
    "crack": (20, 148, 245),     # Bright amber-orange
}
SEVERITY_ORDER = {"minor": 1, "moderate": 2, "severe": 3}


def classify_severity(label: str, mask_area_pct: float) -> str:
    """Assign minor / moderate / severe based on segmented mask percentage of frame."""
    if label == "crack":
        if mask_area_pct >= 2.0:
            return "severe"
        if mask_area_pct >= 0.6:
            return "moderate"
        return "minor"
    if mask_area_pct >= 5.0:
        return "severe"
    if mask_area_pct >= 1.5:
        return "moderate"
    return "minor"


class PrivacyBlurrer:
    """YuNet face detector + plate-like rectangle blur (protects defect boxes)."""

    def __init__(self) -> None:
        yunet_path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
        self.face_detector = (
            cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.6, 0.3, 5000)
            if yunet_path.exists()
            else None
        )
        self._lock = threading.Lock()

    @staticmethod
    def _overlaps_defect(box: tuple[int, int, int, int], defect_boxes: list[list[float]]) -> bool:
        x1, y1, x2, y2 = box
        for bx1, by1, bx2, by2 in defect_boxes:
            if x1 < bx2 and x2 > bx1 and y1 < by2 and y2 > by1:
                return True
        return False

    def apply(self, image_bgr: np.ndarray, defect_boxes: list[list[float]] | None = None) -> np.ndarray:
        out = image_bgr.copy()
        img_h, img_w = out.shape[:2]
        regions: list[tuple[int, int, int, int]] = []

        if self.face_detector is not None:
            with self._lock:
                self.face_detector.setInputSize((img_w, img_h))
                _, faces = self.face_detector.detect(out)
            if faces is not None:
                for face in faces:
                    fx, fy, fw, fh = [int(v) for v in face[:4]]
                    regions.append((fx, fy, fx + fw, fy + fh))

        # Lightweight high-contrast horizontal plate-region heuristic (upper 75% of road view)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
        grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = cv2.convertScaleAbs(grad_x)
        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3)))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        protected = defect_boxes or []
        for cnt in contours:
            px, py, pw, ph = cv2.boundingRect(cnt)
            if py > int(img_h * 0.75) or ph < 12 or pw < 38 or pw > int(img_w * 0.45):
                continue
            aspect = pw / float(max(1, ph))
            if 2.2 <= aspect <= 5.5 and cv2.contourArea(cnt) / float(pw * ph) > 0.45:
                cand = (px, py, px + pw, py + ph)
                if not self._overlaps_defect(cand, protected):
                    regions.append(cand)

        for x1, y1, x2, y2 in regions:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            if x2 > x1 and y2 > y1:
                roi = out[y1:y2, x1:x2]
                out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (31, 31), 0)
        return out


class RoadDefectDetector:
    """Thread-safe YOLOv8s-seg wrapper supporting CUDA and CPU inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cuda_available = torch.cuda.is_available()
        self.device = "cuda:0" if self.cuda_available else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if self.cuda_available else None
        self.blurrer = PrivacyBlurrer()

        self.model: YOLO | None = None
        if WEIGHTS_PT_PATH.exists():
            self.model = YOLO(str(WEIGHTS_PT_PATH), task="segment")
            # Warmup 1 frame so first live/predict call has zero cold-start latency
            self.model.predict(
                np.zeros((LIVE_IMGSZ, LIVE_IMGSZ, 3), dtype=np.uint8),
                imgsz=LIVE_IMGSZ,
                device=self.device,
                verbose=False,
            )

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def get_status(self) -> dict[str, Any]:
        return {
            "model_loaded": self.is_loaded,
            "weights_path": str(WEIGHTS_PT_PATH),
            "cuda_available": self.cuda_available,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = DEFAULT_CONF,
        live: bool = False,
        blur_privacy: bool = False,
        render_annotated: bool = False,
    ) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError(f"Trained weights not found at {WEIGHTS_PT_PATH}")

        h, w = image_bgr.shape[:2]
        frame_area = float(max(1, h * w))
        imgsz = LIVE_IMGSZ if live else STATIC_IMGSZ

        t0 = time.perf_counter()
        with self._lock:
            results = self.model.predict(
                image_bgr,
                imgsz=imgsz,
                conf=conf,
                iou=0.45,
                device=self.device,
                verbose=False,
            )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        res = results[0]
        names = res.names
        detections: list[dict[str, Any]] = []

        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            masks_xy = res.masks.xyn if res.masks is not None else [None] * len(boxes_xyxy)
            masks_data = res.masks.data.cpu().numpy() if res.masks is not None else None

            for idx, (box, score, cid) in enumerate(zip(boxes_xyxy, confs, cls_ids)):
                label = str(names.get(int(cid), f"class_{cid}"))
                poly_norm_arr = masks_xy[idx] if idx < len(masks_xy) else None

                if masks_data is not None and idx < len(masks_data):
                    m = masks_data[idx]
                    mask_area_pct = float((m > 0.5).sum()) / float(max(1, m.size)) * 100.0
                elif poly_norm_arr is not None and len(poly_norm_arr) >= 3:
                    pts_px = np.column_stack([poly_norm_arr[:, 0] * w, poly_norm_arr[:, 1] * h]).astype(np.int32)
                    mask_area_pct = float(cv2.contourArea(pts_px)) / frame_area * 100.0
                else:
                    bx1, by1, bx2, by2 = box
                    mask_area_pct = float(max(0.0, (bx2 - bx1) * (by2 - by1))) / frame_area * 100.0

                severity = classify_severity(label, mask_area_pct)

                polygon_points: list[list[float]] = []
                if poly_norm_arr is not None and len(poly_norm_arr) >= 3:
                    step = max(1, len(poly_norm_arr) // 60)
                    sampled = poly_norm_arr[::step]
                    polygon_points = [
                        [round(float(px), 4), round(float(py), 4)]
                        for px, py in sampled
                    ]

                detections.append(
                    {
                        "class_id": int(cid),
                        "label": label,
                        "confidence": round(float(score), 4),
                        "severity": severity,
                        "mask_area_pct": round(mask_area_pct, 3),
                        "bbox": [round(float(v), 1) for v in box.tolist()],
                        "bbox_norm": [
                            round(float(box[0] / w), 4),
                            round(float(box[1] / h), 4),
                            round(float(box[2] / w), 4),
                            round(float(box[3] / h), 4),
                        ],
                        "polygon": polygon_points,
                    }
                )

        overall_severity: str | None = None
        if detections:
            overall_severity = max(detections, key=lambda d: SEVERITY_ORDER.get(d["severity"], 0))["severity"]

        annotated_bgr: np.ndarray | None = None
        annotated_b64: str | None = None
        if render_annotated:
            defect_boxes = [d["bbox"] for d in detections]
            base_img = self.blurrer.apply(image_bgr, defect_boxes) if blur_privacy else image_bgr.copy()
            annotated_bgr = self.draw_detections(base_img, detections)
            ok, buf = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        return {
            "image_width": w,
            "image_height": h,
            "inference_ms": inference_ms,
            "count": len(detections),
            "overall_severity": overall_severity,
            "detections": detections,
            "annotated_bgr": annotated_bgr,
            "annotated_image_base64": annotated_b64,
        }

    @staticmethod
    def draw_detections(image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        """Render translucent segmentation masks, outlines, and badges onto an image."""
        h, w = image_bgr.shape[:2]
        overlay = image_bgr.copy()
        canvas = image_bgr.copy()

        for det in detections:
            label = det["label"]
            color = CLASS_COLORS_BGR.get(label, (217, 70, 239))
            poly = det.get("polygon") or []
            if len(poly) >= 3:
                pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            caption = f"{label} {int(det['confidence'] * 100)}% ({det['severity']})"
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ty = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
            cv2.putText(canvas, caption, (x1 + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        return cv2.addWeighted(overlay, 0.36, canvas, 0.64, 0)

