# BeRAM RoadAI — Real-Time Pothole & Crack Segmentation

Real-time instance segmentation system for detecting **potholes** and **road cracks** from a live phone camera, tagging detections with GPS and severity (`minor` / `moderate` / `severe`), suppressing duplicate reports, and streaming live pins onto a map dashboard.

- **GitHub Repository**: https://github.com/Krish-Parothi/BeRAM_Pothole_Detection
- **Live App & API (AWS EC2 HTTPS)**: https://13.201.168.34.sslip.io
  - Map Dashboard: https://13.201.168.34.sslip.io/
  - Live Phone Camera: https://13.201.168.34.sslip.io/scan
  - Photo Upload Tester: https://13.201.168.34.sslip.io/upload
  - API (`/predict`): `POST https://13.201.168.34.sslip.io/predict`
- **Demo Video (3–5 min real road walk)**: *[Add Google Drive / Unlisted YouTube / Repo video link after 500m road walk]*

---

## 1. Datasets & Licenses

| Dataset | Class Mapped | License | Cleaned Images Used | Source |
| --- | --- | --- | ---: | --- |
| `potholes_dataset-coco-segmentation` | `0: pothole` | CC BY 4.0 | 493 | [Roboflow Universe](https://universe.roboflow.com/yolov8-hzrxo/potholes_data) |
| `keremberke/pothole-segmentation` | `0: pothole` | CC BY 4.0 | 89 | [Hugging Face](https://huggingface.co/datasets/keremberke/pothole-segmentation) |
| `Crack-500` | `1: crack` | Research / Academic (CRACK500) | 1,763 | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) |
| `DeepCrack` | `1: crack` | Research / Academic (Wuhan Univ.) | 537 | [yhlleo/DeepCrack](https://github.com/yhlleo/DeepCrack) |
| **Unified Dataset (`datasets/unified_yolo/`)** | **pothole + crack** | **Mixed (70% / 20% / 10% group-split)** | **2,882** | Built via [convert_to_yolo.py](backend/ml/convert_to_yolo.py) |

### How Datasets Were Combined & Cleaned
- **Format unification**: Converted COCO polygon annotations (`pothole`) and binary crack masks (`cv2.RETR_TREE` + interior hole bridging + `0.6px` `approxPolyDP`) into unified YOLOv8 segmentation polygon labels (`0: pothole`, `1: crack`). Polygon-vs-mask IoU averaged `0.9915` on `Crack-500` and `0.9747` on `DeepCrack`.
- **Leakage prevention & quality filtering**:
  - Excluded `1,623` Roboflow pre-rotated black-border images, `53` exact MD5 duplicates, and `4` non-target/empty images (`object` category annotations discarded and logged).
  - Grouped augmented variants (`*.rf.*`) and cropped patches (`Crack-500`, `DeepCrack`) by original source photo **before** randomly splitting `2,103` train / `531` val / `248` test (`0` group overlaps, `0` MD5 overlaps across splits).
  - Capped redundant variants/crops per parent photo so `val` and `test` evaluate on distinct unseen scenes (`1` clean pothole variant per stem in `val`/`test`).
- Full conversion audit: [backend/ml/conversion_report.md](backend/ml/conversion_report.md).

---

## 2. Model, Training & Test Results

- **Model**: `YOLOv8s-seg` (`yolov8s-seg.pt`, COCO pretrained initialization, `mask_ratio=2` for sharper thin-crack `320×320` mask prototypes).
- **Hardware & Schedule**: Trained on `NVIDIA GeForce RTX 4060 Laptop GPU` for **`60` epochs** (`imgsz=640`, `optimizer="auto"`, cosine LR, `patience=0` to guarantee `>= 50` epochs while saving `best.pt` at peak validation fitness).
- **Train-Only Augmentations**:
  - `fliplr=0.5` (horizontal road mirror without inverting gravity)
  - `mosaic=1.0` (`close_mosaic=10`) & `copy_paste=0.15` (multi-scale context & higher defect instance density)
  - `scale=0.5`, `translate=0.1` (camera distance/angle variation while walking)
  - `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`, Albumentations `RandomBrightnessContrast(p=0.25)`, `CLAHE(p=0.1)` (sunlight, shadows, wet/dry asphalt)
  - Albumentations `MotionBlur(blur_limit=(3, 7), p=0.15)` (handheld walking camera shake)

### Held-Out Test Set Metrics (`248` images)

| Class | Mask mAP@50 | Mask mAP@50-95 | Box mAP@50 | Mask Precision | Mask Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All Classes** | **48.25%** | **23.33%** | **52.89%** | — | — |
| `pothole` (`0`) | **60.63%** | **34.41%** | 61.87% | 62.73% | 62.75% |
| `crack` (`1`) | **35.86%** | **12.24%** | 43.91% | 74.81% | 30.33% |

- **Per-class analysis**: Compact potholes achieve `60.63%` Mask mAP@50 (`92%` detection in normalized confusion matrix). Cracks are thin branching structures occupying a small fraction of their bounding boxes and often break into multiple disconnected ground-truth contours in `Crack-500`/`DeepCrack` — so even when `crack` achieves `74.81%` mask precision and `43.91%` box mAP@50, minor boundary shifts drop instance-level Mask IoU below `0.50`.
- **Speed**: **`86.94 FPS`** on RTX 4060 (`640px`), **`12.05 FPS`** on 2-CPU PyTorch (`416px`).
- **Submitted Training Files** ([backend/training_artifacts/](backend/training_artifacts)): `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, `best.pt`, `training_report.md`.

---

## 3. System Architecture & Features

- **Live Phone Camera (`/scan`)**: Rear camera streams frames via `WS /ws/stream`; renders live translucent segmentation masks and FPS on an HTML5 `<canvas>` overlay.
- **Severity Scoring**: Computes segmented mask area % of frame:
  - `pothole`: `< 1.5%` minor, `1.5%–5.0%` moderate, `>= 5.0%` severe
  - `crack`: `< 0.6%` minor, `0.6%–2.0%` moderate, `>= 2.0%` severe
- **No-Duplicate Suppression (Client + Server)**: Tracks recent reports by defect type using Haversine GPS distance (`<= 8.0m`) and cooldown (`<= 15.0s`) on both the phone and FastAPI SQLite repository so one defect across many frames creates only **1 pin**.
- **Live Map Dashboard (`/`)**: Leaflet OpenStreetMap updated in `< 2s` via `WS /ws/dashboard` without page refresh; clicking a pin displays the mask-annotated photo, type, severity, confidence, timestamp, and GPS coordinates.
- **Image Upload (`/upload`) & API (`POST /predict`)**: Accepts an image (and optional `latitude`, `longitude`) and returns JSON detections, confidence, severity, polygon masks, and base64 annotated mask preview.
- **Bonus Features**:
  - **Offline Mode**: Buffers GPS-tagged snapshots in `localStorage` when signal drops and auto-syncs on reconnect.
  - **Privacy Blur**: OpenCV `FaceDetectorYN` + plate-region Gaussian blur on saved/uploaded snapshots (protecting defect boxes).
  - **Road Health Map**: Color-coded polyline overlay connecting sequential defects by severity.
  - **Mobile-Friendly UI**: Responsive bottom pill navigation dock on phone screens.

---

## 4. Local Setup & Run

```powershell
# 1. Backend (Python 3.12 via uv)
uv sync --directory backend

# 2. Frontend build
npm install --prefix frontend
npm run build --prefix frontend

# 3. Start unified server (serves API + WebSockets + React UI)
uv run --directory backend uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` (Dashboard) or `/scan` (Live Camera) or `/upload` (Photo Inspect).

---

## 5. Real Road Walk Test (>= 500m)

> *Update this section after completing your 500m walk and recording the 3–5 minute side-by-side demo video.*

- **Distance walked**: `>= 500 m` (*city / street*)
- **Actual defects passed**: `Potholes: __ | Cracks: __`
- **Detected by system**: `__`
- **Missed**: `__`
- **Wrong alerts (false positives)**: `__`
- **Notes**: *Observations on lighting, speed, severity accuracy, and duplicate suppression.*
