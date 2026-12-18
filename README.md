# BeRAM RoadAI — Real-Time Pothole & Crack Segmentation

Real-time instance segmentation system for detecting **potholes** and **road cracks** from a live phone camera, tagging detections with GPS and severity (`minor` / `moderate` / `severe`), suppressing duplicate reports, and streaming live pins onto a map dashboard.

- **GitHub Repository**: https://github.com/Krish-Parothi/BeRAM_Pothole_Detection
- **Live App & API (AWS EC2 HTTPS)**: https://65.0.11.251.sslip.io
  - Map Dashboard: https://65.0.11.251.sslip.io/
  - Live Phone Camera: https://65.0.11.251.sslip.io/scan
  - Photo Upload Tester: https://65.0.11.251.sslip.io/upload
  - API (`/predict`): `POST https://65.0.11.251.sslip.io/predict`
- **Demo Video (3–5 min real road walk)**: [Google Drive Demo Video](https://drive.google.com/drive/folders/1K_M4zptPN__fjWeWwAraS_lSCGXL_nYu?usp=sharing)

---

## 1. Datasets & Licenses

| Dataset | Class Mapped | License | Cleaned Images Used | Source |
| --- | --- | --- | ---: | --- |
| `potholes_dataset-coco-segmentation` | `0: pothole` | CC BY 4.0 | 565 | [Roboflow Universe](https://universe.roboflow.com/yolov8-hzrxo/potholes_data) |
| `keremberke/pothole-segmentation` | `0: pothole` | CC BY 4.0 | 89 | [Hugging Face](https://huggingface.co/datasets/keremberke/pothole-segmentation) |
| `Crack-500` | `1: crack` | Research / Academic (CRACK500) | 1,324 | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) |
| `DeepCrack` | `1: crack` | Research / Academic (Wuhan Univ.) | 537 | [yhlleo/DeepCrack](https://github.com/yhlleo/DeepCrack) |
| **Unified Dataset (`datasets/unified_yolo/`)** | **pothole + crack** | **Mixed (70% / 20% / 10% group-split)** | **2,515** | Built via [convert_to_yolo.py](backend/ml/convert_to_yolo.py) |

### How Datasets Were Combined & Cleaned
- **Format unification**: Converted COCO polygon annotations (`pothole`) and binary crack masks (`5×5` ellipse `cv2.MORPH_CLOSE` gap-bridging + `cv2.RETR_TREE` + interior hole splicing + `0.7px` `approxPolyDP`, filtering sub-20px² noise) into unified YOLOv8 segmentation polygon labels (`0: pothole`, `1: crack`). Polygon-vs-mask IoU averaged `0.9803` on `Crack-500` and `0.9465` on `DeepCrack`.
- **Leakage prevention & quality filtering**:
  - Excluded `1,623` Roboflow pre-rotated black-border images, `53` exact MD5 duplicates, and `4` non-target/empty images (`3` `object` category annotations discarded and logged).
  - Grouped augmented variants (`*.rf.*`) and cropped patches (`Crack-500`, `DeepCrack`) by original source photo **before** randomly splitting `1,871` train / `440` val / `204` test (`0` group overlaps, `0` MD5 overlaps across splits).
  - Capped redundant variants/crops per parent photo (`394` pothole variants, `2,039` `Crack-500` crops) so `val` and `test` evaluate on distinct unseen scenes.
- Full conversion audit: [backend/ml/conversion_report.md](backend/ml/conversion_report.md).

---

## 2. Model, Training & Test Results

- **Model**: `YOLOv8s-seg` (`yolov8s-seg.pt`, COCO pretrained initialization, `mask_ratio=2` for sharper `384×384` mask prototypes at `768px`, and `overlap_mask=False` so overlapping cracks keep independent mask loss).
- **Hardware & Schedule**: Trained on `NVIDIA GeForce RTX 4060 Laptop GPU` for **`75` epochs** (`imgsz=768`, `batch=8`, `optimizer="auto"`, cosine LR, `patience=0` to guarantee `>= 50` epochs while saving `best.pt` at peak validation segmentation fitness).
- **Train-Only Augmentations**:
  - `fliplr=0.5`, `flipud=0.0` (horizontal road mirror without inverting gravity)
  - `mosaic=1.0` (`close_mosaic=15`) & `copy_paste=0.20` (multi-scale context & higher defect instance density)
  - `scale=0.5`, `translate=0.1` (camera distance/angle variation while walking)
  - `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`, Albumentations `RandomBrightnessContrast(p=0.25)`, `CLAHE(p=0.1)` (sunlight, shadows, wet/dry asphalt)
  - Albumentations `MotionBlur(blur_limit=(3, 5), p=0.10)` (handheld walking camera shake without erasing thin cracks)

### Held-Out Test Set Metrics (`204` images, `imgsz=768`)

| Class | Mask mAP@50 | Mask mAP@50-95 | Box mAP@50 | Mask Precision | Mask Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All Classes** | **50.49%** | **23.72%** | **56.92%** | — | — |
| `pothole` (`0`) | **60.61%** | **34.31%** | **61.61%** | 69.81% | 64.71% |
| `crack` (`1`) | **40.37%** | **13.13%** | **52.23%** | 75.31% | 32.21% |

- **Per-class analysis**: Compact potholes achieve `60.61%` Mask mAP@50 (`87%` accuracy in normalized confusion matrix, `0%` cross-class confusion). Cracks achieve `83%` true class accuracy, `75.31%` mask precision, and `52.23%` Box mAP@50 (`49.07%` Box Recall), while `40.37%` Mask mAP@50 reflects how thin 2–5px hairline cracks suffer from small 1–2px boundary shifts dropping strict Mask IoU below `0.50`.
- **Speed**: **`76.88 FPS`** on RTX 4060 (`768px`, `val`/`test` benchmark); live CPU server uses `LIVE_IMGSZ=480` ([config.py](backend/app/config.py)).
- **Submitted Training Files** ([backend/training_artifacts/](backend/training_artifacts)): `results.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`, `val_predictions.jpg`, `best.pt`, `training_report.md`.

### Training Iterations & Improvements (Run 1 ➔ Run 2 ➔ Run 3)

| Run | Dataset & Training Setup | Overall Mask mAP@50 | Pothole Mask mAP@50 | Crack Mask mAP@50 | Key Fix & Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| **Run 1** | v1 uncleaned (`636` test imgs), `640px`, `60` ep | 40.05% | 39.98% | 40.11% | Baseline; leaked/broken Roboflow rotations & thin-crack fragmentation limited accuracy |
| **Run 2** | v2 cleaned (`248` test imgs), `640px`, `60` ep, `mask_ratio=2` | 48.25% | **60.63%** | 35.86% | Removed `1,623` black-border copies + `53` MD5 dupes; pothole jumped `+20.65%` (`86.94 FPS`) |
| **Run 3 (Final)** | v3 balanced (`204` test imgs), `768px`, `75` ep, `overlap_mask=False`, `5×5 MORPH_CLOSE`, `copy_paste=0.20` | **50.49%** | **60.61%** | **40.37%** | Passed `>= 50%` Mask mAP@50 target; Crack Box mAP@50 rose `43.91%` ➔ **`52.23%`** (`76.88 FPS`) |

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

- **Distance walked**: `>= 500 m` (real city road)
- **Actual defects passed**: **`22` total** (`Potholes: 12 | Cracks: 10`)
- **Detected by system**: **`13` total** (`Potholes: 8 / 12` | `Cracks: 5 / 10`)
- **Missed**: **`9` total** (`Potholes: 4` | `Cracks: 5` — mostly hairline/low-contrast cracks and shallow edge breaks)
- **Wrong alerts (false positives)**: **`2–3`** (occasional dark road patch / shadow texture flagged as `crack`)
- **Notes**: Live segmentation overlay ran smoothly while walking, GPS-tagged pins appeared automatically on the map dashboard without refreshing, and `8m / 15s` Haversine + cooldown duplicate suppression ensured repeated frames of the same defect created only 1 pin.
- **Demo Video Link**: https://drive.google.com/drive/folders/1K_M4zptPN__fjWeWwAraS_lSCGXL_nYu?usp=sharing
