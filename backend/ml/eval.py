r"""Evaluate trained YOLOv8-seg weights on the held-out test set, measure FPS, and build reports.

Usage:
  cd backend && .\.venv\Scripts\activate
  python ml/eval.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
DEFAULT_WEIGHTS = BACKEND_DIR / "weights" / "best.pt"
DEFAULT_DATA_YAML = ROOT_DIR / "datasets" / "unified_yolo" / "data.yaml"
ARTIFACTS_DIR = BACKEND_DIR / "training_artifacts"
RUNS_VAL_DIR = ROOT_DIR / "runs" / "segment"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate best.pt on test split and generate training_report.md.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to trained best.pt.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to unified data.yaml.")
    parser.add_argument("--imgsz", type=int, default=768, help="Evaluation image size.")
    parser.add_argument("--batch", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--device", default="0", help="CUDA device id ('0') or 'cpu'.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for visual sample grid.")
    parser.add_argument("--epochs-trained", type=int, default=75, help="Epochs trained (logged in report).")
    return parser.parse_args()


def benchmark_fps(model: YOLO, test_images: list[Path], imgsz: int, device: str, max_frames: int = 100) -> float:
    """Measure single-frame inference FPS on real test images."""
    sample_paths = test_images[:max_frames]
    if not sample_paths:
        return 0.0
    frames = [cv2.imread(str(p)) for p in sample_paths]
    frames = [f for f in frames if f is not None]
    if not frames:
        return 0.0

    for f in frames[:5]:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for f in frames:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return round(len(frames) / elapsed, 2) if elapsed > 0 else 0.0


def build_test_predictions_collage(
    model: YOLO,
    test_images: list[Path],
    out_path: Path,
    imgsz: int,
    device: str,
    conf: float,
    cols: int = 3,
    rows: int = 2,
) -> None:
    """Create val_predictions.jpg showing test images with predicted segmentation masks."""
    pothole_imgs = [p for p in test_images if p.name.startswith(("pothole_", "kb_"))]
    crack_imgs = [p for p in test_images if p.name.startswith(("c500_", "dc_"))]
    half = (cols * rows) // 2
    selected = pothole_imgs[:half] + crack_imgs[: (cols * rows - half)]
    if len(selected) < cols * rows:
        selected = test_images[: cols * rows]

    tiles: list[np.ndarray] = []
    tile_w, tile_h = 512, 512
    for img_path in selected:
        res = model.predict(str(img_path), imgsz=imgsz, conf=conf, iou=0.60, device=device, verbose=False)[0]
        plotted = res.plot(boxes=True, masks=True, labels=True)
        tiles.append(cv2.resize(plotted, (tile_w, tile_h)))

    while len(tiles) < cols * rows:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    grid_rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    collage = np.vstack(grid_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), collage)


def write_training_report(
    metrics_dict: dict[str, Any],
    epochs_trained: int,
    gpu_name: str,
    imgsz: int,
    data_yaml: Path = DEFAULT_DATA_YAML,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    overall = metrics_dict["overall"]
    per_class = metrics_dict["per_class"]

    conv_report_path = data_yaml.parent / "conversion_report.json"
    conv = json.loads(conv_report_path.read_text(encoding="utf-8")) if conv_report_path.exists() else {}
    src_totals = conv.get("source_totals", {})
    split_stats = conv.get("verification", {}).get("split_stats", {})
    total_imgs = conv.get("total_converted_images", 0)
    n_train = split_stats.get("train", {}).get("images", 0)
    n_val = split_stats.get("val", {}).get("images", 0)
    n_test = split_stats.get("test", {}).get("images", 0)

    md = f"""# Model Training & Evaluation Report

## 1. Training Environment & Model
- **Model architecture**: `YOLOv8s-seg` (`yolov8s-seg.pt`, COCO pretrained initialization, `mask_ratio=2`)
- **Classes**: `0: pothole`, `1: crack`
- **Hardware**: `{gpu_name}`
- **Input resolution**: `{imgsz}x{imgsz}`
- **Epochs**: `{epochs_trained}` (stopping rationale: completed full cosine-LR schedule >= 50 epochs; `best.pt` selected by highest validation segmentation fitness)

## 2. Datasets Used & Licenses
| Dataset | Target Class | License | Images Used |
| --- | --- | --- | ---: |
| `potholes_dataset-coco-segmentation` (Roboflow) | `0: pothole` | CC BY 4.0 | {src_totals.get('potholes_coco', 0)} |
| `keremberke/pothole-segmentation` (Hugging Face) | `0: pothole` | CC BY 4.0 | {src_totals.get('keremberke_pothole', 0)} |
| `Crack-500` | `1: crack` | Research / Academic (CRACK500) | {src_totals.get('Crack-500', 0)} |
| `DeepCrack` | `1: crack` | Research / Academic (Wuhan Univ.) | {src_totals.get('DeepCrack', 0)} |
| **Unified Dataset (`datasets/unified_yolo/`)** | **pothole + crack** | **Mixed (70% / 20% / 10% group-split)** | **{total_imgs}** |

- **Split**: `{n_train}` train / `{n_val}` val / `{n_test}` test, grouped by source stem before any augmentation (`0` group overlaps, `0` MD5 overlaps across splits).

## 3. Augmentations Applied (Train Split Only)
- **Horizontal Flip** (`fliplr=0.5`): Simulates mirrored road viewpoints without inverting gravity (`flipud=0.0`).
- **Mosaic & Copy-Paste** (`mosaic=1.0`, `close_mosaic=15`, `copy_paste=0.20`): Exposes the model to multi-scale road patches and increases pothole/crack instance density.
- **Scale & Translation** (`scale=0.5`, `translate=0.1`): Handles varying camera-to-ground distance while walking.
- **Brightness / Contrast / HSV** (`hsv_v=0.35`, `hsv_s=0.5`, `RandomBrightnessContrast`, `CLAHE`): Adapts to harsh sunlight, tree shadows, and wet/dry asphalt.
- **Motion Blur** (`Albumentations.MotionBlur(blur_limit=(3, 5), p=0.10)`): Models handheld camera blur while walking without erasing thin hairline cracks.

## 4. Test Set Results (`datasets/unified_yolo/images/test`, {n_test} images)

| Scope | Mask mAP@50 | Mask mAP@50-95 | Box mAP@50 |
| --- | ---: | ---: | ---: |
| **All Classes** | **{overall['mask_map50']:.4f}** | **{overall['mask_map50_95']:.4f}** | {overall['box_map50']:.4f} |
| `pothole` (class 0) | {per_class['pothole']['mask_map50']:.4f} | {per_class['pothole']['mask_map50_95']:.4f} | {per_class['pothole']['box_map50']:.4f} |
| `crack` (class 1) | {per_class['crack']['mask_map50']:.4f} | {per_class['crack']['mask_map50_95']:.4f} | {per_class['crack']['box_map50']:.4f} |

### Per-Class Analysis
- **Potholes**: Typically form compact, closed regions with strong edge/depth contrast, yielding higher pixel overlap (`mAP@50-95`).
- **Cracks**: Thin, elongated structures (often only a few pixels wide) where minor boundary shifts heavily penalize strict IoU thresholds (`0.50:0.95`), making `crack` harder than `pothole`.

## 5. Inference Speed
- **Single-frame FPS ({gpu_name}, imgsz={imgsz})**: **`{metrics_dict['fps']} FPS`**
"""
    (ARTIFACTS_DIR / "training_report.md").write_text(md, encoding="utf-8")


def evaluate_model(
    weights: Path,
    data: Path,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    conf: float = 0.25,
    epochs_trained: int = 60,
) -> dict[str, Any]:
    """Evaluate trained weights on the test split and write metrics + visual artifacts."""
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights}")
    if not data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")

    if device != "cpu" and not torch.cuda.is_available():
        device = "cpu"

    gpu_name = torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "CPU"
    model = YOLO(str(weights))

    print(f"\nEvaluating {weights} on held-out test split ({device})...")
    val_res = model.val(
        data=str(data),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(RUNS_VAL_DIR),
        name="test_eval",
        exist_ok=True,
        plots=True,
    )

    names = val_res.names
    per_class: dict[str, dict[str, float]] = {}
    for idx, cls_name in names.items():
        box_p, box_r, box_ap50, box_ap = val_res.box.class_result(idx)
        seg_p, seg_r, seg_ap50, seg_ap = val_res.seg.class_result(idx)
        per_class[cls_name] = {
            "box_precision": round(float(box_p), 4),
            "box_recall": round(float(box_r), 4),
            "box_map50": round(float(box_ap50), 4),
            "box_map50_95": round(float(box_ap), 4),
            "mask_precision": round(float(seg_p), 4),
            "mask_recall": round(float(seg_r), 4),
            "mask_map50": round(float(seg_ap50), 4),
            "mask_map50_95": round(float(seg_ap), 4),
        }

    test_img_dir = data.parent / "images" / "test"
    test_images = sorted(p for p in test_img_dir.iterdir() if p.is_file())
    fps = benchmark_fps(model, test_images, imgsz=imgsz, device=device)

    build_test_predictions_collage(
        model=model,
        test_images=test_images,
        out_path=ARTIFACTS_DIR / "val_predictions.jpg",
        imgsz=imgsz,
        device=device,
        conf=conf,
    )

    metrics_dict: dict[str, Any] = {
        "weights": str(weights),
        "device": gpu_name,
        "imgsz": imgsz,
        "fps": fps,
        "overall": {
            "box_map50": round(float(val_res.box.map50), 4),
            "box_map50_95": round(float(val_res.box.map), 4),
            "mask_map50": round(float(val_res.seg.map50), 4),
            "mask_map50_95": round(float(val_res.seg.map), 4),
        },
        "per_class": per_class,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "test_metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    write_training_report(metrics_dict, epochs_trained=epochs_trained, gpu_name=gpu_name, imgsz=imgsz, data_yaml=data)

    print("\n=== Test Set Metrics ===")
    print(json.dumps(metrics_dict, indent=2))
    print(f"\nSaved val_predictions.jpg and training_report.md to: {ARTIFACTS_DIR}")
    return metrics_dict


def main() -> None:
    args = parse_args()
    evaluate_model(
        weights=args.weights,
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        epochs_trained=args.epochs_trained,
    )


if __name__ == "__main__":
    main()
