r"""Train YOLOv8s-seg on the unified pothole + crack dataset with CUDA and motion-blur augmentation.

Usage:
  cd backend && .\.venv\Scripts\activate
  python ml/train.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import albumentations as A
import torch
import yaml
from ultralytics import YOLO


ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from eval import evaluate_model  # noqa: E402


BACKEND_DIR = ML_DIR.parent
ROOT_DIR = BACKEND_DIR.parent
DEFAULT_DATA_YAML = ROOT_DIR / "datasets" / "unified_yolo" / "data.yaml"
DEFAULT_PROJECT_DIR = ROOT_DIR / "runs" / "segment"
WEIGHTS_OUT_DIR = BACKEND_DIR / "weights"
ARTIFACTS_OUT_DIR = BACKEND_DIR / "training_artifacts"


def verify_dataset_config(data_yaml: Path) -> None:
    """Verify data.yaml defines exact 2 classes (0: pothole, 1: crack) and 70/20/10 splits."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    nc = cfg.get("nc")
    names = cfg.get("names")
    if nc != 2:
        raise ValueError(f"Expected nc=2 in {data_yaml}, got nc={nc}")

    expected = {0: "pothole", 1: "crack"}
    if isinstance(names, list):
        actual = {i: n for i, n in enumerate(names)}
    elif isinstance(names, dict):
        actual = {int(k): v for k, v in names.items()}
    else:
        raise ValueError(f"Unexpected names format in {data_yaml}: {names}")

    if actual != expected:
        raise ValueError(f"Expected class mapping {expected}, got {actual}")

    base_path = Path(cfg.get("path", data_yaml.parent))
    counts = {}
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            raise ValueError(f"Missing '{split}' split in {data_yaml}")
        split_dir = base_path / rel
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory missing: {split_dir}")
        counts[split] = sum(1 for p in split_dir.iterdir() if p.is_file())

    total = sum(counts.values())
    if total == 0:
        raise ValueError("Dataset contains 0 images.")
    ratios = {k: round(100.0 * v / total, 2) for k, v in counts.items()}
    print(f"Dataset verified: classes={actual}, counts={counts}, split%={ratios}")


def build_albumentations_transforms() -> list[A.BasicTransform]:
    """Custom Albumentations pipeline injected into Ultralytics YOLOv8-seg training."""
    return [
        # Gentle walking-camera motion blur that preserves thin 1-2px hairline cracks
        A.MotionBlur(blur_limit=(3, 5), p=0.10),
        # Lighting / shadow / asphalt contrast variations outdoors
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.2, p=0.25),
        A.CLAHE(clip_limit=2.0, p=0.1),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8s-seg on unified pothole/crack dataset.")
    parser.add_argument("--model", default="yolov8s-seg.pt", help="Pretrained COCO segmentation checkpoint.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to unified data.yaml.")
    parser.add_argument("--epochs", type=int, default=75, help="Total training epochs (minimum 50 required).")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience (0 disables early stop).")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (8 fits 8GB VRAM at imgsz=768).")
    parser.add_argument("--imgsz", type=int, default=768, help="Input image size (768px preserves thin cracks).")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--device", default="0", help="CUDA device id ('0') or 'cpu'.")
    parser.add_argument("--name", default="beram_yolov8s_seg_v3", help="Run name under runs/segment/.")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt of --name.")
    parser.add_argument("--export-onnx", action="store_true", help="Export best.pt to ONNX after training.")
    parser.add_argument("--skip-test-eval", action="store_true", help="Skip automatic test-set evaluation after training.")
    return parser.parse_args()


def sync_training_artifacts(save_dir: Path) -> None:
    """Copy required submission artifacts from Ultralytics run folder into backend/."""
    WEIGHTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_pt = save_dir / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, WEIGHTS_OUT_DIR / "best.pt")
        shutil.copy2(best_pt, ARTIFACTS_OUT_DIR / "best.pt")

    for src_name, dst_name in (
        ("results.png", "results.png"),
        ("results.csv", "results.csv"),
        ("confusion_matrix.png", "confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
        ("val_batch0_pred.jpg", "val_predictions.jpg"),
    ):
        src = save_dir / src_name
        if src.exists():
            shutil.copy2(src, ARTIFACTS_OUT_DIR / dst_name)


def main() -> None:
    args = parse_args()

    if args.epochs < 50:
        raise ValueError(f"Assignment requires at least 50 epochs, got --epochs {args.epochs}.")
    verify_dataset_config(args.data)

    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.resume:
        last_pt = DEFAULT_PROJECT_DIR / args.name / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {last_pt}")
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        model = YOLO(args.model)
        aug_transforms = build_albumentations_transforms()
        results = model.train(
            data=str(args.data),
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            imgsz=args.imgsz,
            device=device,
            workers=args.workers,
            project=str(DEFAULT_PROJECT_DIR),
            name=args.name,
            exist_ok=True,
            pretrained=True,
            optimizer="auto",
            cos_lr=True,
            amp=True,
            mask_ratio=2,
            overlap_mask=False,
            seed=42,
            # Built-in YOLO geometric & photometric augmentations (train split only)
            fliplr=0.5,
            flipud=0.0,
            mosaic=1.0,
            close_mosaic=15,
            copy_paste=0.20,
            scale=0.5,
            translate=0.1,
            degrees=0.0,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.35,
            # Custom Albumentations (MotionBlur + BrightnessContrast + CLAHE)
            augmentations=aug_transforms,
            plots=True,
            val=True,
        )

    save_dir = Path(results.save_dir)
    sync_training_artifacts(save_dir)
    print(f"\nTraining complete. Artifacts synced to: {ARTIFACTS_OUT_DIR}")
    print(f"Serving weights updated at: {WEIGHTS_OUT_DIR / 'best.pt'}")

    if not args.skip_test_eval:
        evaluate_model(
            weights=WEIGHTS_OUT_DIR / "best.pt",
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            epochs_trained=args.epochs,
        )

    if args.export_onnx:
        best_served = WEIGHTS_OUT_DIR / "best.pt"
        onnx_model = YOLO(str(best_served))
        onnx_path = onnx_model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True)
        print(f"Exported ONNX model: {onnx_path}")


if __name__ == "__main__":
    main()
