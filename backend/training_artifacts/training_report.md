# Model Training & Evaluation Report

## 1. Training Environment & Model
- **Model architecture**: `YOLOv8s-seg` (`yolov8s-seg.pt`, COCO pretrained initialization, `mask_ratio=2`)
- **Classes**: `0: pothole`, `1: crack`
- **Hardware**: `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Input resolution**: `768x768`
- **Epochs**: `75` (stopping rationale: completed full cosine-LR schedule >= 50 epochs; `best.pt` selected by highest validation segmentation fitness)

## 2. Datasets Used & Licenses
| Dataset | Target Class | License | Images Used |
| --- | --- | --- | ---: |
| `potholes_dataset-coco-segmentation` (Roboflow) | `0: pothole` | CC BY 4.0 | 565 |
| `keremberke/pothole-segmentation` (Hugging Face) | `0: pothole` | CC BY 4.0 | 89 |
| `Crack-500` | `1: crack` | Research / Academic (CRACK500) | 1324 |
| `DeepCrack` | `1: crack` | Research / Academic (Wuhan Univ.) | 537 |
| **Unified Dataset (`datasets/unified_yolo/`)** | **pothole + crack** | **Mixed (70% / 20% / 10% group-split)** | **2515** |

- **Split**: `1871` train / `440` val / `204` test, grouped by source stem before any augmentation (`0` group overlaps, `0` MD5 overlaps across splits).

## 3. Augmentations Applied (Train Split Only)
- **Horizontal Flip** (`fliplr=0.5`): Simulates mirrored road viewpoints without inverting gravity (`flipud=0.0`).
- **Mosaic & Copy-Paste** (`mosaic=1.0`, `close_mosaic=15`, `copy_paste=0.20`): Exposes the model to multi-scale road patches and increases pothole/crack instance density.
- **Scale & Translation** (`scale=0.5`, `translate=0.1`): Handles varying camera-to-ground distance while walking.
- **Brightness / Contrast / HSV** (`hsv_v=0.35`, `hsv_s=0.5`, `RandomBrightnessContrast`, `CLAHE`): Adapts to harsh sunlight, tree shadows, and wet/dry asphalt.
- **Motion Blur** (`Albumentations.MotionBlur(blur_limit=(3, 5), p=0.10)`): Models handheld camera blur while walking without erasing thin hairline cracks.

## 4. Test Set Results (`datasets/unified_yolo/images/test`, 204 images)

| Scope | Mask mAP@50 | Mask mAP@50-95 | Box mAP@50 |
| --- | ---: | ---: | ---: |
| **All Classes** | **0.5049** | **0.2372** | 0.5692 |
| `pothole` (class 0) | 0.6061 | 0.3431 | 0.6161 |
| `crack` (class 1) | 0.4037 | 0.1313 | 0.5223 |

### Per-Class Analysis
- **Potholes**: Typically form compact, closed regions with strong edge/depth contrast, yielding higher pixel overlap (`mAP@50-95`).
- **Cracks**: Thin, elongated structures (often only a few pixels wide) where minor boundary shifts heavily penalize strict IoU thresholds (`0.50:0.95`), making `crack` harder than `pothole`.

## 5. Inference Speed
- **Single-frame FPS (NVIDIA GeForce RTX 4060 Laptop GPU, imgsz=768)**: **`76.88 FPS`**
