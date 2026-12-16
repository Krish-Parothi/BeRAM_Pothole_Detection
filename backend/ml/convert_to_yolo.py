"""Inspect, clean, convert, split (70/20/10 leak-free), and verify datasets into YOLOv8-seg format.

Sources (read-only):
  - datasets/potholes_dataset-coco-segmentation (COCO JSON -> class 0: pothole)
  - datasets/keremberke_pothole_segmentation (COCO JSON -> class 0: pothole)
  - datasets/Crack-500 (binary masks -> class 1: crack)
  - datasets/DeepCrack (binary masks -> class 1: crack)

Output:
  - datasets/unified_yolo/{images,labels}/{train,val,test}
  - datasets/unified_yolo/data.yaml
  - datasets/unified_yolo/conversion_report.md
  - datasets/unified_yolo/conversion_report.json
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "datasets"
OUTPUT_DIR = DATASETS_DIR / "unified_yolo"

SPLIT_RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}
RANDOM_SEED = 42
CLASS_NAMES = {0: "pothole", 1: "crack"}

# Quality / balance caps to prevent over-represented scenes or patches from dominating
MAX_POTHOLE_VARIANTS_TRAIN = 4
MAX_POTHOLE_VARIANTS_EVAL = 1
MAX_CRACK500_CROPS_PER_PARENT = 3


@dataclass
class SampleRecord:
    source: str
    group_id: str
    out_stem: str
    img_path: Path
    width: int
    height: int
    md5: str
    class_id: int
    polygons_norm: list[list[float]]


@dataclass
class ConversionLog:
    corrupt_images: list[dict[str, str]] = field(default_factory=list)
    duplicate_images: list[dict[str, str]] = field(default_factory=list)
    rotated_border_excluded: Counter = field(default_factory=Counter)
    capped_stem_variants: Counter = field(default_factory=Counter)
    unmatched_files: list[dict[str, str]] = field(default_factory=list)
    size_mismatches: list[dict[str, Any]] = field(default_factory=list)
    excluded_images: list[dict[str, str]] = field(default_factory=list)
    discarded_annotations: Counter = field(default_factory=Counter)
    discarded_annotation_samples: list[dict[str, str]] = field(default_factory=list)
    filtered_noise_contours: Counter = field(default_factory=Counter)
    mask_ious: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_image(path: Path) -> tuple[int, int, np.ndarray] | None:
    """Verify image decodes cleanly with PIL & OpenCV; return (width, height, bgr)."""
    try:
        with Image.open(path) as im:
            im.verify()
    except Exception:
        return None

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return None
    return w, h, img


def has_black_rotation_border(img: np.ndarray, patch: int = 15, thresh: float = 5.0) -> bool:
    """Detect synthetic black triangles in image corners caused by Roboflow pre-rotation."""
    h, w = img.shape[:2]
    if h < patch * 2 or w < patch * 2:
        return False
    corners = (
        img[:patch, :patch],
        img[:patch, -patch:],
        img[-patch:, :patch],
        img[-patch:, -patch:],
    )
    return any(float(c.mean()) < thresh for c in corners)


def polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def normalize_polygon(pts: np.ndarray, width: int, height: int) -> list[float] | None:
    """Clip points to image bounds, validate area/vertices, and return normalized flat list."""
    if len(pts) < 3:
        return None
    pts = pts.astype(np.float64).copy()
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height))

    x_span = float(pts[:, 0].max() - pts[:, 0].min())
    y_span = float(pts[:, 1].max() - pts[:, 1].min())
    if x_span < 1.0 or y_span < 1.0:
        return None

    arc = float(cv2.arcLength(pts.astype(np.float32).reshape(-1, 1, 2), True))
    if polygon_area(pts) < 2.0 and arc < 8.0:
        return None

    pts[:, 0] = np.clip(pts[:, 0] / float(width), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(height), 0.0, 1.0)
    flat: list[float] = []
    for x, y in pts:
        flat.append(round(float(x), 6))
        flat.append(round(float(y), 6))
    return flat


def merge_hole(outer: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Splice an interior hole contour into an outer contour via shortest vertex bridge."""
    diff = outer[:, None, :] - hole[None, :, :]
    d2 = (diff ** 2).sum(axis=2)
    oi, hi = np.unravel_index(int(np.argmin(d2)), d2.shape)
    hole_rev = hole[::-1]
    hi_rev = len(hole) - 1 - hi
    hole_rot = np.roll(hole_rev, -hi_rev, axis=0)
    return np.vstack([outer[: oi + 1], hole_rot, hole_rot[:1], outer[oi:]])


def mask_to_polygons(
    binary_mask: np.ndarray,
    width: int,
    height: int,
    source_name: str,
    log: ConversionLog,
) -> list[list[float]]:
    """Convert a binary uint8 (0/255) mask into simplified, gap-bridged YOLO polygons."""
    # Bridge tiny 2-4px mask gaps so single cracks don't shatter into 15+ fragments
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    contours, hier = cv2.findContours(closed_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(contours) == 0:
        return []
    hier = hier[0]

    depths = {}
    for idx in range(len(contours)):
        d = 0
        parent = hier[idx][3]
        while parent != -1:
            d += 1
            parent = hier[parent][3]
        depths[idx] = d

    polys_px: list[np.ndarray] = []
    polys_norm: list[list[float]] = []

    for idx, c in enumerate(contours):
        if depths[idx] % 2 != 0:
            continue

        area = cv2.contourArea(c)
        arc = cv2.arcLength(c, True)
        if len(c) < 3 or (area < 20.0 and arc < 18.0):
            log.filtered_noise_contours[source_name] += 1
            continue

        c_approx = cv2.approxPolyDP(c, 0.7, True)
        pts = c_approx.reshape(-1, 2) if len(c_approx) >= 3 else c.reshape(-1, 2)

        child = hier[idx][2]
        while child != -1:
            hc = contours[child]
            if len(hc) >= 3 and cv2.contourArea(hc) >= 4.0:
                hc_approx = cv2.approxPolyDP(hc, 0.7, True)
                h_pts = hc_approx.reshape(-1, 2) if len(hc_approx) >= 3 else hc.reshape(-1, 2)
                pts = merge_hole(pts, h_pts)
            else:
                log.filtered_noise_contours[source_name] += 1
            child = hier[child][0]

        norm = normalize_polygon(pts, width, height)
        if norm is not None:
            polys_px.append(pts)
            polys_norm.append(norm)
        else:
            log.filtered_noise_contours[source_name] += 1

    if polys_px:
        recon = np.zeros_like(binary_mask)
        cv2.fillPoly(recon, [p.astype(np.int32) for p in polys_px], 255)
        inter = int(np.logical_and(binary_mask > 0, recon > 0).sum())
        union = int(np.logical_or(binary_mask > 0, recon > 0).sum())
        if union > 0:
            log.mask_ious[source_name].append(inter / union)

    return polys_norm


def collect_coco_potholes(
    source_name: str,
    prefix: str,
    root: Path,
    log: ConversionLog,
    seen_md5: dict[str, str],
) -> list[SampleRecord]:
    """Collect clean, non-rotated pothole annotations from a COCO-format directory."""
    records: list[SampleRecord] = []
    if not root.exists():
        return records

    for split in ("train", "valid", "test"):
        split_dir = root / split
        ann_path = split_dir / "_annotations.coco.json"
        if not ann_path.exists():
            continue

        data = json.loads(ann_path.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in data.get("categories", [])}
        pothole_cat_ids = {cid for cid, name in cats.items() if name.lower() == "pothole"}

        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_img[ann["image_id"]].append(ann)

        for img_info in data.get("images", []):
            fname = img_info["file_name"]
            img_path = split_dir / fname
            if not img_path.exists():
                log.unmatched_files.append({"source": source_name, "file": f"{split}/{fname}", "reason": "missing_image_file"})
                continue

            validated = validate_image(img_path)
            if validated is None:
                log.corrupt_images.append({"source": source_name, "file": f"{split}/{fname}"})
                continue
            w, h, bgr = validated

            if has_black_rotation_border(bgr):
                log.rotated_border_excluded[source_name] += 1
                continue

            md5 = compute_md5(img_path)
            if md5 in seen_md5:
                log.duplicate_images.append({"source": source_name, "file": f"{split}/{fname}", "duplicate_of": seen_md5[md5]})
                continue

            img_anns = anns_by_img.get(img_info["id"], [])
            polys_norm: list[list[float]] = []

            for ann in img_anns:
                cat_id = ann.get("category_id")
                cat_name = cats.get(cat_id, str(cat_id))
                if cat_id not in pothole_cat_ids:
                    key = f"{source_name}:non_target_category:{cat_name}"
                    log.discarded_annotations[key] += 1
                    if len(log.discarded_annotation_samples) < 30:
                        log.discarded_annotation_samples.append({
                            "source": source_name,
                            "file": f"{split}/{fname}",
                            "reason": f"non_target_category:{cat_name}",
                        })
                    continue

                seg = ann.get("segmentation")
                if not isinstance(seg, list) or len(seg) == 0:
                    log.discarded_annotations[f"{source_name}:empty_or_non_poly_seg"] += 1
                    continue

                for poly in seg:
                    if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                        log.discarded_annotations[f"{source_name}:invalid_poly_coords"] += 1
                        continue
                    pts = np.array(poly, dtype=np.float64).reshape(-1, 2)
                    norm = normalize_polygon(pts, w, h)
                    if norm is None:
                        log.discarded_annotations[f"{source_name}:degenerate_poly"] += 1
                        continue
                    polys_norm.append(norm)

            if not polys_norm:
                log.excluded_images.append({
                    "source": source_name,
                    "file": f"{split}/{fname}",
                    "reason": "no_valid_pothole_annotations",
                })
                continue

            seen_md5[md5] = f"{source_name}/{split}/{fname}"
            base_stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", Path(fname).stem)
            out_stem = f"{prefix}_{split}_{img_info['id']}_{Path(fname).stem}"
            records.append(
                SampleRecord(
                    source=source_name,
                    group_id=f"pothole::{base_stem}",
                    out_stem=out_stem,
                    img_path=img_path,
                    width=w,
                    height=h,
                    md5=md5,
                    class_id=0,
                    polygons_norm=polys_norm,
                )
            )
    return records


def collect_mask_dataset(
    source_name: str,
    prefix: str,
    pairs: list[tuple[str, Path, Path]],
    group_fn,
    log: ConversionLog,
    seen_md5: dict[str, str],
) -> list[SampleRecord]:
    records: list[SampleRecord] = []

    for orig_split, img_path, mask_path in pairs:
        validated = validate_image(img_path)
        if validated is None:
            log.corrupt_images.append({"source": source_name, "file": f"{orig_split}/{img_path.name}"})
            continue
        w, h, _ = validated

        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.size == 0:
            log.corrupt_images.append({"source": source_name, "file": f"{orig_split}/{mask_path.name} (mask)"})
            continue
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape[:2] != (h, w):
            log.size_mismatches.append({
                "source": source_name,
                "file": f"{orig_split}/{img_path.name}",
                "image_hw": [h, w],
                "mask_hw": list(mask.shape[:2]),
            })
            continue

        md5 = compute_md5(img_path)
        if md5 in seen_md5:
            log.duplicate_images.append({
                "source": source_name,
                "file": f"{orig_split}/{img_path.name}",
                "duplicate_of": seen_md5[md5],
            })
            continue

        binary = (mask >= 128).astype(np.uint8) * 255
        polys_norm = mask_to_polygons(binary, w, h, source_name, log)
        if not polys_norm:
            log.excluded_images.append({
                "source": source_name,
                "file": f"{orig_split}/{img_path.name}",
                "reason": "empty_or_subthreshold_mask",
            })
            continue

        seen_md5[md5] = f"{source_name}/{orig_split}/{img_path.name}"
        group_id = group_fn(img_path.stem)
        out_stem = f"{prefix}_{orig_split}_{img_path.stem}"
        records.append(
            SampleRecord(
                source=source_name,
                group_id=group_id,
                out_stem=out_stem,
                img_path=img_path,
                width=w,
                height=h,
                md5=md5,
                class_id=1,
                polygons_norm=polys_norm,
            )
        )
    return records


def collect_crack500(log: ConversionLog, seen_md5: dict[str, str]) -> list[SampleRecord]:
    root = DATASETS_DIR / "Crack-500"
    pairs: list[tuple[str, Path, Path]] = []
    for split in ("train", "val", "test"):
        img_dir = root / split / "images"
        mask_dir = root / split / "masks"
        masks_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}
        matched_masks = set()
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file():
                continue
            mask_p = masks_by_stem.get(img_p.stem)
            if mask_p is None:
                log.unmatched_files.append({"source": "Crack-500", "file": f"{split}/images/{img_p.name}", "reason": "missing_mask"})
                continue
            matched_masks.add(img_p.stem)
            pairs.append((split, img_p, mask_p))
        for m_stem, m_p in masks_by_stem.items():
            if m_stem not in matched_masks:
                log.unmatched_files.append({"source": "Crack-500", "file": f"{split}/masks/{m_p.name}", "reason": "orphan_mask"})

    return collect_mask_dataset(
        source_name="Crack-500",
        prefix="c500",
        pairs=pairs,
        group_fn=lambda stem: f"crack500::{re.sub(r'(_\d+_\d+|_\d+)$', '', stem)}",
        log=log,
        seen_md5=seen_md5,
    )


def collect_deepcrack(log: ConversionLog, seen_md5: dict[str, str]) -> list[SampleRecord]:
    root = DATASETS_DIR / "DeepCrack"
    pairs: list[tuple[str, Path, Path]] = []
    for split, img_sub, lab_sub in (
        ("train", "train_img", "train_lab"),
        ("test", "test_img", "test_lab"),
    ):
        img_dir = root / img_sub
        lab_dir = root / lab_sub
        labs_by_stem = {p.stem: p for p in lab_dir.iterdir() if p.is_file()}
        matched_labs = set()
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file():
                continue
            lab_p = labs_by_stem.get(img_p.stem)
            if lab_p is None:
                log.unmatched_files.append({"source": "DeepCrack", "file": f"{img_sub}/{img_p.name}", "reason": "missing_mask"})
                continue
            matched_labs.add(img_p.stem)
            pairs.append((split, img_p, lab_p))
        for l_stem, l_p in labs_by_stem.items():
            if l_stem not in matched_labs:
                log.unmatched_files.append({"source": "DeepCrack", "file": f"{lab_sub}/{l_p.name}", "reason": "orphan_mask"})

    return collect_mask_dataset(
        source_name="DeepCrack",
        prefix="dc",
        pairs=pairs,
        group_fn=lambda stem: f"deepcrack::{stem.split('-')[0]}",
        log=log,
        seen_md5=seen_md5,
    )


def group_balanced_split(
    records: list[SampleRecord],
    log: ConversionLog,
    seed: int = RANDOM_SEED,
) -> dict[str, list[SampleRecord]]:
    """Split groups randomly 70/20/10 per class, then cap redundant copies for quality & balance."""
    rng = random.Random(seed)
    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}

    # Group all records globally by group_id (merges any matching stems across pothole sources)
    by_class_group: dict[int, dict[str, list[SampleRecord]]] = {0: defaultdict(list), 1: defaultdict(list)}
    for rec in records:
        by_class_group[rec.class_id][rec.group_id].append(rec)

    for cid in (0, 1):
        groups = list(by_class_group[cid].items())
        rng.shuffle(groups)
        n_groups = len(groups)
        n_train = round(SPLIT_RATIOS["train"] * n_groups)
        n_val = round(SPLIT_RATIOS["val"] * n_groups)

        split_groups = {
            "train": groups[:n_train],
            "val": groups[n_train : n_train + n_val],
            "test": groups[n_train + n_val :],
        }

        for split_name, grp_list in split_groups.items():
            for _, recs in grp_list:
                recs_shuffled = list(recs)
                rng.shuffle(recs_shuffled)

                # Separate by source for clean capping
                if cid == 0:
                    cap = MAX_POTHOLE_VARIANTS_TRAIN if split_name == "train" else MAX_POTHOLE_VARIANTS_EVAL
                    if len(recs_shuffled) > cap:
                        log.capped_stem_variants["pothole_variants_capped"] += len(recs_shuffled) - cap
                        recs_shuffled = recs_shuffled[:cap]
                else:
                    c500_recs = [r for r in recs_shuffled if r.source == "Crack-500"]
                    other_recs = [r for r in recs_shuffled if r.source != "Crack-500"]
                    if len(c500_recs) > MAX_CRACK500_CROPS_PER_PARENT:
                        log.capped_stem_variants["Crack-500_crops_capped"] += len(c500_recs) - MAX_CRACK500_CROPS_PER_PARENT
                        c500_recs = c500_recs[:MAX_CRACK500_CROPS_PER_PARENT]
                    recs_shuffled = other_recs + c500_recs

                splits[split_name].extend(recs_shuffled)

    return splits


def write_yolo_dataset(splits: dict[str, list[SampleRecord]]) -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split_name in ("train", "val", "test"):
        (OUTPUT_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        for rec in splits[split_name]:
            ext = rec.img_path.suffix.lower()
            dst_img = OUTPUT_DIR / "images" / split_name / f"{rec.out_stem}{ext}"
            dst_lbl = OUTPUT_DIR / "labels" / split_name / f"{rec.out_stem}.txt"

            shutil.copy2(rec.img_path, dst_img)
            lines = [
                f"{rec.class_id} " + " ".join(f"{v:.6f}" for v in poly)
                for poly in rec.polygons_norm
            ]
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_text = (
        f"path: {OUTPUT_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: pothole\n"
        f"  1: crack\n"
    )
    (OUTPUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")


def verify_output_dataset(splits: dict[str, list[SampleRecord]]) -> dict[str, Any]:
    """Verify 1:1 image-label parity, valid YOLO polygon syntax, class mapping, and zero leakage."""
    errors: list[str] = []
    split_groups: dict[str, set[str]] = defaultdict(set)
    split_md5s: dict[str, set[str]] = defaultdict(set)
    stats: dict[str, Any] = {}

    for split_name in ("train", "val", "test"):
        for rec in splits[split_name]:
            split_groups[split_name].add(rec.group_id)
            split_md5s[split_name].add(rec.md5)

        img_dir = OUTPUT_DIR / "images" / split_name
        lbl_dir = OUTPUT_DIR / "labels" / split_name
        imgs = {p.stem: p for p in img_dir.iterdir() if p.is_file()}
        lbls = {p.stem: p for p in lbl_dir.iterdir() if p.is_file()}

        if set(imgs.keys()) != set(lbls.keys()):
            missing_lbl = len(set(imgs.keys()) - set(lbls.keys()))
            missing_img = len(set(lbls.keys()) - set(imgs.keys()))
            errors.append(f"[{split_name}] mismatch imgs vs lbls: missing_lbl={missing_lbl}, missing_img={missing_img}")

        class_img_counts = Counter()
        class_poly_counts = Counter()
        poly_verts: list[int] = []
        polys_per_img: list[int] = []

        for stem, lbl_path in lbls.items():
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                errors.append(f"[{split_name}] empty label file: {lbl_path.name}")
                continue
            polys_per_img.append(len(lines))
            img_classes = set()
            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                if cid not in (0, 1):
                    errors.append(f"[{split_name}] invalid class id {cid} in {lbl_path.name}")
                    continue
                coords = [float(x) for x in parts[1:]]
                if len(coords) < 6 or len(coords) % 2 != 0:
                    errors.append(f"[{split_name}] invalid polygon length {len(coords)} in {lbl_path.name}")
                    continue
                if any(c < 0.0 or c > 1.0 or not np.isfinite(c) for c in coords):
                    errors.append(f"[{split_name}] out-of-range coords in {lbl_path.name}")
                    continue
                img_classes.add(cid)
                class_poly_counts[CLASS_NAMES[cid]] += 1
                poly_verts.append(len(coords) // 2)
            for cid in img_classes:
                class_img_counts[CLASS_NAMES[cid]] += 1

        if len(class_img_counts) < 2:
            errors.append(f"[{split_name}] missing one of the 2 classes: {dict(class_img_counts)}")

        stats[split_name] = {
            "images": len(imgs),
            "labels": len(lbls),
            "class_image_counts": dict(class_img_counts),
            "class_polygon_counts": dict(class_poly_counts),
            "polygons_per_image": {
                "min": min(polys_per_img) if polys_per_img else 0,
                "mean": round(float(np.mean(polys_per_img)), 2) if polys_per_img else 0.0,
                "max": max(polys_per_img) if polys_per_img else 0,
            },
            "vertices_per_polygon": {
                "min": min(poly_verts) if poly_verts else 0,
                "mean": round(float(np.mean(poly_verts)), 2) if poly_verts else 0.0,
                "max": max(poly_verts) if poly_verts else 0,
            },
        }

    group_overlaps = {
        "train_val": len(split_groups["train"] & split_groups["val"]),
        "train_test": len(split_groups["train"] & split_groups["test"]),
        "val_test": len(split_groups["val"] & split_groups["test"]),
    }
    md5_overlaps = {
        "train_val": len(split_md5s["train"] & split_md5s["val"]),
        "train_test": len(split_md5s["train"] & split_md5s["test"]),
        "val_test": len(split_md5s["val"] & split_md5s["test"]),
    }
    if any(v > 0 for v in group_overlaps.values()) or any(v > 0 for v in md5_overlaps.values()):
        errors.append(f"Leakage detected! group_overlaps={group_overlaps}, md5_overlaps={md5_overlaps}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "group_overlaps": group_overlaps,
        "md5_overlaps": md5_overlaps,
        "split_stats": stats,
    }


def write_reports(
    splits: dict[str, list[SampleRecord]],
    log: ConversionLog,
    verification: dict[str, Any],
) -> None:
    kept_records = splits["train"] + splits["val"] + splits["test"]
    total_imgs = len(kept_records)
    source_totals = dict(Counter(r.source for r in kept_records))
    source_split_counts = {
        s: dict(Counter(r.source for r in splits[s]))
        for s in ("train", "val", "test")
    }
    iou_summary = {
        src: {
            "count": len(vals),
            "mean_iou": round(float(np.mean(vals)), 5),
            "min_iou": round(float(np.min(vals)), 5),
        }
        for src, vals in log.mask_ious.items()
    }

    report_json = {
        "total_converted_images": total_imgs,
        "split_ratios_actual": {
            s: round(len(splits[s]) / total_imgs, 4) for s in ("train", "val", "test")
        },
        "source_totals": source_totals,
        "source_counts_by_split": source_split_counts,
        "verification": verification,
        "mask_preservation_iou": iou_summary,
        "corrupt_images": log.corrupt_images,
        "duplicate_images": log.duplicate_images,
        "rotated_border_excluded": dict(log.rotated_border_excluded),
        "capped_stem_variants": dict(log.capped_stem_variants),
        "unmatched_files": log.unmatched_files,
        "size_mismatches": log.size_mismatches,
        "excluded_images": log.excluded_images,
        "discarded_annotations": dict(log.discarded_annotations),
        "discarded_annotation_samples": log.discarded_annotation_samples,
        "filtered_noise_contours": dict(log.filtered_noise_contours),
    }
    (OUTPUT_DIR / "conversion_report.json").write_text(
        json.dumps(report_json, indent=2), encoding="utf-8"
    )

    lines = [
        "# Unified YOLOv8 Segmentation Dataset Conversion Report (v2 - Cleaned & Balanced)",
        "",
        "- **Output path**: `datasets/unified_yolo/`",
        "- **Classes**: `0: pothole`, `1: crack`",
        f"- **Total valid images**: `{total_imgs}`",
        f"- **Verification status**: `{'PASSED' if verification['valid'] else 'FAILED'}`",
        "",
        "## 1. Split Distribution (Random Group-Aware 70% / 20% / 10%)",
        "",
        "| Split | Images | Share | Potholes (imgs / polys) | Cracks (imgs / polys) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s in ("train", "val", "test"):
        st = verification["split_stats"][s]
        share = 100.0 * st["images"] / total_imgs
        p_i = st["class_image_counts"].get("pothole", 0)
        p_p = st["class_polygon_counts"].get("pothole", 0)
        c_i = st["class_image_counts"].get("crack", 0)
        c_p = st["class_polygon_counts"].get("crack", 0)
        lines.append(f"| `{s}` | {st['images']} | {share:.2f}% | {p_i} / {p_p} | {c_i} / {c_p} |")

    lines.extend([
        "",
        "## 2. Source Breakdown by Split",
        "",
        "| Split | potholes_coco | keremberke_pothole | Crack-500 | DeepCrack |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for s in ("train", "val", "test"):
        sc = source_split_counts[s]
        lines.append(
            f"| `{s}` | {sc.get('potholes_coco', 0)} | {sc.get('keremberke_pothole', 0)} | "
            f"{sc.get('Crack-500', 0)} | {sc.get('DeepCrack', 0)} |"
        )

    lines.extend([
        "",
        "## 3. Data Leakage & Validation Checks",
        "",
        f"- **Group ID overlaps**: `{verification['group_overlaps']}`",
        f"- **MD5 image hash overlaps**: `{verification['md5_overlaps']}`",
        f"- **Validation errors**: `{len(verification['errors'])}`",
    ])
    for err in verification["errors"]:
        lines.append(f"  - ERROR: {err}")

    lines.extend([
        "",
        "## 4. Mask Preservation & Annotation Statistics",
        "",
    ])
    for src, info in iou_summary.items():
        lines.append(
            f"- **{src}** polygon-vs-binary-mask IoU ({info['count']} images): "
            f"mean = `{info['mean_iou']}`, min = `{info['min_iou']}`"
        )
    for s in ("train", "val", "test"):
        st = verification["split_stats"][s]
        lines.append(
            f"- **{s}** polygons/image: `{st['polygons_per_image']}`, "
            f"vertices/polygon: `{st['vertices_per_polygon']}`"
        )

    lines.extend([
        "",
        "## 5. Quality Filtering & Excluded Items Log",
        "",
        f"- **Corrupt images**: `{len(log.corrupt_images)}`",
        f"- **Roboflow black-border rotated artifacts excluded**: `{dict(log.rotated_border_excluded)}`",
        f"- **Over-represented stem variants/crops capped**: `{dict(log.capped_stem_variants)}`",
        f"- **Exact MD5 duplicate images skipped**: `{len(log.duplicate_images)}`",
        f"- **Unmatched image/mask files**: `{len(log.unmatched_files)}`",
        f"- **Image/mask size mismatches**: `{len(log.size_mismatches)}`",
        f"- **Images excluded (no valid target annotations)**: `{len(log.excluded_images)}`",
        f"- **Discarded annotations**: `{dict(log.discarded_annotations)}`",
        f"- **Filtered sub-4px noise contours from binary masks**: `{dict(log.filtered_noise_contours)}`",
    ])

    (OUTPUT_DIR / "conversion_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    log = ConversionLog()
    seen_md5: dict[str, str] = {}

    print("Collecting and cleaning datasets...")
    pothole_coco_recs = collect_coco_potholes(
        source_name="potholes_coco",
        prefix="pothole",
        root=DATASETS_DIR / "potholes_dataset-coco-segmentation",
        log=log,
        seen_md5=seen_md5,
    )
    print(f"  potholes_coco (clean non-rotated): {len(pothole_coco_recs)} images")

    keremberke_recs = collect_coco_potholes(
        source_name="keremberke_pothole",
        prefix="kb",
        root=DATASETS_DIR / "keremberke_pothole_segmentation",
        log=log,
        seen_md5=seen_md5,
    )
    print(f"  keremberke_pothole: {len(keremberke_recs)} images")

    crack500_recs = collect_crack500(log, seen_md5)
    print(f"  Crack-500: {len(crack500_recs)} valid images")

    deepcrack_recs = collect_deepcrack(log, seen_md5)
    print(f"  DeepCrack: {len(deepcrack_recs)} valid images")

    all_records = pothole_coco_recs + keremberke_recs + crack500_recs + deepcrack_recs
    splits = group_balanced_split(all_records, log=log, seed=RANDOM_SEED)

    print("Writing datasets/unified_yolo/ ...")
    write_yolo_dataset(splits)

    print("Verifying converted dataset...")
    verification = verify_output_dataset(splits)
    write_reports(splits, log, verification)

    # Keep tracked copies in backend/ml/
    ml_dir = Path(__file__).resolve().parent
    shutil.copy2(OUTPUT_DIR / "conversion_report.md", ml_dir / "conversion_report.md")
    shutil.copy2(OUTPUT_DIR / "conversion_report.json", ml_dir / "conversion_report.json")

    total = sum(len(v) for v in splits.values())
    print(f"Done. Valid={verification['valid']}, Total={total}")
    print(f"Split counts: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    if not verification["valid"]:
        raise SystemExit(f"Verification failed: {verification['errors']}")


if __name__ == "__main__":
    main()
