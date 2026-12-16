"""Inspect raw dataset structures, mask pixel distributions, COCO schema, and leakage groups."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def inspect_coco(coco_root: Path) -> None:
    print(f"\n=== Inspecting Potholes COCO: {coco_root} ===")
    for split in ("train", "valid", "test"):
        split_dir = coco_root / split
        ann_path = split_dir / "_annotations.coco.json"
        if not ann_path.exists():
            print(f"  [{split}] MISSING _annotations.coco.json")
            continue

        data = json.loads(ann_path.read_text(encoding="utf-8"))
        images = data.get("images", [])
        annotations = data.get("annotations", [])
        categories = data.get("categories", [])

        img_ids_with_ann = {a["image_id"] for a in annotations}
        seg_types = Counter()
        poly_lens = []
        iscrowd_counts = Counter()
        cat_counts = Counter()
        empty_seg = 0

        for ann in annotations:
            cat_counts[ann["category_id"]] += 1
            iscrowd_counts[ann.get("iscrowd", 0)] += 1
            seg = ann.get("segmentation")
            if isinstance(seg, list):
                if len(seg) == 0:
                    empty_seg += 1
                else:
                    seg_types["polygon_list"] += 1
                    for poly in seg:
                        poly_lens.append(len(poly))
            elif isinstance(seg, dict):
                seg_types["rle_dict"] += 1
            else:
                seg_types[f"other:{type(seg).__name__}"] += 1

        # Group by base stem before .rf.
        base_stems = Counter()
        missing_files = 0
        for img in images:
            fname = img["file_name"]
            if not (split_dir / fname).exists():
                missing_files += 1
            stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", Path(fname).stem)
            base_stems[stem] += 1

        print(f"  [{split}] categories={categories}")
        print(
            f"    images={len(images)}, unique_base_stems={len(base_stems)}, "
            f"missing_files={missing_files}"
        )
        print(
            f"    annotations={len(annotations)}, imgs_with_ann={len(img_ids_with_ann)}, "
            f"imgs_without_ann={len(images) - len(img_ids_with_ann)}"
        )
        print(
            f"    seg_types={dict(seg_types)}, empty_seg={empty_seg}, "
            f"iscrowd={dict(iscrowd_counts)}, cat_counts={dict(cat_counts)}"
        )
        if poly_lens:
            print(f"    poly coord counts: min={min(poly_lens)}, max={max(poly_lens)}")
        top_dups = base_stems.most_common(5)
        print(f"    top repeated stems: {top_dups}")


def inspect_mask_dataset(name: str, pairs: list[tuple[str, Path, Path]]) -> None:
    print(f"\n=== Inspecting Mask Dataset: {name} ===")
    split_counts = Counter()
    mask_channels = Counter()
    mask_unique_samples = set()
    zero_mask_files = []
    size_mismatches = []
    corrupt_files = []
    stem_groups = Counter()

    for split, img_path, mask_path in pairs:
        split_counts[split] += 1
        # Check common prefix patterns (e.g. Crack-500 patch ids)
        stem = img_path.stem
        base = re.sub(r"(_\d+_\d+|_\d+)$", "", stem)
        stem_groups[base] += 1

        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if img is None or mask is None:
            corrupt_files.append((split, img_path.name, mask_path.name))
            continue
        if img.shape[:2] != mask.shape[:2]:
            size_mismatches.append((split, img_path.name, img.shape[:2], mask.shape[:2]))

        ch = 1 if mask.ndim == 2 else mask.shape[2]
        mask_channels[ch] += 1
        gray = mask if mask.ndim == 2 else cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        vals = np.unique(gray)
        if len(vals) <= 6:
            mask_unique_samples.add(tuple(int(v) for v in vals))
        else:
            mask_unique_samples.add(("continuous", int(vals.min()), int(vals.max())))
        if int(gray.max()) == 0:
            zero_mask_files.append((split, img_path.name))

    print(f"  split_counts={dict(split_counts)}, total={len(pairs)}")
    print(f"  unique_stem_groups={len(stem_groups)}, top_groups={stem_groups.most_common(5)}")
    print(f"  mask_channels={dict(mask_channels)}")
    print(f"  sample_unique_pixel_values={list(mask_unique_samples)[:10]}")
    print(f"  zero_masks={len(zero_mask_files)} (sample: {zero_mask_files[:5]})")
    print(f"  size_mismatches={len(size_mismatches)} (sample: {size_mismatches[:5]})")
    print(f"  corrupt_files={len(corrupt_files)} (sample: {corrupt_files[:5]})")


def main() -> None:
    # 1. Potholes COCO
    coco_root = DATASETS_DIR / "potholes_dataset-coco-segmentation"
    if coco_root.exists():
        inspect_coco(coco_root)

    # 2. Crack-500
    crack500_root = DATASETS_DIR / "Crack-500"
    if crack500_root.exists():
        c500_pairs: list[tuple[str, Path, Path]] = []
        unmatched = []
        for split in ("train", "val", "test"):
            img_dir = crack500_root / split / "images"
            mask_dir = crack500_root / split / "masks"
            mask_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}
            for img_p in sorted(img_dir.iterdir()):
                if not img_p.is_file():
                    continue
                m = mask_by_stem.get(img_p.stem)
                if m is None:
                    unmatched.append((split, img_p.name))
                else:
                    c500_pairs.append((split, img_p, m))
        print(f"\n[Crack-500] unmatched_images={len(unmatched)}")
        inspect_mask_dataset("Crack-500", c500_pairs)

    # 3. DeepCrack
    deepcrack_root = DATASETS_DIR / "DeepCrack"
    if deepcrack_root.exists():
        dc_pairs: list[tuple[str, Path, Path]] = []
        unmatched = []
        for split, img_sub, lab_sub in (
            ("train", "train_img", "train_lab"),
            ("test", "test_img", "test_lab"),
        ):
            img_dir = deepcrack_root / img_sub
            lab_dir = deepcrack_root / lab_sub
            lab_by_stem = {p.stem: p for p in lab_dir.iterdir() if p.is_file()}
            for img_p in sorted(img_dir.iterdir()):
                if not img_p.is_file():
                    continue
                m = lab_by_stem.get(img_p.stem)
                if m is None:
                    unmatched.append((split, img_p.name))
                else:
                    dc_pairs.append((split, img_p, m))
        print(f"\n[DeepCrack] unmatched_images={len(unmatched)}")
        inspect_mask_dataset("DeepCrack", dc_pairs)


if __name__ == "__main__":
    main()

