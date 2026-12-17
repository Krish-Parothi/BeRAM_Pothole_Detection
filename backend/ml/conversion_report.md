# Unified YOLOv8 Segmentation Dataset Conversion Report (v2 - Cleaned & Balanced)

- **Output path**: `datasets/unified_yolo/`
- **Classes**: `0: pothole`, `1: crack`
- **Total valid images**: `2515`
- **Verification status**: `PASSED`

## 1. Split Distribution (Random Group-Aware 70% / 20% / 10%)

| Split | Images | Share | Potholes (imgs / polys) | Cracks (imgs / polys) |
| --- | ---: | ---: | ---: | ---: |
| `train` | 1871 | 74.39% | 553 / 1224 | 1318 / 2733 |
| `val` | 440 | 17.50% | 67 / 115 | 373 / 890 |
| `test` | 204 | 8.11% | 34 / 51 | 170 / 322 |

## 2. Source Breakdown by Split

| Split | potholes_coco | keremberke_pothole | Crack-500 | DeepCrack |
| --- | ---: | ---: | ---: | ---: |
| `train` | 493 | 60 | 916 | 402 |
| `val` | 48 | 19 | 273 | 100 |
| `test` | 24 | 10 | 135 | 35 |

## 3. Data Leakage & Validation Checks

- **Group ID overlaps**: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **MD5 image hash overlaps**: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **Validation errors**: `0`

## 4. Mask Preservation & Annotation Statistics

- **Crack-500** polygon-vs-binary-mask IoU (3363 images): mean = `0.98033`, min = `0.87587`
- **DeepCrack** polygon-vs-binary-mask IoU (537 images): mean = `0.94649`, min = `0.8185`
- **train** polygons/image: `{'min': 1, 'mean': 2.11, 'max': 15}`, vertices/polygon: `{'min': 3, 'mean': 75.44, 'max': 1048}`
- **val** polygons/image: `{'min': 1, 'mean': 2.28, 'max': 35}`, vertices/polygon: `{'min': 3, 'mean': 79.82, 'max': 649}`
- **test** polygons/image: `{'min': 1, 'mean': 1.83, 'max': 16}`, vertices/polygon: `{'min': 3, 'mean': 106.37, 'max': 786}`

## 5. Quality Filtering & Excluded Items Log

- **Corrupt images**: `0`
- **Roboflow black-border rotated artifacts excluded**: `{'potholes_coco': 1623}`
- **Over-represented stem variants/crops capped**: `{'pothole_variants_capped': 394, 'Crack-500_crops_capped': 2039}`
- **Exact MD5 duplicate images skipped**: `53`
- **Unmatched image/mask files**: `0`
- **Image/mask size mismatches**: `0`
- **Images excluded (no valid target annotations)**: `4`
- **Discarded annotations**: `{'potholes_coco:non_target_category:object': 3}`
- **Filtered sub-4px noise contours from binary masks**: `{'Crack-500': 935, 'DeepCrack': 51}`
