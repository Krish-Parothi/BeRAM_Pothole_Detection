# Unified YOLOv8 Segmentation Dataset Conversion Report (v2 - Cleaned & Balanced)

- **Output path**: `datasets/unified_yolo/`
- **Classes**: `0: pothole`, `1: crack`
- **Total valid images**: `2882`
- **Verification status**: `PASSED`

## 1. Split Distribution (Random Group-Aware 70% / 20% / 10%)

| Split | Images | Share | Potholes (imgs / polys) | Cracks (imgs / polys) |
| --- | ---: | ---: | ---: | ---: |
| `train` | 2103 | 72.97% | 481 / 1068 | 1622 / 3826 |
| `val` | 531 | 18.42% | 67 / 115 | 464 / 1293 |
| `test` | 248 | 8.61% | 34 / 51 | 214 / 488 |

## 2. Source Breakdown by Split

| Split | potholes_coco | keremberke_pothole | Crack-500 | DeepCrack |
| --- | ---: | ---: | ---: | ---: |
| `train` | 421 | 60 | 1220 | 402 |
| `val` | 48 | 19 | 364 | 100 |
| `test` | 24 | 10 | 179 | 35 |

## 3. Data Leakage & Validation Checks

- **Group ID overlaps**: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **MD5 image hash overlaps**: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **Validation errors**: `0`

## 4. Mask Preservation & Annotation Statistics

- **Crack-500** polygon-vs-binary-mask IoU (3363 images): mean = `0.99152`, min = `0.93704`
- **DeepCrack** polygon-vs-binary-mask IoU (537 images): mean = `0.97471`, min = `0.90133`
- **train** polygons/image: `{'min': 1, 'mean': 2.33, 'max': 22}`, vertices/polygon: `{'min': 3, 'mean': 93.0, 'max': 1354}`
- **val** polygons/image: `{'min': 1, 'mean': 2.65, 'max': 44}`, vertices/polygon: `{'min': 3, 'mean': 90.72, 'max': 740}`
- **test** polygons/image: `{'min': 1, 'mean': 2.17, 'max': 26}`, vertices/polygon: `{'min': 3, 'mean': 114.8, 'max': 946}`

## 5. Quality Filtering & Excluded Items Log

- **Corrupt images**: `0`
- **Roboflow black-border rotated artifacts excluded**: `{'potholes_coco': 1623}`
- **Over-represented stem variants/crops capped**: `{'pothole_variants_capped': 466, 'Crack-500_crops_capped': 1600}`
- **Exact MD5 duplicate images skipped**: `53`
- **Unmatched image/mask files**: `0`
- **Image/mask size mismatches**: `0`
- **Images excluded (no valid target annotations)**: `4`
- **Discarded annotations**: `{'potholes_coco:non_target_category:object': 3}`
- **Filtered sub-4px noise contours from binary masks**: `{'Crack-500': 2080, 'DeepCrack': 224}`
