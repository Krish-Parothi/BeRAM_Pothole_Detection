# Unified YOLOv8 Segmentation Dataset Conversion Report

- **Output path**: `datasets/unified_yolo/`
- **Classes**: `0: pothole`, `1: crack`
- **Total valid images**: `6354`
- **Verification status**: `PASSED`

## 1. Split Distribution (Group-Aware 70% / 20% / 10%)

| Split | Images | Share | Potholes (imgs / polys) | Cracks (imgs / polys) |
| --- | ---: | ---: | ---: | ---: |
| `train` | 4447 | 69.99% | 1718 / 4528 | 2729 / 6795 |
| `val` | 1271 | 20.00% | 491 / 1252 | 780 / 1722 |
| `test` | 636 | 10.01% | 245 / 459 | 391 / 855 |

## 2. Source Breakdown by Split

| Split | potholes_coco | Crack-500 | DeepCrack |
| --- | ---: | ---: | ---: |
| `train` | 1718 | 2353 | 376 |
| `val` | 491 | 673 | 107 |
| `test` | 245 | 337 | 54 |

## 3. Data Leakage & Validation Checks

- **Group ID overlaps**: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **MD5 image hash overlaps**: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`
- **Validation errors**: `0`

## 4. Mask Preservation & Annotation Statistics

- **Crack-500** polygon-vs-binary-mask IoU (3363 images): mean = `0.99986`, min = `0.97849`
- **DeepCrack** polygon-vs-binary-mask IoU (537 images): mean = `0.99995`, min = `0.99463`
- **train** polygons/image: `{'min': 1, 'mean': 2.55, 'max': 41}`, vertices/polygon: `{'min': 4, 'mean': 128.97, 'max': 2789}`
- **val** polygons/image: `{'min': 1, 'mean': 2.34, 'max': 44}`, vertices/polygon: `{'min': 4, 'mean': 127.19, 'max': 1244}`
- **test** polygons/image: `{'min': 1, 'mean': 2.07, 'max': 19}`, vertices/polygon: `{'min': 4, 'mean': 145.81, 'max': 1572}`

## 5. Invalid, Excluded & Filtered Items Log

- **Corrupt images**: `0`
- **Exact MD5 duplicate images skipped**: `135`
- **Unmatched image/mask files**: `0`
- **Image/mask size mismatches**: `0`
- **Images excluded (no valid target annotations)**: `49`
- **Discarded annotations**: `{'potholes_coco:non_target_category:object': 82}`
- **Filtered sub-2px noise contours from binary masks**: `{'Crack-500': 1166, 'DeepCrack': 38}`

### Excluded Images (sample / full if <= 60)
- `potholes_coco` `train/images41_jpg.rf.d53775bc135b59ffc2ba5bc77d7d98bd.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images12_jpg.rf.dfa97ee25b3cea3c2500c1c504cb56dc.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-9_jpg.rf.e400db992ec527144e16a129a18fab41.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images302_jpg.rf.e517f2a194d341a0df7085382e6f42bc.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-99_jpg.rf.e6a0fc1e22551819a344117e4a1b3db9.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images137_jpg.rf.eaa5d028e9ba153887afbf3c9069f05f.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-9_jpg.rf.effde708c5876d0937b75e6a1785172f.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images302_jpg.rf.f202a6ba9f63205e20cef25ab2cce097.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-41_jpg.rf.f834d3929b8dc2b9b972b864af3c4b09.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-26_jpg.rf.89271d9711618c2813e9931205bb8810.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-11_jpg.rf.8eb56606648c5e94d90ce44f7bd793e9.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-28_jpg.rf.902b121071e1ee86c5ddb8fcd9ffa9cf.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-29_jpg.rf.974d349840a3c0363ee625a51c7fd3ad.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images12_jpg.rf.024a0f0d96009367e4b502e76a35ad48.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-29_jpg.rf.08c88c49941e4625e270235180496616.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-10_jpg.rf.63cf2172f504097c1e1ca670830a84ea.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images69_jpg.rf.6affef1583fa0d0a64013a536ccbcedb.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-8_jpg.rf.6db2be963e5498a08056aa880793a95a.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-7_jpg.rf.7133520829c7f365729265cb01c198b8.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-2_jpg.rf.7b59ca8d5f97753c2cf6792958a19d7f.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-29_jpg.rf.a8feb0a93457675cb71250f6b8e9a4f9.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-1_jpg.rf.ab0e713e846a2273adfc16fcae59c789.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-7_jpg.rf.bab55c29c8043e7dd693360c2420593b.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images12_jpg.rf.09dc5e47d4d37f2b332cd362583da807.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/images159_jpg.rf.0f3ca67921b9bc516750828afa2e37a1.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-9_jpg.rf.14397fcff7ac5a33974c2a70971ee83f.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-34_jpg.rf.210297e5a766f59a83c70f51a3e60ac6.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-10_jpg.rf.2b65278c72037e1a6d86991c09027c86.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/image21_jpeg_jpg.rf.fab34db97cf27dcfba59f143db8c0170.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/img_1823_jpg.rf.33c7d8b6580c9a0c9fe15ad3b0306e11.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-101_jpg.rf.36a7a85c8240514c68def6af6ed92c92.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-7_jpg.rf.398079ff48ee70998efb3e2108b7f33d.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-29_jpg.rf.3f9a0d1a535f93184e5e95820317f598.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-41_jpg.rf.44dd63aa93b8026855e72ce43c29559d.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-99_jpg.rf.491399f1c890054c93897a5f13b0f683.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/youtube-98_jpg.rf.4ae4654f9dec4e32cb6bdaa434197da8.jpg` — no_valid_pothole_annotations
- `potholes_coco` `train/img_1745_jpg.rf.4fa355cfe9bc1cdbadb6ab970e773ff7.jpg` — no_valid_pothole_annotations
- `potholes_coco` `valid/youtube-9_jpg.rf.8d0c0e38ffcbe7eaadd1871305d356fd.jpg` — no_valid_pothole_annotations
- `potholes_coco` `valid/youtube-41_jpg.rf.9fb77e5f28614d04c3c0fbd23fe4770e.jpg` — no_valid_pothole_annotations
- `potholes_coco` `valid/youtube-4_jpg.rf.b8abd9e96bb88743acb08c3c71f791cd.jpg` — no_valid_pothole_annotations
- `potholes_coco` `valid/youtube-6_jpg.rf.c1039e4b64dfddc9e3a39a99ae03d227.jpg` — no_valid_pothole_annotations
- `potholes_coco` `valid/youtube-29_jpg.rf.ddb56f47d45380e0c34ead81769df3cc.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/img_1823_jpg.rf.20a9e19cd396628aaf12c5ae6ce36ce9.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/youtube-0_jpg.rf.45a79d8e3d354b87c40a588d46b26efc.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/youtube-3_jpg.rf.78c1dde11a1d3252c83c9dba8b90af76.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/img_1745_jpg.rf.79e7c58332df6585b58c34bd0b1859a7.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/images276_jpg.rf.883cd89284bb102483b3432f4e6de3c8.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/images41_jpg.rf.bc6f9b53b1e4aa01c187843040decf30.jpg` — no_valid_pothole_annotations
- `potholes_coco` `test/youtube-3_jpg.rf.d92a8398c8090253e4ba9e14ca9c4b8b.jpg` — no_valid_pothole_annotations

### Duplicate Images Skipped (sample up to 20)
- `potholes_coco` `train/images74_jpg.rf.d9a8f57cf3ced96a797ee2dc7f99ebe2.jpg` (duplicate of `potholes_coco/train/images74_jpg.rf.d3c93930ee199d274794b9e2aaee1f0f.jpg`)
- `potholes_coco` `train/img_1841_jpg.rf.e49770c2238a3be5aa3747b22c6fa904.jpg` (duplicate of `potholes_coco/train/img_1841_jpg.rf.dad5608c86e870e787f1735ca26aa82c.jpg`)
- `potholes_coco` `train/img_1868_jpg.rf.e8ebe56d91da6fa8fd90568ea9ab2c53.jpg` (duplicate of `potholes_coco/train/img_1868_jpg.rf.daa3b9c685179640a52612089f66654c.jpg`)
- `potholes_coco` `train/images78_jpg.rf.f124a4cd98953acc9156fb63fbacf0cc.jpg` (duplicate of `potholes_coco/train/images78_jpg.rf.ed8f73772fe5360df75568e1113fa0f2.jpg`)
- `potholes_coco` `train/img_1882_jpg.rf.f75891ac3aca5c0fe7ea2fd3e7474dd0.jpg` (duplicate of `potholes_coco/train/img_1882_jpg.rf.e55521a4cd1178cd4d376cfad79348ce.jpg`)
- `potholes_coco` `train/img_1209_jpg.rf.8a75bca8be0299004a890b2a40b492c8.jpg` (duplicate of `potholes_coco/train/img_1209_jpg.rf.e07356997a940634c8defa80139e6ea5.jpg`)
- `potholes_coco` `train/img_1868_jpg.rf.8c055af77dbacf90619049e39ae8c3a0.jpg` (duplicate of `potholes_coco/train/img_1868_jpg.rf.e7d5cf961f6f83c58517da514f7080d9.jpg`)
- `potholes_coco` `train/img_1873_jpg.rf.925f66cc2183cd28dcee7b35e6582039.jpg` (duplicate of `potholes_coco/train/img_1873_jpg.rf.e93b1ca8b68cbd78f253da9443a09c28.jpg`)
- `potholes_coco` `train/large-pit-potholes-road-car-114065025_jpg.rf.928b9f0e125fe6861574adb76d482ab6.jpg` (duplicate of `potholes_coco/train/large-pit-potholes-road-car-114065025_jpg.rf.da6cfda2228a00ebbbba26b2329aa64f.jpg`)
- `potholes_coco` `train/images78_jpg.rf.9b3fd9da1a1894d07ac24325086d9a7b.jpg` (duplicate of `potholes_coco/train/images78_jpg.rf.e68626f3842348ff98a5c18bc1861fc5.jpg`)
- `potholes_coco` `train/img_1832_jpg.rf.9df0f02bea8a7f4358004e0c93f00669.jpg` (duplicate of `potholes_coco/train/img_1832_jpg.rf.88b864ffbb5fc17605600c9044245e70.jpg`)
- `potholes_coco` `train/large-pit-potholes-road-car-114065025_jpg.rf.a00cc750194c6a2df903cd4a038dcadf.jpg` (duplicate of `potholes_coco/train/large-pit-potholes-road-car-114065025_jpg.rf.99a0ca1af609802bea5adbe384b4ba72.jpg`)
- `potholes_coco` `train/Kailua_pothole_jpg.rf.a0ac5009d95e4ef4436229edca6e1ba0.jpg` (duplicate of `potholes_coco/train/Kailua_pothole_jpg.rf.851d7b9125e12f602e9eb0f7227f85b5.jpg`)
- `potholes_coco` `train/img_1805_jpg.rf.a38ccf823b0c57380217bf352fa43c29.jpg` (duplicate of `potholes_coco/train/img_1805_jpg.rf.ddae3e7e52f2084ab8d75b149e2c3df7.jpg`)
- `potholes_coco` `train/youtube-43_jpg.rf.0321bab94eda62d7e8c96eb94fbc32dc.jpg` (duplicate of `potholes_coco/train/youtube-43_jpg.rf.84faae02049033c9d94c2bd7ea95b0c0.jpg`)
- `potholes_coco` `train/img_1805_jpg.rf.0335876097449cc8e79f101832103c4d.jpg` (duplicate of `potholes_coco/train/img_1805_jpg.rf.f5e5b5c481a1a7ae8cd213454e8cbce7.jpg`)
- `potholes_coco` `train/mumbai-pothole-pti-1533105526_jpg.rf.03d391d5769526521dee84bea2d094ca.jpg` (duplicate of `potholes_coco/train/mumbai-pothole-pti-1533105526_jpg.rf.91d264f29a80ad46338cedb721042fd1.jpg`)
- `potholes_coco` `train/img_1823_jpg.rf.0445b28f721f1967eeab471a0b07978e.jpg` (duplicate of `potholes_coco/train/img_1823_jpg.rf.943d5d973deb5504e5b48a8aabe381a8.jpg`)
- `potholes_coco` `train/img_1833_jpg.rf.5bdd8b25285c9145f051db8bec295586.jpg` (duplicate of `potholes_coco/train/img_1833_jpg.rf.9d301ad05d10504510cb83732270031e.jpg`)
- `potholes_coco` `train/mumbai-pothole-pti-1533105526_jpg.rf.64c15c6693ad73bb93171e37eee621f6.jpg` (duplicate of `potholes_coco/train/mumbai-pothole-pti-1533105526_jpg.rf.91d264f29a80ad46338cedb721042fd1.jpg`)
