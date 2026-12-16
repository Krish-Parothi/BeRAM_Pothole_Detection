# Training & Evaluation Commands (`YOLOv8s-seg` + CUDA)

## One-time venv activation (inside `backend/`)
```powershell
cd backend
.\.venv\Scripts\activate
```

## 1. Train `YOLOv8s-seg` (60 epochs, CUDA GPU, all augmentations preconfigured)
```powershell
python ml/train.py
```
- Resume if interrupted: `python ml/train.py --resume`
- Export ONNX right after training: `python ml/train.py --export-onnx`
- Lower batch size if VRAM is tight: `python ml/train.py --batch 8`

## 2. Evaluate on Test Set (`10%` split) & Generate Artifacts
Reports per-class Mask `mAP@50` / `mAP@50-95`, measures FPS, creates `val_predictions.jpg`, and writes `training_report.md`:
```powershell
python ml/eval.py
```

## Without Activating the Venv (from repo root)
```powershell
backend\.venv\Scripts\python.exe backend\ml\train.py
backend\.venv\Scripts\python.exe backend\ml\eval.py
```

## Output Files
- Serving weights: `backend/weights/best.pt`
- Submission artifacts (`backend/training_artifacts/`): `best.pt`, `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, `training_report.md`, `test_metrics.json`
