# Stage 1: Build React + TypeScript frontend
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + YOLOv8s-seg CPU runtime (Hugging Face Spaces port 7860)
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BERAM_LIVE_IMGSZ=416 \
    BERAM_STATIC_IMGSZ=640 \
    OMP_NUM_THREADS=2 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY backend/app ./backend/app
COPY backend/weights ./backend/weights
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN mkdir -p /app/backend/data/captures /tmp/Ultralytics \
    && chmod -R 777 /app/backend/data /tmp/Ultralytics

WORKDIR /app/backend
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
