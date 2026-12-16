#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_USER="${SUDO_USER:-$USER}"
APP_HOME="$(eval echo "~${APP_USER}")"

echo "=== [1/6] Installing system packages ==="
sudo apt-get update -y
sudo apt-get install -y \
  git curl ca-certificates gnupg \
  libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
  debian-keyring debian-archive-keyring apt-transport-https

echo "=== [2/6] Installing Node.js 22 & building React frontend ==="
if ! command -v node >/dev/null 2>&1; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
  sudo apt-get install -y nodejs
fi
cd "${REPO_DIR}/frontend"
npm ci
npm run build

echo "=== [3/6] Installing uv & Python 3.12 backend (CPU PyTorch) ==="
export PATH="${APP_HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

cd "${REPO_DIR}"
uv venv backend/.venv --python 3.12 --clear
uv pip install --python backend/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  torch torchvision
grep -vE '^(torch|torchvision)' requirements.txt > /tmp/req_nocuda.txt
uv pip install --python backend/.venv/bin/python -r /tmp/req_nocuda.txt
rm -f /tmp/req_nocuda.txt

mkdir -p "${REPO_DIR}/backend/data/captures"
sudo chown -R "${APP_USER}:${APP_USER}" "${REPO_DIR}"

echo "=== [4/6] Creating systemd service (beram.service) ==="
sudo tee /etc/systemd/system/beram.service >/dev/null <<EOF
[Unit]
Description=BeRAM RoadAI FastAPI Server
After=network.target

[Service]
Type=simple
User=${APP_USER}
WorkingDirectory=${REPO_DIR}/backend
Environment=BERAM_LIVE_IMGSZ=416
Environment=BERAM_STATIC_IMGSZ=640
Environment=OMP_NUM_THREADS=2
Environment=YOLO_CONFIG_DIR=/tmp/Ultralytics
ExecStart=${REPO_DIR}/backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable beram
sudo systemctl restart beram

echo "=== [5/6] Installing Caddy for automatic free HTTPS ==="
if ! command -v caddy >/dev/null 2>&1; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
    | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
    | sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y caddy
fi

PUBLIC_IP="$(curl -s --max-time 5 http://checkip.amazonaws.com || true)"
if [ -z "${PUBLIC_IP}" ]; then
  echo "ERROR: Could not detect EC2 public IP. Check internet/outbound access."
  exit 1
fi
DOMAIN="${PUBLIC_IP}.sslip.io"

sudo tee /etc/caddy/Caddyfile >/dev/null <<EOF
${DOMAIN} {
    reverse_proxy 127.0.0.1:8000
}
EOF

sudo systemctl enable caddy
sudo systemctl restart caddy

echo "=== [6/6] Verifying local backend health ==="
for i in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null; then
    break
  fi
  sleep 2
done
curl -fsS http://127.0.0.1:8000/api/health
echo ""
echo "================================================================"
echo "DEPLOYMENT COMPLETE!"
echo "Open on Laptop & Phone (HTTPS): https://${DOMAIN}"
echo "Live Camera Scanner:            https://${DOMAIN}/scan"
echo "API Predict Endpoint:           https://${DOMAIN}/predict"
echo "================================================================"

