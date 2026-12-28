#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL="${LOCAL_KG_EMBEDDING_MODEL:-intfloat/multilingual-e5-small}"
PORT="${LOCAL_KG_PORT:-8765}"

echo "[LoomLocal] Starting Python engine on http://127.0.0.1:${PORT} (model=${MODEL})"
LOCAL_KG_EMBEDDING_MODEL="$MODEL" .venv/bin/python -m backend.main --host 127.0.0.1 --port "$PORT" &
BACKEND_PID=$!

cleanup() {
  echo "[LoomLocal] Stopping Python engine (PID=${BACKEND_PID})..."
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[LoomLocal] Starting React/Vite UI on http://127.0.0.1:5173"
cd frontend
npm run dev
