#!/bin/bash
# entrypoint.sh — orchestrates startup sequence for Anaconda llama-server on SageMaker
#
# Startup order (critical for SageMaker health check behaviour):
#   1. FastAPI adapter starts immediately → /ping returns 503
#   2. Model downloads in background via anaconda-ai
#   3. llama-server starts once model is on disk
#   4. Ready flag is written once llama-server passes /health
#   5. /ping returns 200 — SageMaker marks endpoint InService
#
# SageMaker requirement: set ContainerStartupHealthCheckTimeoutInSeconds=3600
# in your EndpointConfig, as large model downloads exceed the 60s default.

set -euo pipefail

ADAPTER_PORT=${ADAPTER_PORT:-8080}
LLAMA_PORT=${LLAMA_ARG_PORT:-8081}
MODEL_DIR=${ANACONDA_MODEL_DIR:-/tmp/anaconda_models}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT_SECONDS:-600}
READY_FLAG=/tmp/llama_ready
GGUF_PATH_FILE=$(mktemp)

# ── 1. Start the FastAPI adapter immediately ───────────────────────────────────
# Returns 503 from /ping until READY_FLAG is written.
# SageMaker retries /ping continuously up to ContainerStartupHealthCheckTimeoutInSeconds.
echo "[entrypoint] Starting adapter on :${ADAPTER_PORT}"
uvicorn adapter.app:app \
    --app-dir /opt/adapter \
    --host 0.0.0.0 \
    --port "${ADAPTER_PORT}" \
    --log-level info &
ADAPTER_PID=$!

# ── 2. Download model via anaconda-ai (ai-catalyst backend) ───────────────────
echo "[entrypoint] Downloading model: ${ANACONDA_MODEL_ID:?ANACONDA_MODEL_ID is required}"

python3 /opt/adapter/download_model.py "${GGUF_PATH_FILE}" || {
    echo "[entrypoint] Model download failed — adapter will keep returning 503" >&2
    rm -f "${GGUF_PATH_FILE}"
    wait "${ADAPTER_PID}"
    exit 1
}

GGUF_PATH=$(cat "${GGUF_PATH_FILE}")
rm -f "${GGUF_PATH_FILE}"

if [ -z "${GGUF_PATH}" ]; then
    echo "[entrypoint] Download script produced no output" >&2
    wait "${ADAPTER_PID}"
    exit 1
fi

echo "[entrypoint] Model ready at: ${GGUF_PATH}"

# ── 3. Start llama-server ─────────────────────────────────────────────────────
# All configuration is via LLAMA_ARG_* env vars set in the Dockerfile.
# LLAMA_ARG_MODEL is the only runtime-determined value.
export LLAMA_ARG_MODEL="${GGUF_PATH}"
echo "[entrypoint] Starting llama-server"
/app/llama-server &
LLAMA_PID=$!

# ── 4. Wait for llama-server to become healthy ────────────────────────────────
echo "[entrypoint] Waiting for llama-server health check..."
WAITED=0
until curl -fsS "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
        echo "[entrypoint] llama-server exited before becoming healthy" >&2
        wait "${LLAMA_PID}" || true
        exit 1
    fi
    if (( WAITED >= HEALTH_TIMEOUT )); then
        echo "[entrypoint] llama-server did not become healthy within ${HEALTH_TIMEOUT}s" >&2
        kill "${LLAMA_PID}" 2>/dev/null || true
        exit 1
    fi
    sleep 3
    WAITED=$(( WAITED + 3 ))
done

# ── 5. Signal adapter that llama-server is ready ──────────────────────────────
# /ping will now return 200, unblocking SageMaker's health check.
touch "${READY_FLAG}"
echo "[entrypoint] llama-server healthy after ${WAITED}s — endpoint ready"

# Keep container alive while adapter runs
wait "${ADAPTER_PID}"
