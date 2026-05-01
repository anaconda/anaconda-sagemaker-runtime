FROM --platform=linux/amd64 ghcr.io/ggml-org/llama.cpp:server-cuda-b8943
#
# To update the base image:
#   1. Check https://github.com/orgs/ggml-org/packages/container/package/llama.cpp
#      for the latest server-cuda-b{N} tag
#   2. Pull and verify locally before updating this line
#   3. For maximum reproducibility use digest pinning:
#      FROM ghcr.io/ggml-org/llama.cpp:server-cuda-b8943@sha256:<digest>
#
# Current base: CUDA 12.8.1, verified on g4dn/Tesla T4 and g5/A10G


# Setup adapter, to get models into the container
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY adapter/ /opt/adapter/
RUN chmod +x /opt/adapter/entrypoint.sh

# ── llama-server configuration ────────────────────────────────────────────────
# Bind to loopback only — the FastAPI adapter on :8080 is the external face.
# llama-server on :8081 is container-internal only.
ENV LLAMA_ARG_HOST=127.0.0.1
ENV LLAMA_ARG_PORT=8081
ENV LLAMA_ARG_N_GPU_LAYERS=999
ENV LLAMA_ARG_CONT_BATCHING=1
ENV LLAMA_ARG_FLASH_ATTN=1
ENV LLAMA_ARG_CTX_SIZE=8192
# Number of parallel sequences llama-server will accept.
# The httpx connection pool in app.py is sized relative to this value.
ENV LLAMA_ARG_PARALLEL=4

# ── adapter configuration ─────────────────────────────────────────────────────
ENV ADAPTER_PORT=8080
ENV ANACONDA_MODEL_DIR=/tmp/anaconda_models

# Optional — uncomment or set at deploy time:
# ENV INFERENCE_TIMEOUT_SECONDS=300
# ENV LOG_REQUEST_BODY=0
# ENV HEALTH_TIMEOUT_SECONDS=600

# ── model loading ─────────────────────────────────────────────────────────────
# Two modes (entrypoint.sh auto-detects):
#
#   A. S3 preload — SageMaker downloads a GGUF via ModelDataSource to
#      /opt/ml/model/ before the container starts.  No env vars required.
#
#   B. Catalog download — set ANACONDA_MODEL_ID + ANACONDA_AUTH_API_KEY.
#      The container downloads from the Anaconda AI Catalog at startup.
#
# ANACONDA_MODEL_ID        e.g. "Qwen2.5-7B-Instruct/Q4_K_M"  (mode B only)
# ANACONDA_AUTH_API_KEY    Anaconda API key                     (mode B only)
# ANACONDA_AUTH_DOMAIN     defaults to anaconda.com             (mode B only)

EXPOSE 8080
ENTRYPOINT ["/opt/adapter/entrypoint.sh"]
