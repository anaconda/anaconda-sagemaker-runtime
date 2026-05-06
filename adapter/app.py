"""
SageMaker-compatible FastAPI adapter for Anaconda llama.cpp runtime.

Endpoints:
  GET  /ping         → 503 during model download/startup, 200 once ready
  POST /invocations  → proxy to llama-server with streaming support
                       routes to /v1/chat/completions (messages) or
                       /v1/completions (prompt) based on body shape
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# ── configuration ─────────────────────────────────────────────────────────────
LLAMA_PORT     = int(os.environ.get("LLAMA_ARG_PORT",            "8081"))
LLAMA_HOST     = os.environ.get("LLAMA_ARG_HOST",                "127.0.0.1")
LLAMA_BASE     = f"http://{LLAMA_HOST}:{LLAMA_PORT}"
LLAMA_PARALLEL = int(os.environ.get("LLAMA_ARG_PARALLEL",        "4"))
TIMEOUT_S      = int(os.environ.get("INFERENCE_TIMEOUT_SECONDS", "300"))
READY_FLAG     = Path("/tmp/llama_ready")
ERROR_FILE     = Path("/tmp/model_error.json")
LOG_BODY       = os.environ.get("LOG_REQUEST_BODY", "0").lower() in {
    "1", "true", "yes", "on",
}

# ── hop-by-hop headers to strip before forwarding ────────────────────────────
_HOP_BY_HOP = frozenset({
    "host", "connection", "transfer-encoding",
    "te", "trailer", "upgrade", "keep-alive",
    "content-length", "content-type",
})


# ── lifespan: shared async HTTP client ────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Connection pool sized relative to llama-server's parallel slot count.
    # max_connections = 2x parallel gives headroom for health checks and
    # in-flight requests simultaneously without exhausting the pool.
    app.state.http = httpx.AsyncClient(
        base_url=LLAMA_BASE,
        timeout=httpx.Timeout(TIMEOUT_S, connect=5.0),
        limits=httpx.Limits(
            max_connections=LLAMA_PARALLEL * 2,
            max_keepalive_connections=LLAMA_PARALLEL,
        ),
    )
    yield
    await app.state.http.aclose()


app = FastAPI(lifespan=lifespan)


# ── /ping ─────────────────────────────────────────────────────────────────────
@app.get("/ping")
async def ping(request: Request) -> Response:
    """
    Returns 503 while the model is downloading or llama-server is starting.
    Returns 200 once the ready flag exists AND llama-server /health is 200.

    If the model failed to load (blocked, not found, etc.), returns 503 with
    a JSON body explaining why — visible in CloudWatch via SageMaker logs.
    """
    if ERROR_FILE.exists():
        return JSONResponse(
            json.loads(ERROR_FILE.read_text()), status_code=503,
        )
    if not READY_FLAG.exists():
        return Response(status_code=503)
    try:
        r = await request.app.state.http.get("/health", timeout=2.0)
        if r.status_code == 200:
            return Response(status_code=200)
    except Exception:
        pass
    return Response(status_code=503)


# ── /invocations ──────────────────────────────────────────────────────────────
@app.post("/invocations")
async def invocations(request: Request) -> Response:
    """
    Proxies inference requests to llama-server.

    Routes based on body shape:
      - {"messages": [...], ...}  →  /v1/chat/completions
      - {"prompt": "...", ...}    →  /v1/completions

    Supports streaming (stream: true in body) via SSE pass-through.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if ERROR_FILE.exists():
        return JSONResponse(
            json.loads(ERROR_FILE.read_text()), status_code=503,
        )

    if LOG_BODY:
        print(
            f"[adapter] request body={json.dumps(body, sort_keys=True)}",
            flush=True,
        )

    # Route to the appropriate OpenAI-compatible endpoint
    if "messages" in body:
        upstream_path = "/v1/chat/completions"
    elif "prompt" in body:
        upstream_path = "/v1/completions"
    else:
        raise HTTPException(
            status_code=400,
            detail="Body must contain 'messages' (chat) or 'prompt' (completion)",
        )

    forward_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP
    }

    if body.get("stream", False):
        return await _stream_response(request, upstream_path, body, forward_headers)
    else:
        return await _buffered_response(request, upstream_path, body, forward_headers)


# ── proxy helpers ─────────────────────────────────────────────────────────────
async def _buffered_response(
    request: Request,
    path: str,
    body: dict,
    headers: dict,
) -> Response:
    try:
        r = await request.app.state.http.post(path, json=body, headers=headers)
    except httpx.TimeoutException:
        return JSONResponse({"error": "inference timeout"}, status_code=504)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    return Response(
        content=r.content,
        status_code=r.status_code,
        media_type=r.headers.get("content-type", "application/json"),
    )


async def _stream_response(
    request: Request,
    path: str,
    body: dict,
    headers: dict,
) -> StreamingResponse:
    """
    Streams SSE chunks from llama-server to the client as they arrive.
    httpx async streaming means no buffering — each chunk is forwarded immediately.
    """
    async def chunk_generator() -> AsyncGenerator[bytes, None]:
        try:
            async with request.app.state.http.stream(
                "POST", path, json=body, headers=headers
            ) as response:
                async for chunk in response.aiter_bytes(chunk_size=None):
                    yield chunk
        except httpx.TimeoutException:
            yield b'data: {"error":"inference timeout"}\n\n'
        except Exception as e:
            yield f'data: {{"error":"{e}"}}\n\n'.encode()

    return StreamingResponse(
        chunk_generator(),
        status_code=200,
        media_type="text/event-stream",
    )
