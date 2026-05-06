#!/usr/bin/env python3
"""
Downloads the requested GGUF via anaconda-ai (ai-catalyst backend).
Writes the local file path to the temp file passed as argv[1].
All logging goes to stderr so stdout is unambiguous.

Exit codes:
  0 — success
  1 — unexpected error
  2 — model blocked / not available (policy violation)
  3 — model or quantization not found

Usage: python3 download_model.py <path_file>
"""
import json
import os
import sys
import threading
from pathlib import Path

MODEL_ID  = os.environ["ANACONDA_MODEL_ID"]
MODEL_DIR = os.environ.get("ANACONDA_MODEL_DIR", "/tmp/anaconda_models")

os.environ["ANACONDA_AI_BACKENDS__AI_CATALYST__MODELS_PATH"] = MODEL_DIR

_MILESTONES = (25, 50, 75, 100)
_ERROR_FILE = Path("/tmp/model_error.json")


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _write_error(code: str, message: str, detail: str = "") -> None:
    """Write structured error to a well-known path for the adapter to surface."""
    error = {"code": code, "model_id": MODEL_ID, "message": message}
    if detail:
        error["detail"] = detail
    _ERROR_FILE.write_text(json.dumps(error))


def _explain_block(quant) -> str:
    """Return a human-readable reason why a quantization is not allowed."""
    if quant.policy is None:
        return "Access denied (no policy information available)."
    if quant.policy.is_blocked:
        return (
            f"Model '{MODEL_ID}' has been blocked by your organization's "
            "administrator and cannot be deployed."
        )
    if quant.policy.missing_license_acceptance:
        return (
            f"Model '{MODEL_ID}' requires license acceptance. "
            "Accept the license at anaconda.com before deploying."
        )
    if quant.policy.download_status != "downloaded":
        return (
            f"Model '{MODEL_ID}' is not yet available for download "
            f"(status: {quant.policy.download_status})."
        )
    return (
        f"Your account is not in an allowed group for model '{MODEL_ID}'. "
        f"Required groups: {quant.policy.allowed_groups}"
    )


def _watch_progress(path: Path, total_bytes: int, done: threading.Event) -> None:
    reported = set()
    while not done.is_set():
        try:
            current = path.stat().st_size if path.exists() else 0
        except OSError:
            current = 0
        pct = int(current * 100 / total_bytes) if total_bytes > 0 else 0
        for milestone in _MILESTONES:
            if pct >= milestone and milestone not in reported:
                reported.add(milestone)
                _log(f"[download] {milestone}% ({current / 1e9:.2f} / {total_bytes / 1e9:.2f} GB)")
        done.wait(timeout=5)


def main(path_file: str) -> None:
    from anaconda_ai import AnacondaAIClient

    _log(f"[download] Resolving model: {MODEL_ID}")
    client = AnacondaAIClient(backend="ai-catalyst")
    quant = client.models._find_quantization(MODEL_ID)

    # Pre-flight check: fail fast if model is blocked/unavailable
    if not quant.is_allowed:
        reason = _explain_block(quant)
        _log(f"[download] BLOCKED: {reason}")
        _write_error("MODEL_BLOCKED", reason)
        sys.exit(2)

    size_gb = quant.size_bytes / 1e9
    _log(f"[download] Found {quant.identifier} ({size_gb:.2f} GB)")

    if quant.is_downloaded:
        _log(f"[download] Already cached at {quant.local_path}")
    else:
        _log(f"[download] Downloading to {quant.local_path} ...")

        done = threading.Event()
        watcher = threading.Thread(
            target=_watch_progress,
            args=(quant.local_path, quant.size_bytes, done),
            daemon=True,
        )
        watcher.start()

        try:
            client.models.download(quant, show_progress=False)
        finally:
            done.set()
            watcher.join(timeout=2)

        _log(f"[download] Download complete ({size_gb:.2f} GB)")

    Path(path_file).write_text(str(quant.local_path))
    _log(f"[download] Model ready at: {quant.local_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            f"Usage: {sys.argv[0]} <path_file>",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        main(sys.argv[1])
    except SystemExit:
        raise
    except Exception as e:
        try:
            from anaconda_ai.exceptions import ModelNotFound, QuantizedFileNotFound
            from anaconda_ai.clients.ai_catalyst import ModelNotAvailableError

            if isinstance(e, ModelNotAvailableError):
                msg = f"Model '{MODEL_ID}' is not available for download."
                _log(f"[download] BLOCKED: {msg}")
                _write_error("MODEL_BLOCKED", msg, detail=str(e))
                sys.exit(2)
            elif isinstance(e, (ModelNotFound, QuantizedFileNotFound)):
                msg = f"Model '{MODEL_ID}' was not found in the Anaconda AI Catalog."
                _log(f"[download] NOT FOUND: {msg}")
                _write_error("MODEL_NOT_FOUND", msg, detail=str(e))
                sys.exit(3)
        except ImportError:
            pass

        msg = f"Unexpected error downloading model '{MODEL_ID}': {e}"
        _log(f"[download] ERROR: {msg}")
        _write_error("DOWNLOAD_ERROR", msg, detail=str(e))
        sys.exit(1)
