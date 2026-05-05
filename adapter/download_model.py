#!/usr/bin/env python3
"""
Downloads the requested GGUF via anaconda-ai (ai-catalyst backend).
Writes the local file path to the temp file passed as argv[1].
All logging goes to stderr so stdout is unambiguous.

Usage: python3 download_model.py <path_file>
"""
import os
import sys
import threading
import time
from pathlib import Path

MODEL_ID  = os.environ["ANACONDA_MODEL_ID"]
MODEL_DIR = os.environ.get("ANACONDA_MODEL_DIR", "/tmp/anaconda_models")

os.environ["ANACONDA_AI_BACKENDS__AI_CATALYST__MODELS_PATH"] = MODEL_DIR

_MILESTONES = (25, 50, 75, 100)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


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
    except Exception as e:
        print(f"[download] ERROR: {e}", file=sys.stderr)
        sys.exit(1)
