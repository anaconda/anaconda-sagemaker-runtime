#!/usr/bin/env python3
"""
Downloads the requested GGUF via anaconda-ai (ai-catalyst backend).
Writes the local file path to the temp file passed as argv[1].
All logging goes to stderr so stdout is unambiguous.

Usage: python3 download_model.py <path_file>
"""
import os
import sys
from pathlib import Path

# ── required env vars ─────────────────────────────────────────────────────────
MODEL_ID  = os.environ["ANACONDA_MODEL_ID"]
MODEL_DIR = os.environ.get("ANACONDA_MODEL_DIR", "/tmp/anaconda_models")

# ── redirect anaconda-ai model storage to our container-local directory ───────
# Must be set before anaconda_ai is imported — AnacondaAIConfig is constructed
# at first use. Double underscore is pydantic-settings' nested field delimiter.
os.environ["ANACONDA_AI_BACKENDS__AI_CATALYST__MODELS_PATH"] = MODEL_DIR


def main(path_file: str) -> None:
    from anaconda_ai import AnacondaAIClient

    client = AnacondaAIClient(backend="ai-catalyst")

    quant = client.models._find_quantization(MODEL_ID)

    print(
        f"[download] {quant.identifier} ({quant.size_bytes / 1e9:.2f} GB)",
        file=sys.stderr,
    )

    # download() is idempotent — skips if local_path exists and size matches.
    # Raises ModelNotAvailableError (with policy details) if blocked.
    # Raises RuntimeError if not published.
    client.models.download(quant, show_progress=False)

    # Write path to the temp file — entrypoint.sh reads it via cat.
    # Using a file rather than stdout avoids any risk of rich/logging
    # contaminating the captured value.
    Path(path_file).write_text(str(quant.local_path))
    print(f"[download] Written to: {quant.local_path}", file=sys.stderr)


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
