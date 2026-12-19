"""Prebuilt llama.cpp / GGUF discovery and subprocess wrapper (Phase 6)."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GGUF_DIR = PROJECT_ROOT / "model_registry" / "gguf"


def find_llama_cli(search_dir: str | Path | None = None) -> Path | None:
    """Locate a prebuilt ``llama-cli`` binary without invoking any source build."""
    root = Path(search_dir) if search_dir is not None else DEFAULT_GGUF_DIR
    for name in ("llama-cli.exe", "llama-cli", "main.exe"):
        candidate = root / name
        if candidate.is_file():
            return candidate
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path)
    return None


def list_gguf_models(search_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """List ``.gguf`` model files present in ``model_registry/gguf/``."""
    root = Path(search_dir) if search_dir is not None else DEFAULT_GGUF_DIR
    if not root.is_dir():
        return []
    return [
        {"name": p.name, "path": str(p), "size_bytes": p.stat().st_size}
        for p in sorted(root.glob("*.gguf"))
    ]


def run_llama_cpp_inference(
    model_path: str | Path,
    prompt: str,
    *,
    n_predict: int = 24,
    threads: int = 8,
    binary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a prebuilt ``llama-cli`` binary on a local ``.gguf`` file."""
    binary = Path(binary_path) if binary_path is not None else find_llama_cli()
    if binary is None or not binary.is_file():
        return {
            "available": False,
            "error": "No prebuilt llama-cli binary found in model_registry/gguf/ or PATH.",
        }
    model = Path(model_path)
    if not model.is_file():
        return {"available": False, "error": f"GGUF model not found: {model}"}

    cmd = [
        str(binary),
        "-m",
        str(model),
        "-p",
        prompt,
        "-n",
        str(n_predict),
        "-t",
        str(threads),
        "--no-display-prompt",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return {
            "available": False,
            "returncode": proc.returncode,
            "error": proc.stderr.strip() or "llama-cli failed",
        }
    return {
        "available": True,
        "binary": str(binary),
        "model": str(model),
        "elapsed_s": round(elapsed_s, 4),
        "output": proc.stdout.strip(),
    }


__all__ = [
    "DEFAULT_GGUF_DIR",
    "find_llama_cli",
    "list_gguf_models",
    "run_llama_cpp_inference",
]
