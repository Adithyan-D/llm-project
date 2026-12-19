"""Hugging Face cache containment and local model discovery.

All caches for LLM Foundry live inside ``<project_root>/model_registry/hf_cache``
so disk usage is accounted for and nothing leaks into user-global directories.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_REGISTRY = PROJECT_ROOT / "model_registry"
DEFAULT_HF_CACHE_DIR = DEFAULT_MODEL_REGISTRY / "hf_cache"
DEFAULT_ADAPTERS_DIR = DEFAULT_MODEL_REGISTRY / "adapters"
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
)


@dataclass(frozen=True)
class CachedHFModel:
    """Summary of a Hugging Face repository found in a local cache."""

    repo_id: str
    cache_path: str
    snapshots: list[str]
    total_bytes: int
    has_weights: bool
    has_config: bool
    has_tokenizer: bool
    weight_files: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _ensure_within_project(path: Path, *, allow_external: bool = False) -> Path:
    resolved = path.resolve()
    if not allow_external and resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise ValueError(
            f"cache path {resolved} escapes project root {PROJECT_ROOT}; "
            "pass allow_external=True to override explicitly."
        )
    return resolved


def configure_hf_cache(
    cache_dir: str | Path | None = None,
    *,
    allow_external: bool = False,
) -> dict[str, str]:
    """Point Hugging Face environment variables inside the project registry.

    Creates the cache directory tree if missing and returns the mapping of
    environment variables that were configured.
    """
    target = Path(cache_dir) if cache_dir is not None else DEFAULT_HF_CACHE_DIR
    resolved = _ensure_within_project(target, allow_external=allow_external)
    hub_dir = resolved / "hub"
    datasets_dir = resolved / "datasets"
    for directory in (resolved, hub_dir, datasets_dir):
        directory.mkdir(parents=True, exist_ok=True)

    env_map = {
        "HF_HOME": str(resolved),
        "HF_HUB_CACHE": str(hub_dir),
        "HF_DATASETS_CACHE": str(datasets_dir),
    }
    for key, value in env_map.items():
        os.environ[key] = value
    return env_map


def _repo_dir_to_id(dirname: str) -> str:
    # models--org--name -> org/name
    if not dirname.startswith("models--"):
        return dirname
    return dirname[len("models--") :].replace("--", "/")


def find_cached_models(cache_dir: str | Path | None = None) -> list[CachedHFModel]:
    """Scan a Hugging Face cache directory (both root and ``hub/``) for models."""
    root = Path(cache_dir) if cache_dir is not None else DEFAULT_HF_CACHE_DIR
    if not root.exists():
        return []

    search_roots = [root]
    hub_subdir = root / "hub"
    if hub_subdir.is_dir():
        search_roots.append(hub_subdir)

    found: dict[str, CachedHFModel] = {}
    for search_root in search_roots:
        for entry in sorted(search_root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            repo_id = _repo_dir_to_id(entry.name)
            total_bytes = 0
            weight_files: list[str] = []
            has_config = False
            has_tokenizer = False

            blobs_dir = entry / "blobs"
            if blobs_dir.is_dir():
                for blob in blobs_dir.rglob("*"):
                    if blob.is_file():
                        total_bytes += blob.stat().st_size

            snapshots_dir = entry / "snapshots"
            snapshots: list[str] = []
            if snapshots_dir.is_dir():
                for snap in sorted(snapshots_dir.iterdir()):
                    if not snap.is_dir():
                        continue
                    snapshots.append(snap.name)
                    for item in snap.iterdir():
                        name = item.name
                        lower = name.lower()
                        if name == "config.json":
                            has_config = True
                        if name in TOKENIZER_FILES:
                            has_tokenizer = True
                        if lower.endswith(WEIGHT_EXTENSIONS):
                            weight_files.append(name)

            # Fallback if blobs were empty (e.g. non-symlinked local copy)
            if total_bytes == 0:
                for item in entry.rglob("*"):
                    if item.is_file():
                        total_bytes += item.stat().st_size

            found[repo_id] = CachedHFModel(
                repo_id=repo_id,
                cache_path=str(entry),
                snapshots=snapshots,
                total_bytes=total_bytes,
                has_weights=bool(weight_files),
                has_config=has_config,
                has_tokenizer=has_tokenizer,
                weight_files=sorted(set(weight_files)),
            )

    return [found[key] for key in sorted(found)]


def inspect_local_model_dir(path: str | Path) -> dict[str, object]:
    """Inspect a flat local model directory for config, tokenizer, and weights."""
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {directory}")

    files = [p for p in sorted(directory.iterdir()) if p.is_file()]
    names = {p.name for p in files}
    weight_files = [p.name for p in files if p.name.lower().endswith(WEIGHT_EXTENSIONS)]
    total_bytes = sum(p.stat().st_size for p in files)

    return {
        "path": str(directory.resolve()),
        "total_bytes": total_bytes,
        "has_config": "config.json" in names,
        "has_tokenizer": any(name in names for name in TOKENIZER_FILES),
        "has_weights": bool(weight_files),
        "weight_files": weight_files,
        "files": [p.name for p in files],
    }


__all__ = [
    "DEFAULT_ADAPTERS_DIR",
    "DEFAULT_EXPERIMENTS_DIR",
    "DEFAULT_HF_CACHE_DIR",
    "DEFAULT_MODEL_REGISTRY",
    "PROJECT_ROOT",
    "TOKENIZER_FILES",
    "WEIGHT_EXTENSIONS",
    "CachedHFModel",
    "configure_hf_cache",
    "find_cached_models",
    "inspect_local_model_dir",
]
