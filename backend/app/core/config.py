"""FastAPI application settings (Phase 7)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    """Local-first configuration keeping all data inside the project root."""

    app_name: str = "LLM Foundry API"
    version: str = "0.7.0"
    project_root: Path = PROJECT_ROOT
    sqlite_path: Path = PROJECT_ROOT / "experiments" / "foundry.db"
    registry_path: Path = PROJECT_ROOT / "experiments" / "registry.json"
    hf_cache_dir: Path = PROJECT_ROOT / "model_registry" / "hf_cache"
    adapters_dir: Path = PROJECT_ROOT / "model_registry" / "adapters"
    tokenizers_dir: Path = PROJECT_ROOT / "model_registry" / "tokenizers"
    datasets_dir: Path = PROJECT_ROOT / "datasets" / "processed"
    checkpoints_dir: Path = PROJECT_ROOT / "checkpoints"
    experiments_dir: Path = PROJECT_ROOT / "experiments"
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    )


settings = Settings()

__all__ = ["PROJECT_ROOT", "Settings", "settings"]
