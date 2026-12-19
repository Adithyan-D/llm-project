"""Download and memory guards for pretrained Hugging Face models.

Prevents accidentally pulling multi-gigabyte checkpoints onto a constrained
laptop before checking disk headroom, RAM budget, and the project's
local-vs-cloud model policy.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from ..training.safety import available_memory_bytes
from .cache import DEFAULT_HF_CACHE_DIR

GIB = 1024**3


class InsufficientDiskError(RuntimeError):
    """Raised when disk free space is too small for the requested model."""


class ModelPolicyError(RuntimeError):
    """Raised when attempting to download a cloud-only model locally."""


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and conservative size estimates for curated starter models."""

    repo_id: str
    approx_params_millions: float
    approx_download_gb: float
    dtype: str
    recommended_env: str
    notes: str = ""

    @property
    def cloud_only(self) -> bool:
        return self.recommended_env == "cloud"

    @property
    def approx_download_bytes(self) -> int:
        return int(self.approx_download_gb * GIB)


MODEL_CATALOG: dict[str, ModelSpec] = {
    "HuggingFaceTB/SmolLM2-360M": ModelSpec(
        repo_id="HuggingFaceTB/SmolLM2-360M",
        approx_params_millions=360.0,
        approx_download_gb=0.75,
        dtype="bfloat16/float32",
        recommended_env="local_or_cloud",
        notes="Primary small pretrained baseline; fits in 16 GB RAM for CPU inference and reduced LoRA.",
    ),
    "Qwen/Qwen2.5-0.5B": ModelSpec(
        repo_id="Qwen/Qwen2.5-0.5B",
        approx_params_millions=494.0,
        approx_download_gb=1.0,
        dtype="bfloat16/float32",
        recommended_env="local_or_cloud",
        notes="Secondary small pretrained baseline; FP32 weights ~2 GiB in RAM.",
    ),
    "Qwen/Qwen2.5-1.5B": ModelSpec(
        repo_id="Qwen/Qwen2.5-1.5B",
        approx_params_millions=1540.0,
        approx_download_gb=3.1,
        dtype="bfloat16/float16",
        recommended_env="cloud",
        notes="Cloud GPU only per IMPLEMENTATION_PLAN.md; FP32 weights ~6 GiB before activations.",
    ),
    "gpt2": ModelSpec(
        repo_id="gpt2",
        approx_params_millions=124.4,
        approx_download_gb=0.55,
        dtype="float32",
        recommended_env="local_or_cloud",
        notes="Compact fallback baseline; tokenizer already cached locally from Phase 1.",
    ),
}


@dataclass(frozen=True)
class DownloadGuardResult:
    """Outcome of checking disk, RAM, and policy before loading/downloading."""

    repo_id: str
    allowed: bool
    reasons: list[str]
    estimated_download_bytes: int
    estimated_ram_bytes: int
    free_disk_bytes: int
    available_ram_bytes: int | None
    recommended_env: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_model_memory_bytes(
    param_count: int,
    *,
    dtype_bytes: int = 4,
    mode: str = "lora",
) -> int:
    """Conservative RAM estimate for loading a pretrained model on CPU.

    ``inference`` accounts for weights plus ~25% overhead for buffers/KV cache.
    ``lora`` accounts for frozen base weights plus ~50% overhead for activations,
    small adapter weights, gradients, and AdamW states.
    """
    if param_count < 0:
        raise ValueError("param_count must be >= 0")
    if dtype_bytes not in (1, 2, 4):
        raise ValueError("dtype_bytes must be 1, 2, or 4")
    weights = param_count * dtype_bytes
    if mode == "inference":
        return int(weights * 1.25)
    if mode == "lora":
        return int(weights * 1.5)
    if mode == "full":
        return int(weights * 4.5)
    raise ValueError(f"unknown mode: {mode!r}")


def check_model_budget(
    repo_id: str,
    *,
    estimated_download_bytes: int | None = None,
    estimated_params: int | None = None,
    cache_dir: str | Path | None = None,
    min_free_gb: float = 5.0,
    max_ram_fraction: float = 0.7,
    mode: str = "lora",
    dtype_bytes: int = 4,
    free_disk_bytes_override: int | None = None,
    available_ram_bytes_override: int | None = None,
    enforce: bool = True,
    force: bool = False,
) -> DownloadGuardResult:
    """Verify disk headroom, RAM budget, and local/cloud policy for a model."""
    spec = MODEL_CATALOG.get(repo_id)
    dl_bytes = (
        estimated_download_bytes
        if estimated_download_bytes is not None
        else (spec.approx_download_bytes if spec else 0)
    )
    params = (
        estimated_params
        if estimated_params is not None
        else (int(spec.approx_params_millions * 1_000_000) if spec else 0)
    )
    ram_bytes = estimate_model_memory_bytes(params, dtype_bytes=dtype_bytes, mode=mode)

    target = Path(cache_dir) if cache_dir is not None else DEFAULT_HF_CACHE_DIR
    probe_dir = target if target.exists() else target.parent
    while not probe_dir.exists() and probe_dir != probe_dir.parent:
        probe_dir = probe_dir.parent

    free_disk = (
        free_disk_bytes_override
        if free_disk_bytes_override is not None
        else shutil.disk_usage(probe_dir).free
    )
    avail_ram = (
        available_ram_bytes_override
        if available_ram_bytes_override is not None
        else available_memory_bytes()
    )

    reasons: list[str] = []
    if spec is not None and spec.cloud_only and not force:
        reasons.append(f"{repo_id} is marked cloud-only ({spec.notes or 'use free GPU'})")

    required_disk = dl_bytes + int(min_free_gb * GIB)
    if free_disk < required_disk and not force:
        reasons.append(
            f"free disk {free_disk / GIB:.2f} GiB < required {required_disk / GIB:.2f} GiB "
            f"({dl_bytes / GIB:.2f} GiB model + {min_free_gb:.1f} GiB headroom)"
        )

    if avail_ram is not None and ram_bytes > int(avail_ram * max_ram_fraction) and not force:
        limit = avail_ram * max_ram_fraction
        reasons.append(
            f"estimated {mode} RAM {ram_bytes / GIB:.2f} GiB exceeds "
            f"{max_ram_fraction:.0%} budget ({limit / GIB:.2f} GiB of {avail_ram / GIB:.2f} GiB available)"
        )

    allowed = not reasons
    result = DownloadGuardResult(
        repo_id=repo_id,
        allowed=allowed,
        reasons=reasons,
        estimated_download_bytes=dl_bytes,
        estimated_ram_bytes=ram_bytes,
        free_disk_bytes=free_disk,
        available_ram_bytes=avail_ram,
        recommended_env=spec.recommended_env if spec else "unknown",
    )

    if enforce and not allowed:
        if spec is not None and spec.cloud_only and len(reasons) == 1:
            raise ModelPolicyError(reasons[0])
        raise InsufficientDiskError("; ".join(reasons))

    return result


__all__ = [
    "MODEL_CATALOG",
    "DownloadGuardResult",
    "InsufficientDiskError",
    "ModelPolicyError",
    "ModelSpec",
    "check_model_budget",
    "estimate_model_memory_bytes",
]
