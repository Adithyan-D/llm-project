"""LoRA configuration, target-module discovery, freezing, and adapter I/O."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .inspect import count_parameters

# Common attention projection names across decoder-only LLM families.
PREFERRED_ATTENTION_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "W_pack",
    "c_attn",
    "c_proj",
    "query_key_value",
)
EXCLUDED_MODULE_NAMES = {"lm_head", "embed_tokens", "wte", "wpe", "embed_out"}


@dataclass(frozen=True)
class LoRAConfig:
    """Reproducible configuration for a LoRA fine-tuning experiment."""

    model_id: str
    dataset_path: str
    out_dir: str = "model_registry/adapters/lora-run"
    experiment_dir: str = "experiments/lora-run"
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ()
    batch_size: int = 1
    grad_accum_steps: int = 4
    max_steps: int = 12
    max_seq_len: int = 128
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2
    grad_clip: float = 1.0
    dtype: str = "float32"
    device: str = "cpu"
    num_threads: int = 8
    seed: int = 42
    max_new_tokens: int = 24
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id must not be empty")
        if not self.dataset_path:
            raise ValueError("dataset_path must not be empty")
        if self.r < 1:
            raise ValueError("r must be >= 1")
        if self.alpha < 1:
            raise ValueError("alpha must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.batch_size < 1 or self.grad_accum_steps < 1 or self.max_steps < 1:
            raise ValueError("batch_size, grad_accum_steps, and max_steps must be >= 1")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len must be >= 8")
        if not 0.0 < self.lr <= 1.0:
            raise ValueError("lr must be in (0, 1]")
        if self.weight_decay < 0.0 or self.grad_clip < 0.0:
            raise ValueError("weight_decay and grad_clip must be >= 0")
        if self.warmup_steps < 0 or self.warmup_steps >= self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps)")
        if self.num_threads < 1:
            raise ValueError("num_threads must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["target_modules"] = list(self.target_modules)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LoRAConfig:
        allowed = set(cls.__dataclass_fields__)
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"unknown LoRAConfig fields: {sorted(unknown)}")
        data = dict(payload)
        if "target_modules" in data and isinstance(data["target_modules"], list):
            data["target_modules"] = tuple(str(x) for x in data["target_modules"])
        return cls(**data)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> LoRAConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ParameterReport:
    """Trainable vs frozen parameter breakdown after applying LoRA."""

    total_params: int
    trainable_params: int
    frozen_params: int
    trainable_pct: float
    target_modules: list[str]
    base_frozen: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_lora_candidate(module: torch.nn.Module) -> bool:
    if isinstance(module, torch.nn.Linear):
        return True
    # Hugging Face GPT-2 uses transformers.pytorch_utils.Conv1D instead of nn.Linear.
    return module.__class__.__name__ == "Conv1D"


def discover_lora_target_modules(
    model: torch.nn.Module,
    *,
    attention_only: bool = True,
) -> list[str]:
    """Discover suitable LoRA projection module leaf names inside ``model``.

    Prefers standard attention projections (``q_proj``, ``k_proj``, ``v_proj``,
    ``o_proj``, ``c_attn``, ``c_proj``, etc.) and always excludes output heads
    and embeddings.
    """
    leaf_names: set[str] = set()
    for name, module in model.named_modules():
        if not name or not _is_lora_candidate(module):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in EXCLUDED_MODULE_NAMES:
            continue
        leaf_names.add(leaf)

    preferred = [name for name in PREFERRED_ATTENTION_MODULES if name in leaf_names]
    if preferred:
        return preferred
    if attention_only:
        # Fall back to all discovered linear leaves if naming is non-standard.
        return sorted(leaf_names)
    return sorted(leaf_names)


def trainable_parameter_report(
    model: torch.nn.Module,
    *,
    target_modules: list[str] | tuple[str, ...] = (),
) -> ParameterReport:
    """Compute exact trainable vs frozen parameter counts."""
    total, trainable, frozen = count_parameters(model)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    base_frozen = frozen > 0 and all(
        (not p.requires_grad) for name, p in model.named_parameters() if "lora_" not in name
    )
    return ParameterReport(
        total_params=total,
        trainable_params=trainable,
        frozen_params=frozen,
        trainable_pct=round(pct, 6),
        target_modules=list(target_modules),
        base_frozen=base_frozen,
    )


def apply_lora(
    model: torch.nn.Module,
    config: LoRAConfig,
) -> tuple[Any, ParameterReport]:
    """Freeze base weights and attach LoRA adapters via ``peft``."""
    from peft import LoraConfig as PeftLoraConfig
    from peft import TaskType, get_peft_model

    targets = (
        list(config.target_modules)
        if config.target_modules
        else discover_lora_target_modules(model)
    )
    if not targets:
        raise ValueError("could not discover any linear target modules for LoRA")

    for param in model.parameters():
        param.requires_grad = False

    peft_cfg = PeftLoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.r,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=targets,
        bias="none",
        fan_in_fan_out=any(name in {"c_attn", "c_proj"} for name in targets),
    )
    peft_model = get_peft_model(model, peft_cfg)
    report = trainable_parameter_report(peft_model, target_modules=targets)
    return peft_model, report


def save_lora_adapter(
    peft_model: Any,
    out_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save adapter weights, config, and optional run metadata."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(target))
    if metadata is not None:
        (target / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
    return target


def load_lora_adapter(
    base_model: torch.nn.Module,
    adapter_dir: str | Path,
    *,
    is_trainable: bool = False,
) -> Any:
    """Reload a saved LoRA adapter on top of ``base_model``."""
    from peft import PeftModel

    path = Path(adapter_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"adapter directory not found: {path}")
    return PeftModel.from_pretrained(base_model, str(path), is_trainable=is_trainable)


__all__ = [
    "EXCLUDED_MODULE_NAMES",
    "PREFERRED_ATTENTION_MODULES",
    "LoRAConfig",
    "ParameterReport",
    "apply_lora",
    "discover_lora_target_modules",
    "load_lora_adapter",
    "save_lora_adapter",
    "trainable_parameter_report",
]
