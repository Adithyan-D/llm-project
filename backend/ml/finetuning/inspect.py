"""Pretrained model inspection, loading, and inference smoke testing."""

from __future__ import annotations

import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .cache import configure_hf_cache


@dataclass(frozen=True)
class ModelInspectionReport:
    """Structured facts about a pretrained model and its runtime."""

    model_id: str
    model_type: str
    architectures: list[str]
    total_params: int
    trainable_params: int
    frozen_params: int
    trainable_pct: float
    tensor_bytes: int
    dtype_counts: dict[str, int]
    vocab_size: int | None
    context_length: int | None
    num_layers: int | None
    hidden_size: int | None
    num_heads: int | None
    device: str
    torch_version: str
    python_version: str
    transformers_version: str | None
    disk_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_parameters(model: torch.nn.Module) -> tuple[int, int, int]:
    """Return ``(total, trainable, frozen)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def inspect_config_dict(config: dict[str, Any], *, model_id: str = "unknown") -> dict[str, Any]:
    """Extract normalized architecture fields from a HF ``config.json`` dict."""
    context_length = (
        config.get("max_position_embeddings")
        or config.get("n_positions")
        or config.get("n_ctx")
        or config.get("seq_length")
    )
    num_layers = config.get("num_hidden_layers") or config.get("n_layer")
    hidden_size = config.get("hidden_size") or config.get("n_embd")
    num_heads = config.get("num_attention_heads") or config.get("n_head")
    return {
        "model_id": model_id,
        "model_type": str(config.get("model_type", "unknown")),
        "architectures": list(config.get("architectures") or []),
        "vocab_size": config.get("vocab_size"),
        "context_length": context_length,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "torch_dtype": config.get("torch_dtype") or config.get("dtype"),
    }


def _transformers_version() -> str | None:
    try:
        import transformers

        return str(transformers.__version__)
    except ImportError:
        return None


def inspect_model(
    model: torch.nn.Module,
    *,
    model_id: str,
    model_path: str | Path | None = None,
) -> ModelInspectionReport:
    """Count parameters, dtypes, and config metadata for a loaded model."""
    total, trainable, frozen = count_parameters(model)
    trainable_pct = (100.0 * trainable / total) if total > 0 else 0.0

    dtype_counts: dict[str, int] = {}
    tensor_bytes = 0
    for param in model.parameters():
        dtype_name = str(param.dtype).replace("torch.", "")
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + param.numel()
        tensor_bytes += param.numel() * param.element_size()

    cfg_obj = getattr(model, "config", None)
    cfg_dict = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else {}
    parsed = inspect_config_dict(cfg_dict, model_id=model_id)

    disk_bytes: int | None = None
    if model_path is not None:
        path = Path(model_path)
        if path.is_dir():
            disk_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            disk_bytes = path.stat().st_size

    first_param = next(model.parameters(), None)
    device = str(first_param.device) if first_param is not None else "cpu"

    return ModelInspectionReport(
        model_id=model_id,
        model_type=parsed["model_type"],
        architectures=parsed["architectures"],
        total_params=total,
        trainable_params=trainable,
        frozen_params=frozen,
        trainable_pct=round(trainable_pct, 6),
        tensor_bytes=tensor_bytes,
        dtype_counts=dtype_counts,
        vocab_size=parsed["vocab_size"],
        context_length=parsed["context_length"],
        num_layers=parsed["num_layers"],
        hidden_size=parsed["hidden_size"],
        num_heads=parsed["num_heads"],
        device=device,
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        transformers_version=_transformers_version(),
        disk_bytes=disk_bytes,
    )


def _resolve_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype.lower()
    if key not in mapping:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(mapping)}")
    return mapping[key]


def load_pretrained_and_tokenizer(
    model_id_or_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    dtype: str = "float32",
    device: str = "cpu",
    allow_external_cache: bool = False,
) -> tuple[Any, Any]:
    """Load a causal LM and tokenizer with cache containment enforced."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    env_map = configure_hf_cache(cache_dir, allow_external=allow_external_cache)
    hf_cache = env_map["HF_HUB_CACHE"]
    model_ref = str(model_id_or_path)
    torch_dtype = _resolve_dtype(dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        model_ref,
        cache_dir=hf_cache,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        cache_dir=hf_cache,
        local_files_only=local_files_only,
        dtype=torch_dtype,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def smoke_test_inference(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str = "Once upon a time",
    *,
    max_new_tokens: int = 20,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run a deterministic greedy generation smoke test with real timings."""
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    prompt_tokens = int(input_ids.shape[1])
    t0 = time.perf_counter()
    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    elapsed_s = time.perf_counter() - t0

    generated_ids = output_ids[0, prompt_tokens:]
    generated_tokens = int(generated_ids.numel())
    tok_per_s = (generated_tokens / elapsed_s) if elapsed_s > 0 else 0.0
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    completion = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return {
        "prompt": prompt,
        "output": text,
        "completion": completion,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_s": round(elapsed_s, 4),
        "tokens_per_s": round(tok_per_s, 2),
        "device": device,
    }


__all__ = [
    "ModelInspectionReport",
    "count_parameters",
    "inspect_config_dict",
    "inspect_model",
    "load_pretrained_and_tokenizer",
    "smoke_test_inference",
]
