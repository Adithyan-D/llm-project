"""Quantization benchmarks and optimized CPU inference measurements (Phase 6)."""

from __future__ import annotations

import copy
import io
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from ..evaluation.metrics import measure_process_rss_bytes


@dataclass(frozen=True)
class InferenceBenchmarkRow:
    """Measured trade-off row for one precision/runtime configuration."""

    label: str
    dtype: str
    backend: str
    available: bool
    state_dict_bytes: int | None
    ram_bytes: int | None
    load_time_s: float | None
    latency_s: float | None
    generated_tokens: int | None
    tokens_per_s: float | None
    output_text: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_state_dict_bytes(model: torch.nn.Module) -> int:
    """Measure serialized PyTorch state_dict size in bytes."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return int(buf.tell())


@torch.no_grad()
def benchmark_causal_lm(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str = "To be, or not to be:",
    *,
    max_new_tokens: int = 20,
    label: str = "fp32",
    dtype_label: str = "float32",
    backend: str = "pytorch-cpu",
    device: str = "cpu",
    load_time_s: float = 0.0,
) -> InferenceBenchmarkRow:
    """Run one deterministic greedy inference benchmark and capture real numbers."""
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    size_bytes = measure_state_dict_bytes(model)

    # Single warmup token step reduces one-time kernel/cache noise.
    _ = model(input_ids=input_ids)

    t0 = time.perf_counter()
    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    elapsed_s = time.perf_counter() - t0

    completion_ids = output_ids[0, input_ids.shape[1] :]
    gen_tokens = int(completion_ids.numel())
    tok_per_s = (gen_tokens / elapsed_s) if elapsed_s > 0 else 0.0
    text = tokenizer.decode(completion_ids, skip_special_tokens=True)
    rss = measure_process_rss_bytes()

    return InferenceBenchmarkRow(
        label=label,
        dtype=dtype_label,
        backend=backend,
        available=True,
        state_dict_bytes=size_bytes,
        ram_bytes=rss,
        load_time_s=round(load_time_s, 4),
        latency_s=round(elapsed_s, 4),
        generated_tokens=gen_tokens,
        tokens_per_s=round(tok_per_s, 2),
        output_text=text,
    )


def quantize_model_dynamic_int8(model: torch.nn.Module) -> torch.nn.Module:
    """Apply dynamic INT8 quantization to ``nn.Linear`` layers on CPU."""
    cloned = copy.deepcopy(model).cpu().eval()
    t0 = time.perf_counter()
    quantized = torch.ao.quantization.quantize_dynamic(
        cloned,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    _ = time.perf_counter() - t0
    return quantized


def benchmark_dynamic_int8(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str = "To be, or not to be:",
    *,
    max_new_tokens: int = 20,
    label: str = "dynamic-int8",
) -> InferenceBenchmarkRow:
    """Benchmark dynamic INT8 quantization, recording failures honestly."""
    try:
        t0 = time.perf_counter()
        qmodel = quantize_model_dynamic_int8(model)
        quant_time_s = time.perf_counter() - t0
        return benchmark_causal_lm(
            qmodel,
            tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            label=label,
            dtype_label="qint8-dynamic",
            backend="torch.ao.quantization-cpu",
            device="cpu",
            load_time_s=quant_time_s,
        )
    except Exception as exc:
        return InferenceBenchmarkRow(
            label=label,
            dtype="qint8-dynamic",
            backend="torch.ao.quantization-cpu",
            available=False,
            state_dict_bytes=None,
            ram_bytes=measure_process_rss_bytes(),
            load_time_s=None,
            latency_s=None,
            generated_tokens=None,
            tokens_per_s=None,
            output_text=None,
            error=f"{type(exc).__name__}: {exc}",
        )


def benchmark_fp16_cpu(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str = "To be, or not to be:",
    *,
    max_new_tokens: int = 20,
    label: str = "fp16-cpu",
) -> InferenceBenchmarkRow:
    """Attempt FP16 CPU inference and record support/performance honestly."""
    try:
        t0 = time.perf_counter()
        half_model = copy.deepcopy(model).cpu().to(torch.float16).eval()
        convert_s = time.perf_counter() - t0
        return benchmark_causal_lm(
            half_model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            label=label,
            dtype_label="float16",
            backend="pytorch-cpu-fp16",
            device="cpu",
            load_time_s=convert_s,
        )
    except Exception as exc:
        return InferenceBenchmarkRow(
            label=label,
            dtype="float16",
            backend="pytorch-cpu-fp16",
            available=False,
            state_dict_bytes=None,
            ram_bytes=measure_process_rss_bytes(),
            load_time_s=None,
            latency_s=None,
            generated_tokens=None,
            tokens_per_s=None,
            output_text=None,
            error=f"{type(exc).__name__}: {exc}",
        )


def unavailable_techniques_report() -> list[dict[str, str]]:
    """Document quantization/acceleration paths unavailable on this CPU host."""
    return [
        {
            "technique": "bitsandbytes 4-bit / 8-bit (NF4, LLM.int8())",
            "status": "unavailable",
            "reason": "No CUDA GPU; bitsandbytes lacks Windows CPU-only support (ADR A3).",
        },
        {
            "technique": "GPTQ / AWQ / FlashAttention-2",
            "status": "unavailable",
            "reason": "Requires NVIDIA CUDA kernels (not present on Intel i7-1165G7 CPU).",
        },
        {
            "technique": "llama.cpp / GGUF prebuilt binary",
            "status": "optional_external_binary",
            "reason": (
                "No MSVC/CMake build per ADR A4; prebuilt Windows binary must be placed in "
                "model_registry/gguf/ alongside a converted .gguf model to run."
            ),
        },
        {
            "technique": "OpenVINO / Intel Iris Xe iGPU",
            "status": "optional_not_installed",
            "reason": "Optional Phase 6 experiment per ADR A8; not required for CPU baseline.",
        },
    ]


def capture_host_summary() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "num_threads": torch.get_num_threads(),
    }


__all__ = [
    "InferenceBenchmarkRow",
    "benchmark_causal_lm",
    "benchmark_dynamic_int8",
    "benchmark_fp16_cpu",
    "capture_host_summary",
    "measure_state_dict_bytes",
    "quantize_model_dynamic_int8",
    "unavailable_techniques_report",
]
