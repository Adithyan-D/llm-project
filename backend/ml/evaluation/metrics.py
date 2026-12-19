"""Quantitative evaluation metrics and checkpoint recomputation (Phase 5)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..models.config import GPTConfig
from ..models.gpt import GPT
from ..training.checkpoint import load_checkpoint
from ..training.data import build_token_streams, evaluation_batches


def perplexity_from_loss(loss: float) -> float:
    """Compute perplexity safely from mean cross-entropy loss (nats/token)."""
    if not math.isfinite(loss) or loss < 0.0:
        raise ValueError(f"loss must be finite and >= 0, got {loss}")
    return round(math.exp(min(loss, 88.0)), 6)


def measure_process_rss_bytes() -> int | None:
    """Return current process RSS in bytes via psutil, or None if unavailable."""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def compute_sequence_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean token cross-entropy loss (nats/token) for causal LM logits."""
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    return float(loss.item())


@torch.no_grad()
def evaluate_gpt_checkpoint(
    checkpoint_path: str | Path,
    dataset_dir: str | Path,
    tokenizer_path: str | Path,
    *,
    eval_batches: int = 10,
    batch_size: int = 8,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Reload a Phase 3 GPT checkpoint and recompute validation metrics."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = GPTConfig.from_dict(raw_ckpt["model_config"])
    model = GPT(model_cfg).to(device)
    load_checkpoint(ckpt_path, model=model, optimizer=None, restore_rng=False)
    model.eval()

    streams = build_token_streams(
        dataset_dir=Path(dataset_dir),
        tokenizer_path=Path(tokenizer_path),
    )
    batches = evaluation_batches(
        streams.load("val"),
        context_length=model_cfg.context_length,
        batch_size=batch_size,
        max_batches=eval_batches,
    )

    rss_before = measure_process_rss_bytes()
    total_loss = 0.0
    total_tokens = 0
    batches_run = 0
    t0 = time.perf_counter()

    for batch in batches:
        x = batch.inputs.to(device)
        y = batch.targets.to(device)
        logits, _ = model(x)
        total_loss += compute_sequence_loss(logits, y)
        total_tokens += int(y.numel())
        batches_run += 1

    elapsed_s = time.perf_counter() - t0
    rss_after = measure_process_rss_bytes()
    mean_loss = total_loss / max(1, batches_run)
    ppl = perplexity_from_loss(mean_loss)
    tok_per_s = (total_tokens / elapsed_s) if elapsed_s > 0 else 0.0
    latency_ms_per_batch = (elapsed_s * 1000.0 / batches_run) if batches_run > 0 else 0.0

    return {
        "checkpoint": str(ckpt_path),
        "step": int(raw_ckpt.get("step", 0)),
        "eval_batches": batches_run,
        "tokens_evaluated": total_tokens,
        "val_cross_entropy": round(mean_loss, 6),
        "val_perplexity": ppl,
        "eval_elapsed_s": round(elapsed_s, 4),
        "eval_tokens_per_s": round(tok_per_s, 2),
        "latency_ms_per_batch": round(latency_ms_per_batch, 2),
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
    }


__all__ = [
    "compute_sequence_loss",
    "evaluate_gpt_checkpoint",
    "measure_process_rss_bytes",
    "perplexity_from_loss",
]
