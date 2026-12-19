"""Reproducible LoRA fine-tuning loop and base-vs-tuned comparison."""

from __future__ import annotations

import json
import math
import platform
import random
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from ..training.safety import is_oom_error
from .lora import (
    LoRAConfig,
    ParameterReport,
    apply_lora,
    save_lora_adapter,
)


def capture_runtime_env(device: str, num_threads: int) -> dict[str, Any]:
    """Capture actual execution device and library versions per experiment."""
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "device": device,
        "num_threads": num_threads,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": platform.processor() or "unknown",
    }
    for pkg in ("transformers", "peft", "accelerate", "safetensors"):
        try:
            mod = __import__(pkg)
            env[f"{pkg}_version"] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            env[f"{pkg}_version"] = None
    return env


def _load_text_samples(path: str | Path) -> list[str]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"dataset file not found: {target}")
    if target.suffix.lower() == ".jsonl":
        texts: list[str] = []
        with target.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "text" in record:
                    texts.append(str(record["text"]))
                elif "prompt" in record and "response" in record:
                    texts.append(f"{record['prompt']}\n{record['response']}")
        if not texts:
            raise ValueError(f"no text records found in {target}")
        return texts
    raw = target.read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"no non-empty lines found in {target}")
    return lines


def _build_token_batches(
    texts: list[str],
    tokenizer: Any,
    *,
    max_seq_len: int,
    batch_size: int,
    seed: int,
) -> list[torch.Tensor]:
    """Pack text records into fixed-length causal LM token batches."""
    eos = tokenizer.eos_token_id
    stream: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        stream.extend(ids)
        if eos is not None:
            stream.append(int(eos))

    if len(stream) < max_seq_len:
        # Repeat only if corpus is tiny (e.g. unit test fixture).
        repeats = math.ceil(max_seq_len / max(1, len(stream)))
        stream = stream * repeats

    n_windows = len(stream) // max_seq_len
    windows = [stream[i * max_seq_len : (i + 1) * max_seq_len] for i in range(n_windows)]
    rng = random.Random(seed)
    rng.shuffle(windows)

    batches: list[torch.Tensor] = []
    for start in range(0, len(windows) - batch_size + 1, batch_size):
        chunk = windows[start : start + batch_size]
        batches.append(torch.tensor(chunk, dtype=torch.long))
    if not batches:
        batches.append(torch.tensor(windows[:1], dtype=torch.long))
    return batches


def _cosine_lr(step: int, max_steps: int, warmup_steps: int, peak_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@dataclass(frozen=True)
class LoRATrainResult:
    """Summary returned from a completed LoRA fine-tuning run."""

    config: dict[str, Any]
    param_report: dict[str, Any]
    runtime_env: dict[str, Any]
    adapter_dir: str
    experiment_dir: str
    initial_loss: float
    final_loss: float
    total_tokens: int
    elapsed_s: float
    tokens_per_s: float
    steps_completed: int
    history: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_lora(
    base_model: torch.nn.Module,
    tokenizer: Any,
    config: LoRAConfig,
) -> tuple[Any, LoRATrainResult, ParameterReport]:
    """Run a reproducible LoRA fine-tuning loop and save adapter + logs."""
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    if config.device == "cpu":
        torch.set_num_threads(config.num_threads)

    texts = _load_text_samples(config.dataset_path)
    batches = _build_token_batches(
        texts,
        tokenizer,
        max_seq_len=config.max_seq_len,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    peft_model, param_report = apply_lora(base_model, config)
    peft_model.to(config.device)
    peft_model.train()

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    exp_dir = Path(config.experiment_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "train_log.jsonl"

    history: list[dict[str, Any]] = []
    batch_idx = 0
    total_tokens = 0
    t_start = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log_handle:
        for step in range(1, config.max_steps + 1):
            step_t0 = time.perf_counter()
            lr = _cosine_lr(step, config.max_steps, config.warmup_steps, config.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_tokens = 0

            try:
                for _ in range(config.grad_accum_steps):
                    batch = batches[batch_idx % len(batches)].to(config.device)
                    batch_idx += 1
                    outputs = peft_model(input_ids=batch, labels=batch)
                    loss = outputs.loss / config.grad_accum_steps
                    loss.backward()
                    accum_loss += float(loss.item())
                    step_tokens += int(batch.numel())

                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
                optimizer.step()
            except RuntimeError as exc:
                if is_oom_error(exc):
                    raise RuntimeError(
                        f"OOM during LoRA step {step}: reduce batch_size={config.batch_size} "
                        f"or max_seq_len={config.max_seq_len}. Original error: {exc}"
                    ) from exc
                raise

            step_dt = time.perf_counter() - step_t0
            total_tokens += step_tokens
            entry = {
                "step": step,
                "loss": round(accum_loss, 6),
                "lr": round(lr, 8),
                "tokens": step_tokens,
                "total_tokens": total_tokens,
                "step_s": round(step_dt, 4),
            }
            history.append(entry)
            log_handle.write(json.dumps(entry) + "\n")

    elapsed_s = time.perf_counter() - t_start
    tok_per_s = (total_tokens / elapsed_s) if elapsed_s > 0 else 0.0
    runtime_env = capture_runtime_env(config.device, config.num_threads)

    metadata = {
        "config": config.to_dict(),
        "param_report": param_report.to_dict(),
        "runtime_env": runtime_env,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed_s, 4),
        "tokens_per_s": round(tok_per_s, 2),
        "steps_completed": config.max_steps,
    }
    adapter_dir = save_lora_adapter(peft_model, config.out_dir, metadata=metadata)

    result = LoRATrainResult(
        config=config.to_dict(),
        param_report=param_report.to_dict(),
        runtime_env=runtime_env,
        adapter_dir=str(adapter_dir),
        experiment_dir=str(exp_dir),
        initial_loss=history[0]["loss"],
        final_loss=history[-1]["loss"],
        total_tokens=total_tokens,
        elapsed_s=round(elapsed_s, 4),
        tokens_per_s=round(tok_per_s, 2),
        steps_completed=config.max_steps,
        history=history,
    )
    (exp_dir / "report.json").write_text(
        json.dumps(result.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return peft_model, result, param_report


@torch.no_grad()
def compare_base_vs_tuned(
    base_model: torch.nn.Module,
    tuned_model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 24,
    device: str = "cpu",
) -> dict[str, Any]:
    """Generate side-by-side deterministic outputs for base vs LoRA-tuned model."""
    base_model.eval()
    tuned_model.eval()

    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    comparisons: list[dict[str, Any]] = []
    changed_count = 0

    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        prompt_len = int(input_ids.shape[1])

        t0 = time.perf_counter()
        base_out = base_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        base_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        tuned_out = tuned_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        tuned_s = time.perf_counter() - t1

        base_completion = tokenizer.decode(base_out[0, prompt_len:], skip_special_tokens=True)
        tuned_completion = tokenizer.decode(tuned_out[0, prompt_len:], skip_special_tokens=True)

        # Also measure exact max logit delta on the prompt itself.
        base_logits = base_model(input_ids=input_ids).logits
        tuned_logits = tuned_model(input_ids=input_ids).logits
        max_logit_delta = float((tuned_logits - base_logits).abs().max().item())

        output_changed = base_completion != tuned_completion
        if output_changed:
            changed_count += 1

        comparisons.append(
            {
                "prompt": prompt,
                "base_completion": base_completion,
                "tuned_completion": tuned_completion,
                "output_changed": output_changed,
                "max_logit_delta": round(max_logit_delta, 6),
                "base_elapsed_s": round(base_s, 4),
                "tuned_elapsed_s": round(tuned_s, 4),
            }
        )

    return {
        "prompt_count": len(prompts),
        "outputs_changed_count": changed_count,
        "any_output_changed": changed_count > 0,
        "max_new_tokens": max_new_tokens,
        "comparisons": comparisons,
    }


__all__ = [
    "LoRATrainResult",
    "capture_runtime_env",
    "compare_base_vs_tuned",
    "train_lora",
]
