"""Train a LoRA adapter, reload it cleanly, and compare base vs tuned outputs.

Example:
  .venv\\Scripts\\python.exe scripts\\train_lora.py --config configs\\lora\\smollm2-360m-cpu.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from ml.finetuning import (  # noqa: E402
    LoRAConfig,
    check_model_budget,
    compare_base_vs_tuned,
    load_lora_adapter,
    load_pretrained_and_tokenizer,
    train_lora,
)

DEFAULT_PROMPTS = [
    "To be, or not to be:",
    "Friends, Romans, countrymen,",
    "What light through yonder window",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and verify a LoRA adapter.")
    parser.add_argument("--config", required=True, help="Path to LoRA JSON config.")
    parser.add_argument("--cache-dir", help="Override HF cache directory.")
    parser.add_argument("--allow-external-cache", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--prompt", action="append", help="Comparison prompt (repeatable).")
    args = parser.parse_args()

    config = LoRAConfig.load(args.config)
    if not args.local_files_only:
        check_model_budget(
            config.model_id,
            cache_dir=args.cache_dir,
            mode="lora",
            enforce=True,
            force=args.force,
        )

    base_for_train, tokenizer = load_pretrained_and_tokenizer(
        config.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        dtype=config.dtype,
        device=config.device,
        allow_external_cache=args.allow_external_cache,
    )
    _, result, param_report = train_lora(base_for_train, tokenizer, config)
    del base_for_train

    # Reload base + saved adapter independently to verify round-trip persistence.
    base_clean, _ = load_pretrained_and_tokenizer(
        config.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        dtype=config.dtype,
        device=config.device,
        allow_external_cache=args.allow_external_cache,
    )
    reloaded_base, _ = load_pretrained_and_tokenizer(
        config.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        dtype=config.dtype,
        device=config.device,
        allow_external_cache=args.allow_external_cache,
    )
    tuned = load_lora_adapter(reloaded_base, result.adapter_dir, is_trainable=False)
    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    comparison = compare_base_vs_tuned(
        base_clean,
        tuned,
        tokenizer,
        prompts,
        max_new_tokens=config.max_new_tokens,
        device=config.device,
    )

    exp_dir = Path(result.experiment_dir)
    (exp_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "model_id": config.model_id,
        "adapter_dir": result.adapter_dir,
        "experiment_dir": result.experiment_dir,
        "param_report": param_report.to_dict(),
        "initial_loss": result.initial_loss,
        "final_loss": result.final_loss,
        "total_tokens": result.total_tokens,
        "elapsed_s": result.elapsed_s,
        "tokens_per_s": result.tokens_per_s,
        "any_output_changed": comparison["any_output_changed"],
        "outputs_changed_count": comparison["outputs_changed_count"],
        "prompt_count": comparison["prompt_count"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
