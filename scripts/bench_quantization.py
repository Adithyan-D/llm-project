"""Benchmark FP32 vs FP16-CPU vs dynamic INT8 on SmolLM2-360M (Phase 6).

Example:
  .venv\\Scripts\\python.exe scripts\\bench_quantization.py --model HuggingFaceTB/SmolLM2-360M --local-files-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from ml.finetuning import load_pretrained_and_tokenizer  # noqa: E402
from ml.quantization import (  # noqa: E402
    benchmark_causal_lm,
    benchmark_dynamic_int8,
    benchmark_fp16_cpu,
    capture_host_summary,
    find_llama_cli,
    list_gguf_models,
    unavailable_techniques_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPU quantization paths.")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prompt", default="To be, or not to be:")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default="experiments/phase6_quantization.json")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    import time

    t0 = time.perf_counter()
    model, tokenizer = load_pretrained_and_tokenizer(
        args.model,
        local_files_only=args.local_files_only,
        dtype="float32",
        device="cpu",
    )
    load_s = time.perf_counter() - t0

    fp32_row = benchmark_causal_lm(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        label="fp32",
        dtype_label="float32",
        backend="pytorch-cpu",
        device="cpu",
        load_time_s=load_s,
    )
    int8_row = benchmark_dynamic_int8(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        label="dynamic-int8",
    )
    fp16_row = benchmark_fp16_cpu(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        label="fp16-cpu",
    )

    llama_cli = find_llama_cli()
    gguf_files = list_gguf_models()

    report = {
        "model_id": args.model,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "host": capture_host_summary(),
        "benchmarks": [
            fp32_row.to_dict(),
            int8_row.to_dict(),
            fp16_row.to_dict(),
        ],
        "gguf_status": {
            "llama_cli_found": str(llama_cli) if llama_cli else None,
            "gguf_models": gguf_files,
        },
        "unavailable_techniques": unavailable_techniques_report(),
    }

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
