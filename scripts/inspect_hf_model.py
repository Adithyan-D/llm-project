"""Inspect local/cached Hugging Face models, check budget guards, and smoke-test inference.

Examples:
  .venv\\Scripts\\python.exe scripts\\inspect_hf_model.py --list-cache
  .venv\\Scripts\\python.exe scripts\\inspect_hf_model.py --check-budget HuggingFaceTB/SmolLM2-360M
  .venv\\Scripts\\python.exe scripts\\inspect_hf_model.py --model gpt2 --local-files-only --smoke-test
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
    MODEL_CATALOG,
    check_model_budget,
    configure_hf_cache,
    find_cached_models,
    inspect_local_model_dir,
    inspect_model,
    load_pretrained_and_tokenizer,
    smoke_test_inference,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect pretrained HF models safely.")
    parser.add_argument("--list-cache", action="store_true", help="List models in local HF cache.")
    parser.add_argument("--list-catalog", action="store_true", help="Show curated starter models.")
    parser.add_argument("--check-budget", metavar="REPO_ID", help="Run disk/RAM/policy guard.")
    parser.add_argument("--local-dir", metavar="PATH", help="Inspect a flat local model directory.")
    parser.add_argument("--model", metavar="ID_OR_PATH", help="Load and inspect a model.")
    parser.add_argument("--cache-dir", metavar="PATH", help="Override HF cache directory.")
    parser.add_argument("--allow-external-cache", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", default="lora", choices=("inference", "lora", "full"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    args = parser.parse_args()

    if args.list_catalog:
        payload = {
            repo_id: {
                "approx_params_millions": spec.approx_params_millions,
                "approx_download_gb": spec.approx_download_gb,
                "dtype": spec.dtype,
                "recommended_env": spec.recommended_env,
                "notes": spec.notes,
            }
            for repo_id, spec in MODEL_CATALOG.items()
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.list_cache:
        models = [m.to_dict() for m in find_cached_models(args.cache_dir)]
        print(
            json.dumps(
                {"cache_dir": args.cache_dir or "model_registry/hf_cache", "models": models},
                indent=2,
            )
        )
        return 0

    if args.local_dir:
        print(json.dumps(inspect_local_model_dir(args.local_dir), indent=2))
        return 0

    if args.check_budget:
        result = check_model_budget(
            args.check_budget,
            cache_dir=args.cache_dir,
            mode=args.mode,
            enforce=False,
            force=args.force,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.allowed else 2

    if not args.model:
        parser.print_help()
        return 1

    configure_hf_cache(args.cache_dir, allow_external=args.allow_external_cache)
    if not args.local_files_only:
        check_model_budget(
            args.model,
            cache_dir=args.cache_dir,
            mode=args.mode,
            enforce=True,
            force=args.force,
        )

    model, tokenizer = load_pretrained_and_tokenizer(
        args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        dtype=args.dtype,
        device=args.device,
        allow_external_cache=args.allow_external_cache,
    )
    report = inspect_model(model, model_id=args.model).to_dict()
    output: dict[str, object] = {"inspection": report}
    if args.smoke_test:
        output["smoke_test"] = smoke_test_inference(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
