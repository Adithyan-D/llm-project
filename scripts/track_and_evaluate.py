"""Register Phase 3 & Phase 4 runs in MLflow + registry and recompute checkpoint metrics.

Example:
  .venv\\Scripts\\python.exe scripts\\track_and_evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from ml.evaluation import (  # noqa: E402
    PROMPT_SET_VERSION,
    ExperimentRegistry,
    RunRecord,
    SubjectiveQualityNote,
    evaluate_gpt_checkpoint,
    perplexity_from_loss,
)


def main() -> int:
    gpt_report_path = PROJECT_ROOT / "checkpoints" / "shakespeare-gpt5m" / "report.json"
    lora_report_path = PROJECT_ROOT / "experiments" / "smollm2-360m-lora-cpu" / "report.json"
    gpt_report = json.loads(gpt_report_path.read_text(encoding="utf-8"))
    lora_report = json.loads(lora_report_path.read_text(encoding="utf-8"))

    recomputed = evaluate_gpt_checkpoint(
        PROJECT_ROOT / "checkpoints" / "shakespeare-gpt5m" / "step-000405.pt",
        PROJECT_ROOT / gpt_report["config"]["dataset_dir"],
        PROJECT_ROOT / gpt_report["config"]["tokenizer_path"],
        eval_batches=int(gpt_report["config"]["eval_batches"]),
        batch_size=int(gpt_report["config"]["batch_size"]),
        device="cpu",
        seed=int(gpt_report["config"]["seed"]),
    )

    logged_val = float(gpt_report["final_val_loss"])
    val_diff = abs(recomputed["val_cross_entropy"] - logged_val)

    registry = ExperimentRegistry()

    gpt_run = RunRecord(
        run_id="phase3-gpt5m-shakespeare",
        name="GPT-5M Shakespeare Pretrain (405 steps)",
        model_type="from_scratch_gpt",
        config=gpt_report["config"],
        dataset_version="tinyshakespeare-971a2b0d5ff5",
        tokenizer_version="tinyshakespeare-bpe-1024",
        env=gpt_report["environment"],
        device=str(gpt_report["environment"].get("device", "cpu")),
        duration_s=333.36,  # 326.7 s (steps 1-400) + 6.658 s (resume 400-405)
        metrics={
            "train_loss": float(gpt_report["final_train_loss"]),
            "val_loss": logged_val,
            "recomputed_val_cross_entropy": float(recomputed["val_cross_entropy"]),
            "recomputed_val_perplexity": float(recomputed["val_perplexity"]),
            "val_loss_recompute_abs_diff": round(val_diff, 6),
            "tokens_per_s": float(gpt_report["tokens_per_second"]),
            "eval_tokens_per_s": float(recomputed["eval_tokens_per_s"]),
            "latency_ms_per_batch": float(recomputed["latency_ms_per_batch"]),
            "rss_after_bytes": float(recomputed["rss_after_bytes"] or 0),
        },
        loss_curve=gpt_report["history"],
        subjective_notes=SubjectiveQualityNote(
            run_id="phase3-gpt5m-shakespeare",
            prompt_set_version=PROMPT_SET_VERSION,
            summary="Word salad as expected at 5.03M params and 0.93 epoch.",
            coherence_note="Captures short English-like function words, not coherent clauses.",
            limitations="Trained from scratch on CPU only; short context (128 tokens).",
        ).to_dict(),
        artifacts={
            "checkpoint": "checkpoints/shakespeare-gpt5m/step-000405.pt",
            "report": "checkpoints/shakespeare-gpt5m/report.json",
        },
    )

    lora_loss_final = float(lora_report["final_loss"])
    lora_run = RunRecord(
        run_id="phase4-smollm2-360m-lora-cpu",
        name="SmolLM2-360M LoRA CPU (r=4, 6 steps)",
        model_type="pretrained_lora",
        config=lora_report["config"],
        dataset_version="tinyshakespeare-971a2b0d5ff5",
        tokenizer_version="HuggingFaceTB/SmolLM2-360M",
        env=lora_report["runtime_env"],
        device=str(lora_report["runtime_env"].get("device", "cpu")),
        duration_s=float(lora_report["elapsed_s"]),
        metrics={
            "train_loss": lora_loss_final,
            "initial_loss": float(lora_report["initial_loss"]),
            "train_perplexity": perplexity_from_loss(lora_loss_final),
            "trainable_pct": float(lora_report["param_report"]["trainable_pct"]),
            "tokens_per_s": float(lora_report["tokens_per_s"]),
        },
        loss_curve=lora_report["history"],
        subjective_notes=SubjectiveQualityNote(
            run_id="phase4-smollm2-360m-lora-cpu",
            prompt_set_version=PROMPT_SET_VERSION,
            summary="Pretrained fluency preserved; LoRA shifted 1/3 greedy completions.",
            coherence_note="On 'To be, or not to be:' shifted to Shakespeare phrasing.",
            limitations="Only 6 CPU optimizer steps (768 tokens); not a full fine-tune.",
        ).to_dict(),
        artifacts={
            "adapter": "model_registry/adapters/smollm2-360m-lora-cpu",
            "report": "experiments/smollm2-360m-lora-cpu/report.json",
            "comparison": "experiments/smollm2-360m-lora-cpu/comparison.json",
        },
    )

    try:
        import mlflow  # noqa: F401

        use_mlflow = True
    except ImportError:
        use_mlflow = False

    saved_gpt = registry.log_run(gpt_run, use_mlflow=use_mlflow)
    saved_lora = registry.log_run(lora_run, use_mlflow=use_mlflow)
    comparison = registry.compare_runs(saved_gpt.run_id, saved_lora.run_id)
    comparison["checkpoint_recomputation"] = recomputed

    out_path = PROJECT_ROOT / "experiments" / "phase5_comparison.json"
    out_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    summary = {
        "mlflow_enabled": use_mlflow,
        "runs_logged": [saved_gpt.run_id, saved_lora.run_id],
        "mlflow_run_ids": {
            saved_gpt.run_id: saved_gpt.mlflow_run_id,
            saved_lora.run_id: saved_lora.mlflow_run_id,
        },
        "logged_val_loss": logged_val,
        "recomputed_val_cross_entropy": recomputed["val_cross_entropy"],
        "val_loss_abs_diff": round(val_diff, 6),
        "recomputed_val_perplexity": recomputed["val_perplexity"],
        "eval_tokens_per_s": recomputed["eval_tokens_per_s"],
        "comparison_file": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
