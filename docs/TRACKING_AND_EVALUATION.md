# Phase 5 — Experiment Tracking & Evaluation

All tracking stays local inside `experiments/`:
- MLflow SQLite tracking store: `experiments/mlflow.db`
- MLflow artifact store: `experiments/mlruns/`
- Structured JSON registry: `experiments/registry.json`
- Run comparison export: `experiments/phase5_comparison.json`

## 1. Registered Runs

| Run ID | Model Type | Device | MLflow Run ID | Dataset / Tokenizer |
|---|---|---|---|---|
| `phase3-gpt5m-shakespeare` | `from_scratch_gpt` | `cpu` | `6258098c0f024496bf369f6c98d2c768` | `tinyshakespeare-971a2b0d5ff5` / `tinyshakespeare-bpe-1024` |
| `phase4-smollm2-360m-lora-cpu` | `pretrained_lora` | `cpu` | `6997e8c9dbdd4173aeb855531b090f0f` | `tinyshakespeare-971a2b0d5ff5` / `HuggingFaceTB/SmolLM2-360M` |

## 2. Checkpoint Recomputation Proof

Command:
```powershell
.venv\Scripts\python.exe scripts\track_and_evaluate.py
```

Reloading `checkpoints/shakespeare-gpt5m/step-000405.pt` and evaluating on the
same 10 fixed validation windows (`evaluation_batches`):

| Metric | Value |
|---|---:|
| Logged `final_val_loss` | `3.52066` |
| Recomputed `val_cross_entropy` | **`3.52066`** |
| Absolute difference | **`0.0`** |
| Recomputed `val_perplexity` | **`33.806727`** |
| Eval throughput | **`2,271.15 tok/s`** |

## 3. Separation of Quantitative Metrics vs Subjective Notes

`RunRecord` stores `metrics: dict[str, float]` separately from
`subjective_notes: dict[str, Any]` (`SubjectiveQualityNote`), and
`compare_runs()` outputs separate `quantitative_metrics`, `subjective_notes`,
and `loss_curves` blocks. Prompt set version: `shakespeare-eval-v1`.
