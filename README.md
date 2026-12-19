# LLM Foundry

A local-first LLM engineering platform covering the full lifecycle end to end —
dataset pipeline, from-scratch byte-level BPE tokenizer, from-scratch GPT
transformer, pretraining with exact resume, pretrained HF model inspection +
LoRA fine-tuning, MLflow experiment tracking & evaluation, CPU quantization
benchmarks, FastAPI + SQLite backend, and a 12-section React dashboard.

**Status:** All phases (0–8) complete and verified on CPU-only hardware
(i7-1165G7, 4C/8T, 16 GB RAM, Windows 11, `torch 2.15.0+cpu`).

## What Was Built vs Downloaded vs Trained

| Component | Source | Verified Result |
|---|---|---|
| Byte-level BPE tokenizer (`BPE-1024`) | **Built & trained here** | 768 merges, 1,025 vocab, lossless round-trip |
| GPT-2M / GPT-5M transformer | **Built from scratch** | 2,001,216 / 5,034,240 params, causal SDPA, tied LM head |
| `shakespeare-gpt5m` checkpoint | **Trained here (CPU)** | 405 steps, 414,720 tokens; val loss `3.9425 → 3.52066` (ppl `33.81`); exact resume verified |
| `HuggingFaceTB/SmolLM2-360M` | **Downloaded (HF Hub)** | 361,821,120 params, 727 MB disk, `4.62–5.46 tok/s` FP32 CPU |
| `smollm2-360m-lora-cpu` adapter | **Fine-tuned here (CPU)** | 819,200 trainable (`0.225899%`), loss `5.6702 → 5.4276`, reloaded adapter changed `1/3` greedy outputs |
| MLflow + Evaluation | **Built here** | SQLite store (`experiments/mlflow.db`), recomputed val loss diff **`0.0`** |
| Quantization trade-offs | **Measured here (CPU)** | FP32 `1.35 GiB` (`5.46 tok/s`), FP16 `-50.0%` (`3.30 tok/s`), INT8 `-61.9%` (`3.26 tok/s`, output drift) |
| FastAPI + React Dashboard | **Built here** | Real `/api/generate` + live metrics across 12 UI sections (no simulated results) |

## Quickstart

```powershell
# 1. Python environment (3.12 required for ML wheels)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 2. Verify environment & test suite
.venv\Scripts\python.exe scripts\check_env.py
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .

# 3. Start backend API
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# 4. Start dashboard (separate terminal)
Set-Location frontend
npm.cmd install
npm.cmd run dev
```

## Documentation

- Plan & benchmark log: [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)
- Architecture & reproducibility guide: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Environment audit: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)
- Dataset & BPE tokenizer: [`docs/DATASET_AND_TOKENIZER.md`](docs/DATASET_AND_TOKENIZER.md)
- From-scratch GPT transformer: [`docs/TRANSFORMER.md`](docs/TRANSFORMER.md)
- Pretraining & checkpoint resume: [`docs/TRAINING.md`](docs/TRAINING.md)
- Pretrained models & LoRA: [`docs/PRETRAINED_AND_LORA.md`](docs/PRETRAINED_AND_LORA.md)
- MLflow tracking & evaluation: [`docs/TRACKING_AND_EVALUATION.md`](docs/TRACKING_AND_EVALUATION.md)
- Quantization benchmarks: [`docs/QUANTIZATION.md`](docs/QUANTIZATION.md)
- Backend API & dashboard: [`docs/BACKEND_AND_DASHBOARD.md`](docs/BACKEND_AND_DASHBOARD.md)

## Rules This Project Follows

- No fabricated metrics, no hardcoded results, no claiming downloads were trainings.
- Every completed item in the plan is backed by a test or measured benchmark.
- Large data, model weights, adapters, databases, and `node_modules/` never enter Git.

## License

MIT — see [`LICENSE`](LICENSE).
