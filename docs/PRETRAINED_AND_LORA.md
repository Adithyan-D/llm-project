# Phase 4 — Pretrained Models & LoRA Fine-Tuning

All numbers below were measured on this machine (i7-1165G7, 4C/8T, 16 GB RAM,
CPU-only `torch 2.15.0+cpu`, Python 3.12.10). No CUDA GPU is attached; GPU
configs are provided as ready-to-run templates for Colab/Kaggle.

## 1. Cache Containment & Local Discovery

`backend/ml/finetuning/cache.py` enforces project-local caching:

- `HF_HOME` = `model_registry/hf_cache`
- `HF_HUB_CACHE` = `model_registry/hf_cache/hub`
- `HF_DATASETS_CACHE` = `model_registry/hf_cache/datasets`

Paths outside `C:\LLM_Platform` are rejected unless `allow_external=True` is
passed explicitly. `find_cached_models()` distinguishes full checkpoints
(`has_weights=true`) from tokenizer-only cache entries (such as the Phase 1
`gpt2` tokenizer).

> **Note on downloads:** Hugging Face's default `hf-xet` client failed with a
> CAS reconstruction error (`cas-server.xethub.hf.co`) on this network. Setting
> `HF_HUB_DISABLE_XET=1` switches to standard HTTPS download and succeeded.

## 2. Download & Memory Guard

`backend/ml/finetuning/guard.py` defines a curated catalog (`MODEL_CATALOG`)
and checks three constraints before any download or load:

| Model | Params (approx) | Download (approx) | Policy |
|---|---:|---:|---|
| `HuggingFaceTB/SmolLM2-360M` | 360M | 0.75 GB | `local_or_cloud` |
| `Qwen/Qwen2.5-0.5B` | 494M | 1.0 GB | `local_or_cloud` |
| `Qwen/Qwen2.5-1.5B` | 1540M | 3.1 GB | `cloud` only (refused locally) |
| `gpt2` | 124M | 0.55 GB | `local_or_cloud` |

`check_model_budget()` verified `HuggingFaceTB/SmolLM2-360M` before download:

- Free disk: 135.2 GiB (`145,126,563,840 B`)
- Available RAM at check time: 6.39 GiB (`6,859,481,088 B`)
- Estimated LoRA RAM: 2.01 GiB (`2,160,000,000 B`)
- Outcome: `allowed: true`

## 3. Model Inspection & Smoke Test

Command:
```powershell
$env:HF_HUB_DISABLE_XET="1"
.venv\Scripts\python.exe scripts\inspect_hf_model.py --model HuggingFaceTB/SmolLM2-360M --smoke-test --prompt "To be, or not to be:" --max-new-tokens 20
```

Measured facts:

| Field | Value |
|---|---|
| Architecture | `LlamaForCausalLM` (`model_type: llama`) |
| Parameters | `361,821,120` |
| Layers / Hidden / Heads | 32 / 960 / 15 |
| Vocab / Context | 49,152 / 8,192 |
| In-memory FP32 tensors | `1,447,284,480 B` (1.35 GiB) |
| Disk cache size | `727,051,810 B` (693.4 MiB, `model.safetensors`) |
| Snapshot | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` |
| Inference smoke test | 20 tokens in `4.326 s` (`4.62 tok/s`, greedy CPU) |

Smoke-test output:
- Prompt: `"To be, or not to be:"`
- Completion: `" that is the question.\n\nThe question is, whether this body, which is now\n\n"`

## 4. LoRA Fine-Tuning & Reload Verification (CPU, reduced config)

Config: `configs/lora/smollm2-360m-cpu.json` (`r=4`, `alpha=8`, `dropout=0.05`,
`batch_size=1`, `grad_accum_steps=2`, `max_steps=6`, `max_seq_len=64`,
`lr=5e-4`, `device="cpu"`, `num_threads=8`, seed `42`).

Command:
```powershell
.venv\Scripts\python.exe scripts\train_lora.py --config configs\lora\smollm2-360m-cpu.json --local-files-only
```

### Parameter Breakdown

| Metric | Value |
|---|---|
| Target modules (auto-discovered) | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Base frozen | `true` (`361,821,120` params) |
| Trainable LoRA params | `819,200` |
| Total params (with adapter) | `362,640,320` |
| Trainable % | **`0.225899%`** |
| Adapter weights on disk | `3,310,128 B` (3.16 MiB, `adapter_model.safetensors`) |

### Training Loss & Throughput

6 optimizer steps × 128 tokens = **768 tokens** in **38.2625 s** (**20.07 tok/s**).

| Step | Loss | LR | Step time (s) |
|---:|---:|---:|---:|
| 1 | 5.670248 | 0.00050000 | 6.6896 |
| 2 | 5.702456 | 0.00045703 | 6.5662 |
| 3 | 5.518196 | 0.00034453 | 6.3960 |
| 4 | 5.840858 | 0.00020547 | 6.0168 |
| 5 | 5.771317 | 0.00009297 | 6.4004 |
| 6 | 5.427611 | 0.00005000 | 6.1903 |

Artifacts saved (gitignored):
- Adapter: `model_registry/adapters/smollm2-360m-lora-cpu/`
- Experiment logs: `experiments/smollm2-360m-lora-cpu/` (`report.json`, `train_log.jsonl`, `comparison.json`)

### Independent Reload: Base vs LoRA-Tuned Comparison

Both models were loaded fresh from disk; the saved adapter was reloaded via
`PeftModel.from_pretrained`. Greedy decoding (`max_new_tokens=20`):

| Prompt | Changed? | Max Logit Delta | Base Completion | Tuned Completion |
|---|---|---:|---|---|
| `"To be, or not to be:"` | **Yes** | `0.788212` | `" that is the question.\n\nThe question is, whether this body, which is now\n\n"` | `" that is the question.\n\nThe question is, whether 'tis nobler in the mind to"` |
| `"Friends, Romans, countrymen,"` | No | `0.898335` | `"\nI am come to destroy your death.\n\nI am come to destroy your death.\n"` | `"\nI am come to destroy your death.\n\nI am come to destroy your death.\n"` |
| `"What light through yonder window"` | No | `0.395697` | `" breaks?\n\nThe light through yonder window breaks.\n\nThe light through yonder window"` | `" breaks?\n\nThe light through yonder window breaks.\n\nThe light through yonder window"` |

All 3 prompts show non-zero logit deltas, and 1 of 3 changes greedy token output
after only 6 CPU steps. This proves the adapter is trained, persisted, reloaded,
and active — it is not presented as a full-quality fine-tune.

## 5. Free-GPU Templates & Remaining Cloud Work

Ready-to-run CUDA templates are committed under `configs/lora/`:
- `configs/lora/smollm2-360m-gpu.json` (`r=16`, `batch_size=8`, `max_steps=200`, `bfloat16`)
- `configs/lora/qwen2.5-0.5b-gpu.json` (`r=16`, `batch_size=8`, `max_steps=200`, `bfloat16`)

No cloud GPU run has been executed in this session (CPU-only machine).
