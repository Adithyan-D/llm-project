# Phase 6 — Quantization & Optimized Inference

Measured on i7-1165G7 (4C/8T, 16 GB RAM, CPU-only `torch 2.15.0+cpu`, 8 threads).
Model: `HuggingFaceTB/SmolLM2-360M`. Prompt: `"To be, or not to be:"`, greedy 20 tokens.

Command:
```powershell
.venv\Scripts\python.exe scripts\bench_quantization.py --model HuggingFaceTB/SmolLM2-360M --local-files-only
```

## 1. Trade-Off Table

| Config | Backend | State Dict Size | Size vs FP32 | Convert / Load (s) | Latency (s) | tok/s | Output Quality Observation |
|---|---|---:|---:|---:|---:|---:|---|
| `fp32` | `pytorch-cpu` | `1,447,398,651 B` (1.35 GiB) | 100.0% | 44.8759 | **3.6613** | **5.46** | `" that is the question.\n\nThe question is, whether this body, which is now\n\n"` |
| `fp16-cpu` | `pytorch-cpu-fp16` | `723,756,411 B` (690.2 MiB) | **50.0%** | 1.0512 | 6.0698 | 3.30 | Exact match to FP32 |
| `dynamic-int8` | `torch.ao.quantization-cpu` | `551,041,013 B` (525.5 MiB) | **38.1%** | 15.4128 | 6.1341 | 3.26 | Drifted: `" the problem of the man who is not to be\" (2006: 11"` |

**Key takeaway:** On this CPU, dynamic INT8 and FP16 reduce serialized checkpoint
size substantially (61.9% and 50.0%), but **both are slower than FP32** during
decode (`3.26` / `3.30` vs `5.46 tok/s`) due to lack of native CPU FP16/INT8
kernels and dynamic activation quantization overhead. Note that `process RSS`
rose from `1.73 GiB` (FP32 baseline) to `~4.2 GiB` during the same process
because `copy.deepcopy(model)` retained the FP32 model alongside quantized copies.

## 2. Unavailable & Optional Techniques

| Technique | Status | Reason |
|---|---|---|
| `bitsandbytes` 4/8-bit (NF4, `LLM.int8()`) | Unavailable | No CUDA GPU; no Windows CPU-only support (ADR A3). |
| GPTQ / AWQ / FlashAttention-2 | Unavailable | Requires NVIDIA CUDA kernels. |
| `llama.cpp` / GGUF prebuilt binary | Optional external binary | No prebuilt `llama-cli.exe` or `.gguf` model currently in `model_registry/gguf/` (ADR A4). Wrapper implemented in `backend/ml/quantization/gguf_runner.py`. |
| OpenVINO / Intel Iris Xe iGPU | Optional not installed | Deferred optional experiment (ADR A8). |

## 3. Deprecation Note

PyTorch `2.15.0+cpu` emits a deprecation warning on `torch.quantize_per_tensor` /
`torch.qint8` inside `torch.ao.quantization.quantize_dynamic`, indicating future
removal in favor of newer quantization APIs.
