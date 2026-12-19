# LLM Foundry — Architecture & Reproducibility Guide

## 1. System Architecture

```mermaid
flowchart LR
    Data["datasets/raw & processed"] --> Tok["From-scratch BPE Tokenizer"]
    Tok --> Train["Pretraining Engine (GPT-2/5M)"]
    Train --> Ckpt["checkpoints/"]
    HF["model_registry/hf_cache (SmolLM2-360M)"] --> LoRA["LoRA Fine-Tuning (peft)"]
    LoRA --> Adapters["model_registry/adapters/"]
    Ckpt --> Eval["Evaluation & MLflow SQLite"]
    Adapters --> Eval
    HF --> Quant["Quantization Benchmarks (FP32/FP16/INT8)"]
    Eval --> API["FastAPI Backend + SQLite"]
    Quant --> API
    Ckpt --> API
    HF --> API
    API --> UI["React + TS + Vite Dashboard"]
```

## 2. Reproducible Commands

### A. Pretrain GPT-5M from scratch (Phase 3)
```powershell
.venv\Scripts\python.exe scripts\train_gpt.py --config configs\training\pretrain-gpt5m-shakespeare.json
```

### B. Inspect & LoRA fine-tune SmolLM2-360M on CPU (Phase 4)
```powershell
$env:HF_HUB_DISABLE_XET="1"
.venv\Scripts\python.exe scripts\inspect_hf_model.py --model HuggingFaceTB/SmolLM2-360M --smoke-test
.venv\Scripts\python.exe scripts\train_lora.py --config configs\lora\smollm2-360m-cpu.json --local-files-only
```

### C. Track runs & recompute checkpoint metrics (Phase 5)
```powershell
.venv\Scripts\python.exe scripts\track_and_evaluate.py
```

### D. CPU Quantization trade-off benchmark (Phase 6)
```powershell
.venv\Scripts\python.exe scripts\bench_quantization.py --model HuggingFaceTB/SmolLM2-360M --local-files-only
```

### E. Run Backend + Dashboard (Phase 7)
```powershell
# Terminal 1 (API)
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2 (Frontend)
Set-Location frontend
npm.cmd run dev
```

## 3. Hardware Baseline & Honest Limitations

- **CPU:** Intel i7-1165G7 (4C/8T), 16 GB RAM, Windows 11, **no CUDA GPU**.
- **From-scratch GPT-5M:** Trained 405 steps (0.93 epoch on Tiny Shakespeare); val loss dropped `3.9425 -> 3.5207`, but outputs are word salad as expected at 5M params.
- **LoRA on CPU:** Reduced 6-step run (`r=4`, 819.2K trainable params = `0.226%`) proves end-to-end training, saving, reloading, and output shift (`1/3` greedy prompts changed). Primary free-GPU templates are committed in `configs/lora/*-gpu.json`.
- **Quantization:** Dynamic INT8 (`-61.9%` size) and FP16-CPU (`-50.0%` size) are slower than FP32 on this CPU (`3.26` / `3.30` vs `5.46 tok/s`), and dynamic INT8 shifted output text.
- **CUDA-only tools:** `bitsandbytes`, GPTQ, AWQ, and FlashAttention-2 are unavailable on this host. `llama.cpp` / GGUF inference requires placing a prebuilt `llama-cli.exe` binary and `.gguf` file under `model_registry/gguf/`.
