# Phase 7 — FastAPI Backend & React Dashboard

## 1. Backend (`backend/app/`)

- **Settings:** `backend/app/core/config.py` (all stores inside `C:\LLM_Platform`).
- **Database:** `backend/app/db/models.py` (SQLAlchemy + SQLite `experiments/foundry.db` with `models`, `experiments`, `datasets`, `tokenizers`, and `runs` tables).
- **Schemas:** `backend/app/schemas/api.py` (Pydantic validation on all payloads).
- **Service layer:** `backend/app/services/foundry_service.py` (thread-safe, single loaded model in RAM, bridges directly to `ml.finetuning`, `ml.models`, `ml.tokenization`, `ml.evaluation`, and `ml.quantization`).
- **Endpoints (`/api` prefix):**
  - `GET /api/health`
  - `GET /api/system`
  - `GET /api/models`, `POST /api/models/load`, `POST /api/models/unload`
  - `POST /api/generate` (real CPU generation with measured latency and tokens/s; returns `409` if no model loaded)
  - `GET /api/experiments`, `POST /api/experiments/compare`
  - `GET /api/evaluation`
  - `GET /api/datasets`, `GET /api/tokenizers`

Run locally:
```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

## 2. Frontend (`frontend/`)

React 18 + TypeScript + Vite 6 + Tailwind CSS v4 dashboard with **12 sections**:
Overview, Datasets, Tokenizers, Architecture, Training Studio, Models & Registry,
LoRA Fine-Tuning, Experiments (SVG loss curves), Evaluation, Quantization,
Inference Playground (real load/unload + generation + measured tok/s), and System Information.

All values are read live from `/api/*` — zero simulated ML results.

Build verified:
```powershell
Set-Location frontend
npm.cmd run build
```
Output: `dist/index.html` (`0.45 kB`), `dist/assets/index-*.css` (`14.29 kB`),
`dist/assets/index-*.js` (`167.01 kB`).
