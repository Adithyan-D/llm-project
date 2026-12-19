"""FastAPI REST endpoints for LLM Foundry (Phase 7)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from ..schemas.api import (
    CompareRunsRequest,
    GenerateRequest,
    GenerateResponse,
    GenericMessageResponse,
    HealthResponse,
    LoadModelRequest,
)
from ..services.foundry_service import FoundryService

router = APIRouter()


def _service(request: Request) -> FoundryService:
    return request.app.state.service


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    svc = _service(request)
    return HealthResponse(
        status="ok",
        app=svc.settings.app_name,
        version=svc.settings.version,
        loaded_model=svc.loaded_model_id,
    )


@router.get("/system")
def system_info(request: Request) -> dict:
    return _service(request).get_system_info()


@router.get("/models")
def list_models(request: Request) -> dict:
    return _service(request).list_models()


@router.post("/models/load", response_model=GenericMessageResponse)
def load_model(payload: LoadModelRequest, request: Request) -> GenericMessageResponse:
    try:
        data = _service(request).load_model(
            payload.model_id,
            source=payload.source,
            adapter_path=payload.adapter_path,
            local_files_only=payload.local_files_only,
        )
        return GenericMessageResponse(status="ok", detail="Model loaded", data=data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc


@router.post("/models/unload", response_model=GenericMessageResponse)
def unload_model(request: Request) -> GenericMessageResponse:
    data = _service(request).unload_model()
    return GenericMessageResponse(status="ok", detail="Model unloaded", data=data)


@router.post("/generate", response_model=GenerateResponse)
def generate_endpoint(payload: GenerateRequest, request: Request) -> GenerateResponse:
    try:
        result = _service(request).generate_text(
            payload.prompt,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_k=payload.top_k,
            top_p=payload.top_p,
            repetition_penalty=payload.repetition_penalty,
            seed=payload.seed,
        )
        return GenerateResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@router.get("/experiments")
def list_experiments(request: Request) -> dict:
    return _service(request).list_experiments()


@router.post("/experiments/compare")
def compare_experiments(payload: CompareRunsRequest, request: Request) -> dict:
    try:
        return _service(request).compare_runs(payload.run_id_a, payload.run_id_b)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/evaluation")
def get_evaluation(request: Request) -> dict:
    return _service(request).get_evaluation_artifacts()


@router.get("/datasets")
def list_datasets(request: Request) -> list[dict]:
    return _service(request).list_datasets()


@router.get("/tokenizers")
def list_tokenizers(request: Request) -> list[dict]:
    return _service(request).list_tokenizers()


__all__ = ["router"]
