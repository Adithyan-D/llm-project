"""Pydantic API schemas with strict input validation (Phase 7)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LoadModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=256)
    source: str = Field(default="hf", pattern="^(hf|gpt_checkpoint)$")
    adapter_path: str | None = Field(default=None, max_length=512)
    local_files_only: bool = True


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=24, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)
    seed: int = Field(default=42, ge=0)


class GenerateResponse(BaseModel):
    model_id: str
    source: str
    prompt: str
    completion: str
    full_text: str
    prompt_tokens: int
    generated_tokens: int
    elapsed_s: float
    tokens_per_s: float
    device: str


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    loaded_model: str | None


class CompareRunsRequest(BaseModel):
    run_id_a: str = Field(..., min_length=1)
    run_id_b: str = Field(..., min_length=1)


class GenericMessageResponse(BaseModel):
    status: str
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "CompareRunsRequest",
    "GenerateRequest",
    "GenerateResponse",
    "GenericMessageResponse",
    "HealthResponse",
    "LoadModelRequest",
]
