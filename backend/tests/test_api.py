"""Phase 7 API & integration tests using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(sqlite_path=tmp_path / "foundry.db")
    return TestClient(create_app(cfg))


def test_health_and_system_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["loaded_model"] is None

    sys_res = client.get("/api/system")
    assert sys_res.status_code == 200
    sys_body = sys_res.json()
    assert sys_body["cuda_available"] is False
    assert sys_body["free_disk_bytes"] > 0
    assert isinstance(sys_body["unavailable_techniques"], list)


def test_list_endpoints_return_real_local_inventory(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    models = client.get("/api/models")
    assert models.status_code == 200
    mdata = models.json()
    assert "hf_cached_models" in mdata
    assert "gpt_checkpoints" in mdata
    assert "lora_adapters" in mdata

    ds = client.get("/api/datasets")
    assert ds.status_code == 200
    assert isinstance(ds.json(), list)

    toks = client.get("/api/tokenizers")
    assert toks.status_code == 200
    assert isinstance(toks.json(), list)

    exps = client.get("/api/experiments")
    assert exps.status_code == 200
    assert "runs" in exps.json()

    evals = client.get("/api/evaluation")
    assert evals.status_code == 200
    assert "phase5_comparison" in evals.json()


def test_generate_without_loaded_model_returns_409(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.post("/api/generate", json={"prompt": "Hello", "max_new_tokens": 8})
    assert res.status_code == 409
    assert "No model is currently loaded" in res.json()["detail"]


def test_generate_validation_rejects_bad_input(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.post("/api/generate", json={"prompt": "", "max_new_tokens": 9999})
    assert res.status_code == 422


def test_load_and_generate_real_gpt_checkpoint(tmp_path: Path) -> None:
    ckpt_dir = Path("checkpoints/shakespeare-gpt5m")
    if not ckpt_dir.is_dir():
        pytest.skip("shakespeare-gpt5m checkpoint not present")
    client = _make_client(tmp_path)
    load_res = client.post(
        "/api/models/load",
        json={"model_id": "shakespeare-gpt5m", "source": "gpt_checkpoint"},
    )
    assert load_res.status_code == 200
    assert load_res.json()["data"]["loaded_model"] == "shakespeare-gpt5m"

    gen_res = client.post(
        "/api/generate",
        json={"prompt": "ROMEO:", "max_new_tokens": 8, "temperature": 0.0},
    )
    assert gen_res.status_code == 200
    gen = gen_res.json()
    assert gen["generated_tokens"] == 8
    assert gen["tokens_per_s"] > 0
    assert gen["device"] == "cpu"

    unload_res = client.post("/api/models/unload")
    assert unload_res.status_code == 200
    assert unload_res.json()["data"]["unloaded"] == "shakespeare-gpt5m"
