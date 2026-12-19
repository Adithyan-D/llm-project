"""Phase 6 unit tests: quantization helpers, size measurement, and GGUF runner."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ml.quantization import (
    find_llama_cli,
    list_gguf_models,
    measure_state_dict_bytes,
    quantize_model_dynamic_int8,
    run_llama_cpp_inference,
    unavailable_techniques_report,
)


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 128)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(128, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def test_dynamic_int8_reduces_serialized_size() -> None:
    model = _TinyMLP().eval()
    fp32_bytes = measure_state_dict_bytes(model)
    qmodel = quantize_model_dynamic_int8(model)
    q_bytes = measure_state_dict_bytes(qmodel)
    x = torch.randn(2, 64)
    out = qmodel(x)
    assert out.shape == (2, 32)
    assert torch.isfinite(out).all()
    assert q_bytes < fp32_bytes


def test_unavailable_techniques_report_is_explicit() -> None:
    report = unavailable_techniques_report()
    assert len(report) >= 3
    assert all("technique" in item and "reason" in item for item in report)


def test_gguf_discovery_and_missing_binary_error(tmp_path: Path) -> None:
    assert list_gguf_models(tmp_path) == []
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"gguf")
    listed = list_gguf_models(tmp_path)
    assert len(listed) == 1 and listed[0]["name"] == "model.gguf"
    assert find_llama_cli(tmp_path) is None
    res = run_llama_cpp_inference(fake_gguf, "hello", binary_path=tmp_path / "missing.exe")
    assert res["available"] is False
