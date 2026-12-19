"""Phase 5 unit tests: evaluation metrics, prompt set, registry, and MLflow."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from ml.evaluation import (
    EVAL_PROMPTS,
    FIXED_GENERATION_PARAMS,
    PROMPT_SET_VERSION,
    ExperimentRegistry,
    RunRecord,
    SubjectiveQualityNote,
    compute_sequence_loss,
    perplexity_from_loss,
)


def test_perplexity_from_loss() -> None:
    assert math.isclose(perplexity_from_loss(0.0), 1.0, rel_tol=1e-6)
    assert math.isclose(perplexity_from_loss(math.log(10.0)), 10.0, rel_tol=1e-5)
    assert math.isfinite(perplexity_from_loss(88.0))
    with pytest.raises(ValueError):
        perplexity_from_loss(-1.0)


def test_compute_sequence_loss_matches_cross_entropy() -> None:
    logits = torch.zeros(2, 4, 5)
    targets = torch.tensor([[0, 1, 2, 3], [4, 3, 2, 1]])
    loss = compute_sequence_loss(logits, targets)
    assert math.isclose(loss, math.log(5.0), rel_tol=1e-5)


def test_prompt_set_and_subjective_note_separation() -> None:
    assert PROMPT_SET_VERSION == "shakespeare-eval-v1"
    assert len(EVAL_PROMPTS) >= 3
    assert FIXED_GENERATION_PARAMS["do_sample"] is False
    note = SubjectiveQualityNote(
        run_id="r1",
        prompt_set_version=PROMPT_SET_VERSION,
        summary="short test note",
        coherence_note="n/a",
        limitations="unit test",
    )
    assert "summary" in note.to_dict()


def test_registry_logs_and_compares_two_runs(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "registry.json")
    run_a = RunRecord(
        run_id="run-a",
        name="Run A",
        model_type="from_scratch_gpt",
        config={"lr": 6e-4},
        dataset_version="ds-v1",
        tokenizer_version="tok-v1",
        env={"torch": "2.15.0+cpu"},
        device="cpu",
        duration_s=10.0,
        metrics={"val_loss": 3.5, "tokens_per_s": 1200.0},
        loss_curve=[{"step": 1, "val_loss": 3.5}],
        subjective_notes={"summary": "baseline"},
    )
    run_b = RunRecord(
        run_id="run-b",
        name="Run B",
        model_type="pretrained_lora",
        config={"lr": 5e-4},
        dataset_version="ds-v1",
        tokenizer_version="tok-v2",
        env={"torch": "2.15.0+cpu"},
        device="cpu",
        duration_s=20.0,
        metrics={"val_loss": 3.1, "tokens_per_s": 25.0},
        loss_curve=[{"step": 1, "val_loss": 3.1}],
        subjective_notes={"summary": "improved"},
    )
    registry.log_run(run_a, use_mlflow=False)
    registry.log_run(run_b, use_mlflow=False)

    listed = registry.list_runs()
    assert len(listed) == 2
    comp = registry.compare_runs("run-a", "run-b")
    assert comp["quantitative_metrics"]["val_loss"]["delta_b_minus_a"] == -0.4
    assert comp["subjective_notes"]["run-a"]["summary"] == "baseline"
    assert "summary" not in comp["quantitative_metrics"]


def test_registry_mlflow_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    registry = ExperimentRegistry(tmp_path / "registry.json")
    run = RunRecord(
        run_id="mlflow-test-1",
        name="MLflow Test",
        model_type="test",
        config={"lr": 0.001, "nested": {"r": 4}},
        dataset_version="ds-v1",
        tokenizer_version="tok-v1",
        env={"torch": "2.15.0+cpu"},
        device="cpu",
        duration_s=1.2,
        metrics={"val_loss": 2.5},
        loss_curve=[{"step": 1, "train_loss": 2.8}, {"step": 2, "train_loss": 2.5}],
        subjective_notes={"summary": "clean"},
    )
    saved = registry.log_run(
        run,
        use_mlflow=True,
        mlflow_db_path=tmp_path / "mlflow.db",
        mlflow_artifact_dir=tmp_path / "mlruns",
        experiment_name="test-exp",
    )
    assert saved.mlflow_run_id is not None
    assert (tmp_path / "mlflow.db").is_file()
