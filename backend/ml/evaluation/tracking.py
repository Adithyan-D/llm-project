"""Local MLflow + JSON experiment registry and run comparison (Phase 5)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DEFAULT_MLFLOW_DB = DEFAULT_EXPERIMENTS_DIR / "mlflow.db"
DEFAULT_MLFLOW_ARTIFACTS = DEFAULT_EXPERIMENTS_DIR / "mlruns"
DEFAULT_REGISTRY_FILE = DEFAULT_EXPERIMENTS_DIR / "registry.json"


@dataclass(frozen=True)
class RunRecord:
    """Structured record for one reproducible experiment run.

    Quantitative ``metrics`` and qualitative ``subjective_notes`` are stored
    in separate fields so they are never conflated in comparisons or UI views.
    """

    run_id: str
    name: str
    model_type: str
    config: dict[str, Any]
    dataset_version: str
    tokenizer_version: str
    env: dict[str, Any]
    device: str
    duration_s: float
    metrics: dict[str, float]
    loss_curve: list[dict[str, Any]] = field(default_factory=list)
    subjective_notes: dict[str, Any] = field(default_factory=dict)
    mlflow_run_id: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RunRecord:
        return cls(**payload)


def configure_mlflow(
    *,
    db_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    experiment_name: str = "llm-foundry",
) -> dict[str, str]:
    """Configure MLflow to use a local SQLite store inside ``experiments/``."""
    db = Path(db_path) if db_path is not None else DEFAULT_MLFLOW_DB
    artifacts = Path(artifact_dir) if artifact_dir is not None else DEFAULT_MLFLOW_ARTIFACTS
    db.parent.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{db.resolve().as_posix()}"
    artifact_uri = artifacts.resolve().as_uri()
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        exp_id = mlflow.create_experiment(experiment_name, artifact_location=artifact_uri)
    else:
        exp_id = existing.experiment_id
    mlflow.set_experiment(experiment_name)
    return {
        "tracking_uri": tracking_uri,
        "artifact_uri": artifact_uri,
        "experiment_id": str(exp_id),
        "experiment_name": experiment_name,
    }


def _flatten_params(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in data.items():
        full_key = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            out.update(_flatten_params(value, full_key))
        else:
            text = str(value)
            out[full_key] = text[:240]
    return out


class ExperimentRegistry:
    """Persistent local registry backed by JSON (and optionally MLflow)."""

    def __init__(self, registry_path: str | Path | None = None) -> None:
        self.path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_all(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write_all(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def log_run(
        self,
        record: RunRecord,
        *,
        use_mlflow: bool = False,
        mlflow_db_path: str | Path | None = None,
        mlflow_artifact_dir: str | Path | None = None,
        experiment_name: str = "llm-foundry",
    ) -> RunRecord:
        """Persist a run record locally and optionally mirror it to MLflow."""
        mlflow_run_id = record.mlflow_run_id
        if use_mlflow:
            import mlflow

            configure_mlflow(
                db_path=mlflow_db_path,
                artifact_dir=mlflow_artifact_dir,
                experiment_name=experiment_name,
            )
            with mlflow.start_run(run_name=record.name) as active:
                mlflow_run_id = active.info.run_id
                mlflow.set_tags(
                    {
                        "foundry.run_id": record.run_id,
                        "foundry.model_type": record.model_type,
                        "foundry.device": record.device,
                        "foundry.dataset_version": record.dataset_version,
                        "foundry.tokenizer_version": record.tokenizer_version,
                    }
                )
                params = _flatten_params(record.config)
                params["device"] = record.device
                params["dataset_version"] = record.dataset_version
                params["tokenizer_version"] = record.tokenizer_version
                # MLflow caps batch param logging at 100 entries.
                items = list(params.items())
                for start in range(0, len(items), 100):
                    mlflow.log_params(dict(items[start : start + 100]))

                numeric_metrics = {
                    k: float(v) for k, v in record.metrics.items() if isinstance(v, (int, float))
                }
                numeric_metrics["duration_s"] = float(record.duration_s)
                mlflow.log_metrics(numeric_metrics)

                for point in record.loss_curve:
                    step = int(point.get("step", 0))
                    step_metrics: dict[str, float] = {}
                    for mkey in ("train_loss", "val_loss", "loss", "lr", "tokens_per_s"):
                        val = point.get(mkey)
                        if isinstance(val, (int, float)):
                            step_metrics[f"curve_{mkey}"] = float(val)
                    if step_metrics:
                        mlflow.log_metrics(step_metrics, step=step)

                if record.subjective_notes:
                    mlflow.set_tag(
                        "foundry.subjective_notes",
                        json.dumps(record.subjective_notes)[:4500],
                    )

        saved = RunRecord(
            run_id=record.run_id,
            name=record.name,
            model_type=record.model_type,
            config=record.config,
            dataset_version=record.dataset_version,
            tokenizer_version=record.tokenizer_version,
            env=record.env,
            device=record.device,
            duration_s=record.duration_s,
            metrics=record.metrics,
            loss_curve=record.loss_curve,
            subjective_notes=record.subjective_notes,
            mlflow_run_id=mlflow_run_id,
            artifacts=record.artifacts,
        )
        data = self._read_all()
        data[saved.run_id] = saved.to_dict()
        self._write_all(data)
        return saved

    def list_runs(self) -> list[RunRecord]:
        data = self._read_all()
        return [RunRecord.from_dict(item) for item in data.values()]

    def get_run(self, run_id: str) -> RunRecord:
        data = self._read_all()
        if run_id not in data:
            raise KeyError(f"run not found: {run_id}")
        return RunRecord.from_dict(data[run_id])

    def compare_runs(self, run_id_a: str, run_id_b: str) -> dict[str, Any]:
        """Compare two stored runs side-by-side (quantitative vs subjective separated)."""
        a = self.get_run(run_id_a)
        b = self.get_run(run_id_b)
        all_keys = sorted(set(a.metrics) | set(b.metrics))
        metric_table: dict[str, dict[str, float | None]] = {}
        for key in all_keys:
            va = a.metrics.get(key)
            vb = b.metrics.get(key)
            delta = (vb - va) if (va is not None and vb is not None) else None
            metric_table[key] = {
                a.run_id: va,
                b.run_id: vb,
                "delta_b_minus_a": round(delta, 6) if delta is not None else None,
            }

        return {
            "runs": {
                a.run_id: {
                    "name": a.name,
                    "model_type": a.model_type,
                    "device": a.device,
                    "dataset_version": a.dataset_version,
                    "tokenizer_version": a.tokenizer_version,
                    "duration_s": a.duration_s,
                    "mlflow_run_id": a.mlflow_run_id,
                },
                b.run_id: {
                    "name": b.name,
                    "model_type": b.model_type,
                    "device": b.device,
                    "dataset_version": b.dataset_version,
                    "tokenizer_version": b.tokenizer_version,
                    "duration_s": b.duration_s,
                    "mlflow_run_id": b.mlflow_run_id,
                },
            },
            "quantitative_metrics": metric_table,
            "subjective_notes": {
                a.run_id: a.subjective_notes,
                b.run_id: b.subjective_notes,
            },
            "loss_curves": {
                a.run_id: a.loss_curve,
                b.run_id: b.loss_curve,
            },
        }


__all__ = [
    "DEFAULT_EXPERIMENTS_DIR",
    "DEFAULT_MLFLOW_ARTIFACTS",
    "DEFAULT_MLFLOW_DB",
    "DEFAULT_REGISTRY_FILE",
    "ExperimentRegistry",
    "RunRecord",
    "configure_mlflow",
]
