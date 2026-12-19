"""Phase 5 — Experiment tracking (MLflow + local registry) and evaluation metrics."""

from .metrics import (
    compute_sequence_loss,
    evaluate_gpt_checkpoint,
    measure_process_rss_bytes,
    perplexity_from_loss,
)
from .prompts import (
    EVAL_PROMPTS,
    FIXED_GENERATION_PARAMS,
    PROMPT_SET_VERSION,
    SubjectiveQualityNote,
)
from .tracking import (
    DEFAULT_EXPERIMENTS_DIR,
    DEFAULT_MLFLOW_ARTIFACTS,
    DEFAULT_MLFLOW_DB,
    DEFAULT_REGISTRY_FILE,
    ExperimentRegistry,
    RunRecord,
    configure_mlflow,
)

__all__ = [
    "DEFAULT_EXPERIMENTS_DIR",
    "DEFAULT_MLFLOW_ARTIFACTS",
    "DEFAULT_MLFLOW_DB",
    "DEFAULT_REGISTRY_FILE",
    "EVAL_PROMPTS",
    "FIXED_GENERATION_PARAMS",
    "PROMPT_SET_VERSION",
    "ExperimentRegistry",
    "RunRecord",
    "SubjectiveQualityNote",
    "compute_sequence_loss",
    "configure_mlflow",
    "evaluate_gpt_checkpoint",
    "measure_process_rss_bytes",
    "perplexity_from_loss",
]
