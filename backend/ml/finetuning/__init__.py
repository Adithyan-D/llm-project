"""Phase 4 — Pretrained Hugging Face model loading, inspection, and LoRA fine-tuning."""

from .cache import (
    DEFAULT_ADAPTERS_DIR,
    DEFAULT_EXPERIMENTS_DIR,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_MODEL_REGISTRY,
    CachedHFModel,
    configure_hf_cache,
    find_cached_models,
    inspect_local_model_dir,
)
from .guard import (
    MODEL_CATALOG,
    DownloadGuardResult,
    InsufficientDiskError,
    ModelPolicyError,
    ModelSpec,
    check_model_budget,
    estimate_model_memory_bytes,
)
from .inspect import (
    ModelInspectionReport,
    count_parameters,
    inspect_config_dict,
    inspect_model,
    load_pretrained_and_tokenizer,
    smoke_test_inference,
)
from .lora import (
    LoRAConfig,
    ParameterReport,
    apply_lora,
    discover_lora_target_modules,
    load_lora_adapter,
    save_lora_adapter,
    trainable_parameter_report,
)
from .trainer import (
    LoRATrainResult,
    capture_runtime_env,
    compare_base_vs_tuned,
    train_lora,
)

__all__ = [
    "DEFAULT_ADAPTERS_DIR",
    "DEFAULT_EXPERIMENTS_DIR",
    "DEFAULT_HF_CACHE_DIR",
    "DEFAULT_MODEL_REGISTRY",
    "MODEL_CATALOG",
    "CachedHFModel",
    "DownloadGuardResult",
    "InsufficientDiskError",
    "LoRAConfig",
    "LoRATrainResult",
    "ModelInspectionReport",
    "ModelPolicyError",
    "ModelSpec",
    "ParameterReport",
    "apply_lora",
    "capture_runtime_env",
    "check_model_budget",
    "compare_base_vs_tuned",
    "configure_hf_cache",
    "count_parameters",
    "discover_lora_target_modules",
    "estimate_model_memory_bytes",
    "find_cached_models",
    "inspect_config_dict",
    "inspect_local_model_dir",
    "inspect_model",
    "load_lora_adapter",
    "load_pretrained_and_tokenizer",
    "save_lora_adapter",
    "smoke_test_inference",
    "train_lora",
    "trainable_parameter_report",
]
