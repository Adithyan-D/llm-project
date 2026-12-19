"""Service layer bridging FastAPI endpoints to real backend/ml modules."""

from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import torch
from sqlalchemy.orm import Session, sessionmaker

from ml.evaluation import ExperimentRegistry, measure_process_rss_bytes
from ml.finetuning import (
    MODEL_CATALOG,
    find_cached_models,
    load_lora_adapter,
    load_pretrained_and_tokenizer,
)
from ml.models.config import GPTConfig
from ml.models.generation import GenerationConfig, generate
from ml.models.gpt import GPT
from ml.quantization import find_llama_cli, list_gguf_models, unavailable_techniques_report
from ml.tokenization.tokenizer import BPETokenizer
from ml.training.checkpoint import load_checkpoint
from ml.training.safety import available_memory_bytes

from ..core.config import Settings
from ..db.models import DatasetEntry, ModelEntry, RunEntry, TokenizerEntry


class FoundryService:
    """Thread-safe local ML service owning at most one loaded model in RAM."""

    def __init__(self, settings: Settings, session_factory: sessionmaker[Session]) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_id: str | None = None
        self._loaded_source: str | None = None
        self._loaded_adapter: str | None = None
        self._registry = ExperimentRegistry(settings.registry_path)

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded_id

    def get_system_info(self) -> dict[str, Any]:
        free_disk = shutil.disk_usage(self.settings.project_root).free
        avail_ram = available_memory_bytes()
        rss = measure_process_rss_bytes()
        return {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_count": os.cpu_count() or 1,
            "torch_num_threads": torch.get_num_threads(),
            "free_disk_bytes": free_disk,
            "available_ram_bytes": avail_ram,
            "process_rss_bytes": rss,
            "loaded_model": self._loaded_id,
            "loaded_source": self._loaded_source,
            "loaded_adapter": self._loaded_adapter,
            "project_root": str(self.settings.project_root),
            "unavailable_techniques": unavailable_techniques_report(),
        }

    def list_models(self) -> dict[str, Any]:
        hf_models = [m.to_dict() for m in find_cached_models(self.settings.hf_cache_dir)]
        checkpoints: list[dict[str, Any]] = []
        if self.settings.checkpoints_dir.is_dir():
            for run_dir in sorted(self.settings.checkpoints_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                latest = run_dir / "latest.json"
                report = run_dir / "report.json"
                pt_files = sorted(run_dir.glob("*.pt"))
                if not pt_files:
                    continue
                info: dict[str, Any] = {
                    "model_id": run_dir.name,
                    "source": "gpt_checkpoint",
                    "path": str(pt_files[-1]),
                    "checkpoints": [p.name for p in pt_files],
                    "size_bytes": pt_files[-1].stat().st_size,
                    "has_latest": latest.is_file(),
                    "has_report": report.is_file(),
                }
                checkpoints.append(info)

        adapters: list[dict[str, Any]] = []
        if self.settings.adapters_dir.is_dir():
            for adir in sorted(self.settings.adapters_dir.iterdir()):
                if adir.is_dir() and (adir / "adapter_config.json").is_file():
                    size = sum(p.stat().st_size for p in adir.rglob("*") if p.is_file())
                    meta_file = adir / "run_metadata.json"
                    meta = (
                        json.loads(meta_file.read_text(encoding="utf-8"))
                        if meta_file.is_file()
                        else {}
                    )
                    adapters.append(
                        {
                            "name": adir.name,
                            "path": str(adir),
                            "size_bytes": size,
                            "base_model": meta.get("config", {}).get("model_id"),
                            "trainable_pct": meta.get("param_report", {}).get("trainable_pct"),
                        }
                    )

        self._sync_models_db(hf_models, checkpoints)
        return {
            "loaded_model": self._loaded_id,
            "loaded_source": self._loaded_source,
            "loaded_adapter": self._loaded_adapter,
            "hf_cached_models": hf_models,
            "gpt_checkpoints": checkpoints,
            "lora_adapters": adapters,
            "gguf_models": list_gguf_models(),
            "llama_cli_found": str(find_llama_cli()) if find_llama_cli() else None,
            "catalog": {
                k: {
                    "approx_params_millions": v.approx_params_millions,
                    "approx_download_gb": v.approx_download_gb,
                    "recommended_env": v.recommended_env,
                }
                for k, v in MODEL_CATALOG.items()
            },
        }

    def list_datasets(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if self.settings.datasets_dir.is_dir():
            for ddir in sorted(self.settings.datasets_dir.iterdir()):
                if not ddir.is_dir():
                    continue
                meta_path = ddir / "meta.json"
                meta = (
                    json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
                )
                size = sum(p.stat().st_size for p in ddir.rglob("*") if p.is_file())
                results.append(
                    {
                        "name": ddir.name,
                        "path": str(ddir),
                        "size_bytes": size,
                        "meta": meta,
                    }
                )
        with self.session_factory() as session:
            for item in results:
                existing = session.query(DatasetEntry).filter_by(name=item["name"]).first()
                if existing is None:
                    session.add(
                        DatasetEntry(
                            name=item["name"],
                            path=item["path"],
                            size_bytes=item["size_bytes"],
                        )
                    )
            session.commit()
        return results

    def list_tokenizers(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if self.settings.tokenizers_dir.is_dir():
            for tdir in sorted(self.settings.tokenizers_dir.iterdir()):
                if not tdir.is_dir():
                    continue
                report_path = tdir / "report.json"
                report = (
                    json.loads(report_path.read_text(encoding="utf-8"))
                    if report_path.is_file()
                    else {}
                )
                vocab_size = report.get("vocab_size")
                results.append(
                    {
                        "name": tdir.name,
                        "path": str(tdir),
                        "vocab_size": vocab_size,
                        "report": report,
                    }
                )
        with self.session_factory() as session:
            for item in results:
                existing = session.query(TokenizerEntry).filter_by(name=item["name"]).first()
                if existing is None:
                    session.add(
                        TokenizerEntry(
                            name=item["name"],
                            path=item["path"],
                            vocab_size=item["vocab_size"],
                        )
                    )
            session.commit()
        return results

    def list_experiments(self) -> dict[str, Any]:
        runs = [r.to_dict() for r in self._registry.list_runs()]
        with self.session_factory() as session:
            for r in runs:
                existing = session.query(RunEntry).filter_by(run_id=r["run_id"]).first()
                if existing is None:
                    session.add(
                        RunEntry(
                            run_id=r["run_id"],
                            name=r["name"],
                            model_type=r["model_type"],
                            device=r["device"],
                            duration_s=float(r["duration_s"]),
                            dataset_version=r["dataset_version"],
                            tokenizer_version=r["tokenizer_version"],
                            mlflow_run_id=r.get("mlflow_run_id"),
                            metrics_json=json.dumps(r["metrics"]),
                        )
                    )
            session.commit()
        return {
            "runs": runs,
            "count": len(runs),
            "mlflow_db_exists": (self.settings.experiments_dir / "mlflow.db").is_file(),
        }

    def compare_runs(self, run_id_a: str, run_id_b: str) -> dict[str, Any]:
        return self._registry.compare_runs(run_id_a, run_id_b)

    def get_evaluation_artifacts(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, filename in (
            ("phase5_comparison", "phase5_comparison.json"),
            ("phase6_quantization", "phase6_quantization.json"),
            ("lora_comparison", "smollm2-360m-lora-cpu/comparison.json"),
        ):
            path = self.settings.experiments_dir / filename
            if path.is_file():
                payload[key] = json.loads(path.read_text(encoding="utf-8"))
            else:
                payload[key] = None
        return payload

    def load_model(
        self,
        model_id: str,
        *,
        source: str = "hf",
        adapter_path: str | None = None,
        local_files_only: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._unload_locked()
            t0 = time.perf_counter()
            if source == "hf":
                model, tokenizer = load_pretrained_and_tokenizer(
                    model_id,
                    cache_dir=self.settings.hf_cache_dir,
                    local_files_only=local_files_only,
                    dtype="float32",
                    device="cpu",
                )
                if adapter_path:
                    model = load_lora_adapter(model, adapter_path, is_trainable=False)
                self._model = model
                self._tokenizer = tokenizer
                self._loaded_id = model_id
                self._loaded_source = "hf"
                self._loaded_adapter = adapter_path
            elif source == "gpt_checkpoint":
                ckpt_dir = self.settings.checkpoints_dir / model_id
                if ckpt_dir.is_dir():
                    pts = sorted(ckpt_dir.glob("*.pt"))
                    if not pts:
                        raise FileNotFoundError(f"no .pt checkpoints in {ckpt_dir}")
                    ckpt_path = pts[-1]
                else:
                    ckpt_path = Path(model_id)
                if not ckpt_path.is_file():
                    raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
                raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cfg = GPTConfig.from_dict(raw["model_config"])
                model = GPT(cfg)
                load_checkpoint(ckpt_path, model=model, optimizer=None, restore_rng=False)
                model.eval()
                tok_path = self.settings.project_root / raw["training_config"]["tokenizer_path"]
                tokenizer = BPETokenizer.load(tok_path)
                self._model = model
                self._tokenizer = tokenizer
                self._loaded_id = model_id
                self._loaded_source = "gpt_checkpoint"
                self._loaded_adapter = None
            else:
                raise ValueError(f"unsupported source: {source}")

            elapsed_s = time.perf_counter() - t0
            return {
                "loaded_model": self._loaded_id,
                "source": self._loaded_source,
                "adapter_path": self._loaded_adapter,
                "load_time_s": round(elapsed_s, 4),
                "rss_bytes": measure_process_rss_bytes(),
            }

    def unload_model(self) -> dict[str, Any]:
        with self._lock:
            prev = self._loaded_id
            self._unload_locked()
            return {"unloaded": prev, "rss_bytes": measure_process_rss_bytes()}

    def _unload_locked(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded_id = None
        self._loaded_source = None
        self._loaded_adapter = None
        gc.collect()

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        with self._lock:
            if self._model is None or self._tokenizer is None:
                raise RuntimeError("No model is currently loaded. Call POST /models/load first.")
            t0 = time.perf_counter()
            if self._loaded_source == "hf":
                encoded = self._tokenizer(prompt, return_tensors="pt")
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
                pad_id = (
                    self._tokenizer.pad_token_id
                    if self._tokenizer.pad_token_id is not None
                    else self._tokenizer.eos_token_id
                )
                do_sample = temperature > 0.0
                if do_sample:
                    torch.manual_seed(seed)
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": pad_id,
                    "repetition_penalty": repetition_penalty,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_k"] = top_k
                    gen_kwargs["top_p"] = top_p
                out_ids = self._model.generate(**gen_kwargs)
                prompt_tokens = int(input_ids.shape[1])
                comp_ids = out_ids[0, prompt_tokens:]
                completion = self._tokenizer.decode(comp_ids, skip_special_tokens=True)
                full_text = self._tokenizer.decode(out_ids[0], skip_special_tokens=True)
                gen_tokens = int(comp_ids.numel())
            else:
                prompt_ids = self._tokenizer.encode(prompt)
                cfg = GenerationConfig(
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k if top_k > 0 else None,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seed=seed,
                )
                idx = torch.tensor([prompt_ids], dtype=torch.long)
                out_tensor = generate(self._model, idx, cfg)
                out_ids = out_tensor[0].tolist()
                prompt_tokens = len(prompt_ids)
                comp_ids = out_ids[prompt_tokens:]
                completion = self._tokenizer.decode(comp_ids)
                full_text = self._tokenizer.decode(out_ids)
                gen_tokens = len(comp_ids)

            elapsed_s = time.perf_counter() - t0
            tok_per_s = (gen_tokens / elapsed_s) if elapsed_s > 0 else 0.0
            return {
                "model_id": str(self._loaded_id),
                "source": str(self._loaded_source),
                "prompt": prompt,
                "completion": completion,
                "full_text": full_text,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": gen_tokens,
                "elapsed_s": round(elapsed_s, 4),
                "tokens_per_s": round(tok_per_s, 2),
                "device": "cpu",
            }

    def _sync_models_db(
        self,
        hf_models: list[dict[str, Any]],
        checkpoints: list[dict[str, Any]],
    ) -> None:
        with self.session_factory() as session:
            for item in hf_models:
                if session.query(ModelEntry).filter_by(model_id=item["repo_id"]).first() is None:
                    session.add(
                        ModelEntry(
                            model_id=item["repo_id"],
                            source="hf",
                            path=item["cache_path"],
                            size_bytes=int(item["total_bytes"]),
                            has_weights=bool(item["has_weights"]),
                        )
                    )
            for item in checkpoints:
                if session.query(ModelEntry).filter_by(model_id=item["model_id"]).first() is None:
                    session.add(
                        ModelEntry(
                            model_id=item["model_id"],
                            source="gpt_checkpoint",
                            path=item["path"],
                            size_bytes=int(item["size_bytes"]),
                            has_weights=True,
                        )
                    )
            session.commit()


__all__ = ["FoundryService"]
