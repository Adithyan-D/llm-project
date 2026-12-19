"""Phase 4 unit tests: HF cache containment, download guard, model inspection, LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ml.finetuning import (
    DEFAULT_HF_CACHE_DIR,
    MODEL_CATALOG,
    InsufficientDiskError,
    LoRAConfig,
    ModelPolicyError,
    apply_lora,
    check_model_budget,
    compare_base_vs_tuned,
    configure_hf_cache,
    count_parameters,
    discover_lora_target_modules,
    estimate_model_memory_bytes,
    find_cached_models,
    inspect_config_dict,
    inspect_local_model_dir,
    inspect_model,
    load_lora_adapter,
    save_lora_adapter,
    train_lora,
    trainable_parameter_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _TinyLlamaLike(nn.Module):
    """Minimal causal-LM-shaped module for offline LoRA tests."""

    def __init__(self, vocab_size: int = 64, hidden: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            to_dict=lambda: {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": vocab_size,
                "max_position_embeddings": 64,
                "num_hidden_layers": 2,
                "hidden_size": hidden,
                "num_attention_heads": 4,
            },
            model_type="llama",
            use_return_dict=True,
            is_encoder_decoder=False,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: object) -> dict:
        return {"input_ids": input_ids}

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs: object,
    ) -> SimpleNamespace:
        x = self.embed_tokens(input_ids)
        h = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return SimpleNamespace(logits=logits, loss=loss)


class _DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(c) % 60) + 1 for c in text] or [1]

    def decode(self, ids: object, skip_special_tokens: bool = True) -> str:
        values = ids.tolist() if hasattr(ids, "tolist") else list(ids)  # type: ignore[arg-type]
        return "".join(chr(65 + (int(i) % 26)) for i in values)

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = torch.tensor([self.encode(text)], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def test_configure_hf_cache_stays_inside_project(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE"):
        monkeypatch.delenv(key, raising=False)
    env_map = configure_hf_cache()
    assert Path(env_map["HF_HOME"]).resolve() == DEFAULT_HF_CACHE_DIR.resolve()
    for val in env_map.values():
        p = Path(val).resolve()
        assert p == PROJECT_ROOT or PROJECT_ROOT in p.parents
        assert p.is_dir()


def test_configure_hf_cache_rejects_external_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes project root"):
        configure_hf_cache(tmp_path / "outside")


def test_find_cached_models_detects_weights_and_tokenizer_only(tmp_path: Path) -> None:
    tok_repo = tmp_path / "models--gpt2"
    (tok_repo / "snapshots" / "abc").mkdir(parents=True)
    (tok_repo / "snapshots" / "abc" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tok_repo / "blobs").mkdir()
    (tok_repo / "blobs" / "b1").write_bytes(b"1234")

    full_repo = tmp_path / "hub" / "models--org--tiny"
    (full_repo / "snapshots" / "def").mkdir(parents=True)
    (full_repo / "snapshots" / "def" / "config.json").write_text("{}", encoding="utf-8")
    (full_repo / "snapshots" / "def" / "model.safetensors").write_bytes(b"w" * 16)

    found = find_cached_models(tmp_path)
    by_id = {m.repo_id: m for m in found}
    assert set(by_id) == {"gpt2", "org/tiny"}
    assert by_id["gpt2"].has_weights is False
    assert by_id["gpt2"].has_tokenizer is True
    assert by_id["gpt2"].total_bytes == 4
    assert by_id["org/tiny"].has_weights is True
    assert by_id["org/tiny"].has_config is True


def test_inspect_local_model_dir(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"abcd")
    info = inspect_local_model_dir(tmp_path)
    assert info["has_config"] is True
    assert info["has_tokenizer"] is True
    assert info["has_weights"] is True
    assert info["total_bytes"] == 4 + 2 + 2


def test_guard_blocks_cloud_only_model() -> None:
    assert MODEL_CATALOG["Qwen/Qwen2.5-1.5B"].cloud_only is True
    with pytest.raises(ModelPolicyError):
        check_model_budget(
            "Qwen/Qwen2.5-1.5B",
            free_disk_bytes_override=100 * 1024**3,
            available_ram_bytes_override=32 * 1024**3,
        )


def test_guard_blocks_low_disk_and_low_ram() -> None:
    with pytest.raises(InsufficientDiskError, match="free disk"):
        check_model_budget(
            "HuggingFaceTB/SmolLM2-360M",
            free_disk_bytes_override=1024**3,
            available_ram_bytes_override=16 * 1024**3,
        )
    with pytest.raises(InsufficientDiskError, match="estimated lora RAM"):
        check_model_budget(
            "Qwen/Qwen2.5-0.5B",
            free_disk_bytes_override=50 * 1024**3,
            available_ram_bytes_override=1 * 1024**3,
        )


def test_guard_allows_smollm2_with_headroom() -> None:
    res = check_model_budget(
        "HuggingFaceTB/SmolLM2-360M",
        free_disk_bytes_override=50 * 1024**3,
        available_ram_bytes_override=16 * 1024**3,
    )
    assert res.allowed is True
    assert res.reasons == []
    assert estimate_model_memory_bytes(1000, dtype_bytes=4, mode="lora") == 6000


def test_inspect_config_and_model() -> None:
    cfg = inspect_config_dict(
        {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": 151936,
            "max_position_embeddings": 32768,
            "num_hidden_layers": 24,
            "hidden_size": 896,
            "num_attention_heads": 14,
        },
        model_id="Qwen/Qwen2.5-0.5B",
    )
    assert cfg["context_length"] == 32768
    assert cfg["num_layers"] == 24

    model = _TinyLlamaLike()
    total, trainable, frozen = count_parameters(model)
    assert total == trainable and frozen == 0
    report = inspect_model(model, model_id="tiny-llama")
    assert report.total_params == total
    assert report.trainable_pct == 100.0
    assert report.num_layers == 2


def test_discover_lora_targets_excludes_lm_head() -> None:
    model = _TinyLlamaLike()
    targets = discover_lora_target_modules(model)
    assert targets == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert "lm_head" not in targets
    assert "embed_tokens" not in targets


def test_lora_config_roundtrip(tmp_path: Path) -> None:
    cfg = LoRAConfig(model_id="gpt2", dataset_path="train.jsonl", target_modules=("c_attn",))
    path = cfg.save(tmp_path / "lora.json")
    loaded = LoRAConfig.load(path)
    assert loaded == cfg
    assert json.loads(path.read_text(encoding="utf-8"))["target_modules"] == ["c_attn"]


def test_lora_apply_save_reload_and_trainable_report(tmp_path: Path) -> None:
    pytest.importorskip("peft")
    base = _TinyLlamaLike()
    cfg = LoRAConfig(
        model_id="tiny", dataset_path="unused.jsonl", r=4, alpha=8, max_steps=2, warmup_steps=0
    )
    peft_model, report = apply_lora(base, cfg)
    assert report.base_frozen is True
    assert 0 < report.trainable_params < report.total_params
    assert report.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]

    rechecked = trainable_parameter_report(peft_model, target_modules=report.target_modules)
    assert rechecked.trainable_params == report.trainable_params

    adapter_dir = save_lora_adapter(peft_model, tmp_path / "adapter", metadata={"ok": True})
    assert (adapter_dir / "adapter_config.json").is_file()
    assert (adapter_dir / "run_metadata.json").is_file()

    fresh_base = _TinyLlamaLike()
    reloaded = load_lora_adapter(fresh_base, adapter_dir, is_trainable=False)
    assert reloaded is not None


def test_train_lora_end_to_end_offline(tmp_path: Path) -> None:
    pytest.importorskip("peft")
    dataset_file = tmp_path / "train.jsonl"
    rows = [{"text": f"to be or not to be sample line {i} shakespeare"} for i in range(16)]
    dataset_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = LoRAConfig(
        model_id="tiny-llama",
        dataset_path=str(dataset_file),
        out_dir=str(tmp_path / "adapter"),
        experiment_dir=str(tmp_path / "exp"),
        r=4,
        alpha=8,
        batch_size=2,
        grad_accum_steps=1,
        max_steps=4,
        max_seq_len=16,
        lr=1e-2,
        warmup_steps=1,
        seed=7,
    )
    torch.manual_seed(7)
    base_for_train = _TinyLlamaLike()
    tokenizer = _DummyTokenizer()
    _, result, param_report = train_lora(base_for_train, tokenizer, cfg)

    assert result.steps_completed == 4
    assert result.runtime_env["device"] == "cpu"
    assert param_report.base_frozen is True
    assert (tmp_path / "exp" / "report.json").is_file()
    assert (tmp_path / "exp" / "train_log.jsonl").is_file()
    assert (tmp_path / "adapter" / "adapter_config.json").is_file()

    # Check logit delta after reloading adapter on a fresh base copy.
    torch.manual_seed(7)
    base_clean = _TinyLlamaLike()
    torch.manual_seed(7)
    tuned_base = _TinyLlamaLike()
    tuned = load_lora_adapter(tuned_base, result.adapter_dir, is_trainable=False)

    ids = tokenizer("to be", return_tensors="pt")["input_ids"]
    delta = (tuned(input_ids=ids).logits - base_clean(input_ids=ids).logits).abs().max().item()
    assert delta > 0.0
    assert callable(compare_base_vs_tuned)
