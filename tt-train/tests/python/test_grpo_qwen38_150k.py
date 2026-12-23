# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host and Blackhole device tests for Qwen 3.8 hybrid sync GRPO (#69964) and 150k chunked loss (#69966)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import ttml
import ttnn
from datasets import Dataset
from safetensors.torch import load_file as load_safetensors_torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from ttml.common.config import DeviceConfig
from ttml.modules.lora import LoraConfig, LoraModel
from ttml.trainers.grpo_trainer import (
    GRPOConfig,
    GRPOTrainer,
    RolloutBatch,
    chunked_grpo_loss_and_backward,
    chunked_ref_nlog_probs,
    estimate_qwen38_150k_galaxy_memory,
    export_peft_adapter,
    resolve_lora_target_modules,
)
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_ref_hf_dict


_BASE_CFG = dict(
    epsilon=0.2,
    per_device_train_batch_size=2,
    num_iterations=1,
    gradient_accumulation_steps=1,
    logging_steps=1,
    output_dir="/tmp/grpo_qwen38_test",
    checkpointing=False,
    checkpoint_interval=1,
    prompts_to_train=4,
    temperature=0.0,
    max_completion_length=4,
    num_generations=2,
    warmup_steps=1,
    rollout_backend="ttml_in_process_sync",
)


def _cfg(**overrides: Any) -> GRPOConfig:
    return GRPOConfig(**{**_BASE_CFG, **overrides})


# ---------------------------------------------------------------------------
# Host unit tests (#69964 & #69966)
# ---------------------------------------------------------------------------


def test_qwen38_lora_target_resolution():
    all_targets = resolve_lora_target_modules("qwen38", "all-linear")
    assert all_targets == [
        r"self_attn\.q_proj$",
        r"self_attn\.k_proj$",
        r"self_attn\.v_proj$",
        r"self_attn\.o_proj$",
        r"linear_attn\.in_proj_qkv$",
        r"linear_attn\.in_proj_z$",
        r"linear_attn\.out_proj$",
        r"mlp\.gate_proj$",
        r"mlp\.up_proj$",
        r"mlp\.down_proj$",
    ]

    mixer_only = resolve_lora_target_modules("qwen38", ["q_proj", "o_proj", "in_proj_qkv", "out_proj"])
    assert mixer_only == [
        r"self_attn\.q_proj$",
        r"self_attn\.o_proj$",
        r"linear_attn\.in_proj_qkv$",
        r"linear_attn\.out_proj$",
    ]


def test_loss_chunk_size_config_validation():
    assert _cfg().loss_chunk_size is None
    assert _cfg(loss_chunk_size=32).loss_chunk_size == 32
    assert _cfg(loss_chunk_size=1024).loss_chunk_size == 1024

    for bad in (0, -32, 48, True, "1024"):
        with pytest.raises(ValueError, match="loss_chunk_size"):
            _cfg(loss_chunk_size=bad)  # type: ignore[arg-type]


def test_qwen38_150k_galaxy_memory_budget():
    budget = estimate_qwen38_150k_galaxy_memory(
        seq_len=150_000,
        tp=4,
        cp=8,
        lora_rank=32,
        loss_chunk_size=1024,
        include_mlp_lora=True,
        chip_dram_gb=32.0,
    )
    assert budget.fits, f"Expected 150k Qwen3.8-27B to fit on 32-chip BH Galaxy, got {budget}"
    assert budget.headroom_gb > 5.0
    assert budget.chunked_logits_gb < 0.5
    assert budget.unchunked_logits_gb > 6.0  # >18x larger than chunked!

    # Without CP (cp=1), unchunked logits alone exceed 32 GB/chip
    no_cp = estimate_qwen38_150k_galaxy_memory(seq_len=150_000, tp=4, cp=1, loss_chunk_size=1024)
    assert no_cp.unchunked_logits_gb > 50.0


# ---------------------------------------------------------------------------
# Device helpers & Blackhole HW verification tests
# ---------------------------------------------------------------------------


def _build_tiny_tokenizer(out_dir: Path, vocab_size: int = 128) -> Path:
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    raw_tok.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tok.save_pretrained(out_dir)
    return out_dir


def _build_tiny_hf_qwen3_dir(root: Path, seed: int = 77) -> Path:
    torch.manual_seed(seed)
    hf_dir = root / "hf_qwen3"
    _build_tiny_tokenizer(hf_dir, vocab_size=128)
    hf_cfg = AutoConfig.for_model(
        "qwen3",
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        attention_bias=False,
    )
    hf_model = AutoModelForCausalLM.from_config(hf_cfg).to(torch.bfloat16)
    hf_model.save_pretrained(hf_dir)
    return hf_dir


def _ensure_single_device_mesh(monkeypatch, device_cfg: DeviceConfig) -> Any:
    from ttml.trainers.grpo_trainer import grpo_ttml_model

    if ttml.maybe_mesh() is None:
        ttml.close_device_mesh()
        mesh = grpo_ttml_model.build_mesh(device_cfg)
        ttml.open_device_mesh(mesh, None, 1)
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    monkeypatch.setattr(grpo_ttml_model, "open_device", lambda *args, **kwargs: dev)
    return dev


@pytest.mark.requires_device
def test_chunked_grpo_loss_matches_unchunked_on_device(monkeypatch, tmp_path: Path):
    """Exact logprob + gradient parity between unchunked GRPO loss and token-chunked recomputed GRPO loss on Blackhole."""
    hf_dir = _build_tiny_hf_qwen3_dir(tmp_path)
    device_cfg = DeviceConfig({"mesh_shape": [1, 1], "enable_ddp": False, "enable_tp": False})
    _ensure_single_device_mesh(monkeypatch, device_cfg)

    peft_cfg = LoraConfig(
        rank=4,
        alpha=8.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def _make_trainer(loss_chunk_size):
        np.random.seed(123)
        torch.manual_seed(123)
        ttml.init.manual_seed(123)
        cfg = GRPOConfig(
            epsilon=0.2,
            epsilon_high=0.28,
            loss_type="token_mean",
            kl_coef=0.05,
            ratio_mask_min=0.5,
            ratio_mask_max=2.0,
            loss_chunk_size=loss_chunk_size,
            per_device_train_batch_size=2,
            num_iterations=1,
            gradient_accumulation_steps=1,
            logging_steps=1,
            output_dir=str(tmp_path / f"chunk_{loss_chunk_size}"),
            checkpointing=False,
            checkpoint_interval=1,
            prompts_to_train=2,
            temperature=1.0,
            max_completion_length=32,
            num_generations=2,
            warmup_steps=1,
            rollout_backend="ttml_in_process_sync",
            peft_config=peft_cfg,
            disable_default_monitor=True,
        )
        return GRPOTrainer(
            SimpleNamespace(model_type="qwen3", max_sequence_length=128, runner_type="default"),
            device_cfg,
            str(hf_dir),
            lambda: Dataset.from_dict({"prompt": ["tok5 tok6 tok7", "tok8 tok9 tok10"]}),
            cfg,
            reward_func=lambda completions, **kw: [1.0, 0.0],
            optimizer_dict={"type": "AdamW", "lr": 1e-3, "weight_decay": 0.0},
        )

    # Give non-zero lora_B so KL != 0 and gradients flow through lora_A too
    def _perturb_lora_b(model: Any) -> None:
        rng = np.random.default_rng(42)
        for name, param in model.parameters().items():
            if "lora_B" in name:
                shape = tuple(int(d) for d in param.shape())
                arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
                param.set_value(
                    ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
                )

    t_unchunked = _make_trainer(None)
    _perturb_lora_b(t_unchunked.model)
    t_chunked = _make_trainer(32)
    _perturb_lora_b(t_chunked.model)

    # Build a 64-token sequence (2 chunks of 32)
    rng = np.random.default_rng(99)
    prompts = [rng.integers(3, 120, size=32).tolist(), rng.integers(3, 120, size=32).tolist()]
    completions = [rng.integers(3, 120, size=32).tolist(), rng.integers(3, 120, size=32).tolist()]
    logprobs = rng.uniform(-5.5, -4.0, size=(2, 32)).astype(np.float32)
    batch = RolloutBatch(weight_version=0, prompts=prompts, completions=completions, logprobs=logprobs)
    adv = np.array([1.0, -1.0], dtype=np.float32)

    grads_u: Dict[str, np.ndarray] = {}
    grads_c: Dict[str, np.ndarray] = {}

    class _GradCapture:
        def __init__(self, sink: Dict[str, np.ndarray]):
            self._sink = sink

        def on_before_optimizer_step(self, trainer: Any) -> None:
            for k, p in trainer.model.parameters().items():
                if p.get_requires_grad():
                    self._sink[k] = ttnn.to_torch(p.get_grad()).float().numpy().copy()

    t_unchunked.callbacks.append(_GradCapture(grads_u))
    t_chunked.callbacks.append(_GradCapture(grads_c))

    t_unchunked._optimize(batch, adv)
    t_unchunked._apply_gradients()
    weights_u = {
        k: ttnn.to_torch(p.get_value()).float().numpy().copy()
        for k, p in t_unchunked.model.parameters().items()
        if p.get_requires_grad()
    }

    t_chunked._optimize(batch, adv)
    t_chunked._apply_gradients()
    weights_c = {
        k: ttnn.to_torch(p.get_value()).float().numpy().copy()
        for k, p in t_chunked.model.parameters().items()
        if p.get_requires_grad()
    }

    # Metrics match
    for key in ("kl_mean", "clip_frac", "ratio_masked_frac", "logprob_mismatch_mean"):
        np.testing.assert_allclose(
            t_chunked.metrics[key],
            t_unchunked.metrics[key],
            rtol=1e-3,
            atol=1e-3,
            err_msg=f"Metric {key} mismatch between chunked and unchunked GRPO loss",
        )
    assert t_chunked.metrics["kl_mean"] > 0.0

    # Every trainable LoRA gradient AND updated weight matches tightly!
    assert len(grads_u) > 0
    assert set(grads_c.keys()) == set(grads_u.keys())
    max_grad_diff = 0.0
    max_grad_norm = 0.0
    for k in grads_u:
        diff = float(np.max(np.abs(grads_c[k] - grads_u[k])))
        max_grad_diff = max(max_grad_diff, diff)
        max_grad_norm = max(max_grad_norm, float(np.max(np.abs(grads_u[k]))))
        np.testing.assert_allclose(
            grads_c[k],
            grads_u[k],
            rtol=2e-2,
            atol=5e-3,
            err_msg=f"Chunked vs unchunked gradient mismatch on {k} (max_diff={diff:.6f})",
        )
        np.testing.assert_allclose(
            weights_c[k],
            weights_u[k],
            rtol=2e-2,
            atol=5e-3,
            err_msg=f"Chunked vs unchunked updated weight mismatch on {k}",
        )
    assert max_grad_norm > 0.0, "Expected non-zero gradients"
    print(
        f"[PASS] chunked_grpo_loss (chunk=32 over S=64) matched unchunked: "
        f"max_grad_norm={max_grad_norm:.6f}, max_grad_diff={max_grad_diff:.6f}"
    )


@pytest.mark.requires_device
def test_qwen38_hybrid_sync_grpo_and_peft_export_on_device(monkeypatch, tmp_path: Path):
    """End-to-end Blackhole test of Qwen 3.8 hybrid (3 DeltaNet + 1 Gated Attention) sync GRPO + LoRA + PEFT + chunked loss."""
    if not all(hasattr(ttml.ops.unary, op) for op in ("sigmoid", "cumsum", "l2_norm", "softplus", "shift_along_dim")):
        pytest.skip(
            "Current _ttml.so build predates Qwen3.8 unary ops (sigmoid/cumsum/l2_norm/softplus/shift_along_dim)"
        )

    from ttml.models.qwen38 import Qwen38Config, Qwen38Transformer

    tok_dir = _build_tiny_tokenizer(tmp_path / "qwen38_tok", vocab_size=128)
    device_cfg = DeviceConfig({"mesh_shape": [1, 1], "enable_ddp": False, "enable_tp": False})
    _ensure_single_device_mesh(monkeypatch, device_cfg)

    q38_cfg = Qwen38Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,  # 3 Gated DeltaNet + 1 Gated Attention
        vocab_size=128,
        max_position_embeddings=128,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        attn_output_gate=True,
        partial_rotary_factor=0.5,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        delta_chunk_size=16,
        delta_rule_impl="composite",
        conv_impl="composite",
        recompute_layers=True,
    )

    peft_cfg = LoraConfig(
        rank=4,
        alpha=8.0,
        target_modules="all-linear",  # type: ignore[arg-type]
    )
    grpo_cfg = GRPOConfig(
        epsilon=0.2,
        epsilon_high=0.28,
        loss_type="token_mean",
        kl_coef=0.01,
        loss_chunk_size=32,
        per_device_train_batch_size=2,
        num_iterations=1,
        gradient_accumulation_steps=1,
        logging_steps=1,
        output_dir=str(tmp_path / "qwen38_grpo_out"),
        checkpointing=True,
        checkpoint_interval=2,
        prompts_to_train=4,
        temperature=0.0,
        max_completion_length=4,
        num_generations=2,
        warmup_steps=1,
        rollout_backend="ttml_in_process_sync",
        peft_config=peft_cfg,
    )

    tf_cfg = SimpleNamespace(
        model_type="qwen38",
        qwen38_config=q38_cfg,
        load_pretrained_weights=False,
    )
    t0 = time.perf_counter()
    trainer = GRPOTrainer(
        tf_cfg,
        device_cfg,
        str(tok_dir),
        lambda: Dataset.from_dict({"prompt": [f"tok{10 + i} tok{20 + i} tok{30 + i}" for i in range(4)]}),
        grpo_cfg,
        reward_func=lambda completions, **kw: [float(len(c.split())) + 0.1 * idx for idx, c in enumerate(completions)],
        optimizer_dict={"type": "AdamW", "lr": 1e-3, "weight_decay": 0.0},
    )
    assert isinstance(trainer.model, LoraModel)
    assert isinstance(trainer.model.model, Qwen38Transformer)
    trainer.train()
    elapsed = time.perf_counter() - t0
    assert trainer.global_step == 2

    # Verify merged rollout weight export & PEFT adapter export covering BOTH DeltaNet and Attention!
    merged = weights_ref_hf_dict(trainer.model)
    assert "model.layers.0.linear_attn.in_proj_qkv.weight" in merged
    assert "model.layers.3.self_attn.q_proj.weight" in merged

    peft_dir = tmp_path / "qwen38_grpo_out" / "checkpoints" / "grpo_step_2" / "peft_adapter"
    assert (peft_dir / "adapter_config.json").is_file()
    adapter_cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    assert "in_proj_qkv" in adapter_cfg["target_modules"]
    assert "q_proj" in adapter_cfg["target_modules"]
    assert "gate_proj" in adapter_cfg["target_modules"]
    peft_tensors = load_safetensors_torch(str(peft_dir / "adapter_model.safetensors"))
    assert "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight" in peft_tensors
    assert "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight" in peft_tensors
    print(
        f"[PASS] Qwen3.8 hybrid sync GRPO (2 steps) completed in {elapsed:.2f}s with {len(peft_tensors)} PEFT tensors"
    )
