# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host and device tests for model-agnostic token-chunked GRPO loss."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest
import ttml
import ttnn

from ttml.common.utils import deallocate_tensors, no_grad, run_mode
from ttml.models.llama import Llama, LlamaConfig
from ttml.models.qwen3 import Qwen3, Qwen3Config
from ttml.modules import RunMode
from ttml.modules.lora import LoraConfig, LoraModel
from ttml.parallel import TPStrategy
from ttml.trainers.grpo_trainer import (
    GRPOConfig,
    chunked_grpo_loss_and_backward,
    chunked_ref_nlog_probs,
    get_grpo_config,
    policy_nlog_probs,
    upload_micro_advantages,
)
from ttml.trainers.grpo_trainer.chunked_loss import _tensor_to_host_f32
from ttml.trainers.grpo_trainer.distributed import BatchLayout, resolve_batch_layout
from ttml.trainers.grpo_trainer.grpo_trainer import completion_weights, grpo_per_token_objective
from ttml.trainers.grpo_trainer.grpo_ttml_model import _fully_shard
from ttml.trainers.grpo_trainer.peft_export import resolve_lora_targets

_BASE_CFG = dict(
    epsilon=0.2,
    per_device_train_batch_size=2,
    num_iterations=1,
    gradient_accumulation_steps=1,
    logging_steps=1,
    output_dir="/tmp/grpo_chunked_test",
    checkpointing=False,
    checkpoint_interval=1,
    prompts_to_train=4,
    temperature=1.0,
    max_completion_length=32,
    num_generations=2,
    warmup_steps=0,
    rollout_backend="ttml_in_process_sync",
)


def _cfg(**overrides: Any) -> GRPOConfig:
    return GRPOConfig(**{**_BASE_CFG, **overrides})


# ---------------------------------------------------------------------------
# Host unit tests
# ---------------------------------------------------------------------------


def test_grpo_config_loss_chunk_size_validation(expect_error):
    assert _cfg().loss_chunk_size is None
    assert _cfg(loss_chunk_size=32).loss_chunk_size == 32
    assert _cfg(loss_chunk_size=1024).loss_chunk_size == 1024

    parsed = get_grpo_config({"training_config": {"grpo_config": {**_BASE_CFG, "loss_chunk_size": 128}}})
    assert parsed.loss_chunk_size == 128

    for bad in (0, -32, 16, 48, True, False, "64", 32.0):
        with expect_error(ValueError, "loss_chunk_size"):
            _cfg(loss_chunk_size=bad)  # type: ignore[arg-type]


def test_chunked_ref_nlog_probs_rejects_disable_adapters_without_lora(expect_error):
    plain_model = SimpleNamespace(fc=SimpleNamespace())
    inputs = np.zeros((2, 32), dtype=np.uint32)
    targets = np.zeros((2, 32), dtype=np.uint32)
    with expect_error(ValueError, "disable_adapters"):
        chunked_ref_nlog_probs(plain_model, inputs, targets, chunk_size=32, use_disable_adapters=True)


# ---------------------------------------------------------------------------
# Device test helpers
# ---------------------------------------------------------------------------


def _make_batch(
    rng: np.random.Generator,
    B: int,
    Tp: int,
    vocab_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inputs = rng.integers(0, vocab_size, size=(B, Tp), dtype=np.uint32)
    targets = rng.integers(0, vocab_size, size=(B, Tp), dtype=np.uint32)
    mask_np = np.zeros((B, Tp), dtype=np.float32)
    for row in range(B):
        start = 8 + (row % 3) * 4
        end = Tp - 4 - (row % 2) * 5
        mask_np[row, start:end] = 1.0
    old_np = rng.uniform(0.5, 4.0, size=(B, Tp)).astype(np.float32)
    old_np = np.where(mask_np > 0, old_np, np.float32(0.0))
    adv_np = rng.normal(0.0, 1.0, size=(B,)).astype(np.float32)
    return inputs, targets, mask_np, old_np, adv_np


def _single_device_layout() -> BatchLayout:
    return resolve_batch_layout()


def _wrap_lora(base: Any, targets: list[str]) -> LoraModel:
    resolved_targets, resolved_blocks = resolve_lora_targets(base, targets)
    return LoraModel(
        base, LoraConfig(rank=4, alpha=8.0, target_modules=resolved_targets, target_blocks=resolved_blocks)
    )


def _unchunked_ref_and_backward(
    model: Any,
    batch_layout: BatchLayout,
    cfg: GRPOConfig,
    inputs: np.ndarray,
    targets: np.ndarray,
    mask_np: np.ndarray,
    old_np: np.ndarray,
    adv_np: np.ndarray,
    global_len: int,
    *,
    ref_model: Any = None,
    tis_np: Optional[np.ndarray] = None,
    step_total_tokens: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run the standard (non-chunked) GRPOTrainer loss + backward path for exact comparison."""
    mapper = batch_layout.mapper
    composer = batch_layout.composer
    nlog_ref = None
    ref_np = None
    if cfg.kl_coef > 0.0:
        if ref_model is not None:
            with run_mode(ref_model, RunMode.EVAL), no_grad():
                nlog_ref = policy_nlog_probs(ref_model, inputs, targets, mapper=mapper, temperature=cfg.temperature)
        else:
            with run_mode(model, RunMode.EVAL), no_grad(), model.disable_adapters():
                nlog_ref = policy_nlog_probs(model, inputs, targets, mapper=mapper, temperature=cfg.temperature)
        nlog_ref.set_requires_grad(False)
        ref_np = _tensor_to_host_f32(nlog_ref, composer=composer)

    nlog_new = policy_nlog_probs(model, inputs, targets, mapper=mapper, temperature=cfg.temperature)
    new_np = _tensor_to_host_f32(nlog_new, composer=composer)
    new_val = nlog_new.get_value()

    adv_val = upload_micro_advantages(adv_np, mapper, batch_layout.num_shards)
    adv_ttml = ttml.autograd.create_tensor(adv_val, requires_grad=False)
    w_np = completion_weights(mask_np, loss_type=cfg.loss_type, max_completion_length=cfg.max_completion_length)
    w_t = ttml.autograd.Tensor.from_numpy(w_np, new_val.layout, new_val.dtype, mapper)
    w_t.set_requires_grad(False)
    old_t = ttml.autograd.Tensor.from_numpy(
        np.where(mask_np > 0, old_np, np.float32(0.0)), new_val.layout, new_val.dtype, mapper
    )
    old_t.set_requires_grad(False)
    tis_t = None
    if tis_np is not None:
        tis_t = ttml.autograd.Tensor.from_numpy(tis_np, new_val.layout, new_val.dtype, mapper)
        tis_t.set_requires_grad(False)

    B_local, Tp = nlog_new.shape()
    global_denom = max(float(step_total_tokens), 1.0) if cfg.loss_type == "token_mean" else float(global_len)
    per_device_denom = global_denom / float(batch_layout.grad_sync_world_size)

    weighted = grpo_per_token_objective(
        old_t,
        nlog_new,
        w_t,
        adv_ttml,
        eps=cfg.epsilon,
        eps_high=cfg.epsilon_high,
        tis_weights=tis_t,
        nlog_probs_ref=nlog_ref,
        kl_coef=cfg.kl_coef,
        kl_log_ratio_cap=cfg.kl_log_ratio_cap,
        ratio_mask_min=cfg.ratio_mask_min,
        ratio_mask_max=cfg.ratio_mask_max,
    )
    weighted_4d = ttml.ops.reshape.reshape(weighted, [1, 1, B_local, Tp])
    loss = ttml.ops.unary.mean(weighted_4d) * (-float(B_local) * float(Tp) / per_device_denom)
    loss.backward(retain_graph=False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    deallocate_tensors([loss, weighted_4d, weighted, nlog_new, nlog_ref, old_t, w_t, adv_ttml, tis_t])
    return new_np, ref_np


def _zero_grads(model: Any) -> None:
    for p in model.parameters().values():
        p.reset_grad()


def _collect_grads(model: Any, composer: Any = None) -> Dict[str, np.ndarray]:
    grads: Dict[str, np.ndarray] = {}
    for name, p in model.parameters().items():
        if not p.get_requires_grad():
            continue
        assert p.is_grad_initialized(), f"Expected gradient to be initialized on trainable parameter {name}"
        g = p.get_grad()
        arr = ttnn.to_torch(g, mesh_composer=composer) if composer is not None else ttnn.to_torch(g)
        grads[name] = arr.float().numpy().copy()
    return grads


def _assert_grad_parity(
    grads_chunked: Dict[str, np.ndarray],
    grads_ref: Dict[str, np.ndarray],
    *,
    rtol: float = 1e-2,
    atol: float = 1e-3,
    min_nonzero_max_abs: float = 1e-6,
) -> float:
    assert set(grads_chunked.keys()) == set(grads_ref.keys())
    max_abs_grad = max(float(np.max(np.abs(g))) for g in grads_ref.values())
    assert max_abs_grad > min_nonzero_max_abs, f"Gradients are unexpectedly near-zero (max_abs={max_abs_grad})"
    max_abs_diff = 0.0
    for name in grads_ref:
        diff = float(np.max(np.abs(grads_chunked[name] - grads_ref[name])))
        max_abs_diff = max(max_abs_diff, diff)
        np.testing.assert_allclose(
            grads_chunked[name],
            grads_ref[name],
            rtol=rtol,
            atol=atol,
            err_msg=f"Gradient mismatch on {name} (max_abs_diff={diff:.6g})",
        )
    return max_abs_diff


def _build_tiny_qwen3(vocab_size: int = 128, hidden_size: int = 128, max_seq_len: int = 128) -> Qwen3:
    ttml.init.manual_seed(42)
    qcfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        max_position_embeddings=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        weight_tying=ttml.models.WeightTyingType.Disabled,
    )
    return Qwen3(qcfg)


def _build_tiny_llama(
    vocab_size: int = 100,  # intentionally non-multiple of 32 to exercise padded_vocab_size path!
    hidden_size: int = 128,
    max_seq_len: int = 128,
    tp_strategy: TPStrategy = TPStrategy.NONE,
) -> Llama:
    ttml.init.manual_seed(42)
    lcfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
        attention_bias=False,
        weight_tying=ttml.models.WeightTyingType.Disabled,
        tp_strategy=tp_strategy,
    )
    return Llama(lcfg)


# ---------------------------------------------------------------------------
# Single-device parity & DRAM tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
def test_chunked_loss_qwen3_lora_tail_chunk_temp_grad_accum_parity(fresh_device_mesh):
    """Qwen3 LoRA + KL (disable_adapters) + tail chunk (Tp=96, chunk=64) + temp=0.8 + grad_accum=2 parity."""
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="chunked_qwen3_lora"):
        base = _build_tiny_qwen3(vocab_size=128, hidden_size=128, max_seq_len=128)
        model = _wrap_lora(base, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        # Non-zero lora_B so adapter delta and KL != 0
        rng = np.random.default_rng(7)
        for name, p in model.parameters().items():
            if "lora_B" in name:
                arr = rng.normal(0.0, 0.05, size=list(p.shape())).astype(np.float32)
                p.set_value(ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value())

        cfg = _cfg(
            loss_type="token_mean",
            kl_coef=0.05,
            temperature=0.8,
            epsilon=0.2,
            epsilon_high=0.28,
            gradient_accumulation_steps=2,
            loss_chunk_size=64,
        )
        layout = _single_device_layout()
        mb0 = _make_batch(rng, B=2, Tp=96, vocab_size=128)
        mb1 = _make_batch(rng, B=2, Tp=96, vocab_size=128)
        step_total_tokens = float(mb0[2].sum() + mb1[2].sum())

        # Unchunked reference across 2 microbatches (grad_accum=2)
        _zero_grads(model)
        new_ref_0, kl_ref_0 = _unchunked_ref_and_backward(
            model, layout, cfg, *mb0, global_len=4, step_total_tokens=step_total_tokens
        )
        new_ref_1, kl_ref_1 = _unchunked_ref_and_backward(
            model, layout, cfg, *mb1, global_len=4, step_total_tokens=step_total_tokens
        )
        grads_ref = _collect_grads(model)

        # Chunked path (chunk_size=64 on Tp=96 => chunks [64, 32]) across 2 microbatches
        _zero_grads(model)
        kl_chk_0 = chunked_ref_nlog_probs(
            model, mb0[0], mb0[1], chunk_size=64, temperature=cfg.temperature, use_disable_adapters=True
        )
        new_chk_0 = chunked_grpo_loss_and_backward(
            model, layout, cfg, *mb0, global_len=4, chunk_size=64, ref_np=kl_chk_0, step_total_tokens=step_total_tokens
        )
        kl_chk_1 = chunked_ref_nlog_probs(
            model, mb1[0], mb1[1], chunk_size=64, temperature=cfg.temperature, use_disable_adapters=True
        )
        new_chk_1 = chunked_grpo_loss_and_backward(
            model, layout, cfg, *mb1, global_len=4, chunk_size=64, ref_np=kl_chk_1, step_total_tokens=step_total_tokens
        )
        grads_chk = _collect_grads(model)

        np.testing.assert_allclose(kl_chk_0, kl_ref_0, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(kl_chk_1, kl_ref_1, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(new_chk_0, new_ref_0, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(new_chk_1, new_ref_1, rtol=1e-4, atol=1e-4)
        # Tight parity check: bf16 matmul/concat rounding across chunks stays well within 1e-3
        _assert_grad_parity(grads_chk, grads_ref, rtol=1e-2, atol=1e-3)


@pytest.mark.requires_device
def test_chunked_loss_dense_trainable_lm_head_per_completion_no_kl(fresh_device_mesh):
    """Dense Qwen3 (trainable lm_head dL/dW_head accumulation across 3 chunks!) + per_completion + kl_coef=0."""
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="chunked_qwen3_dense"):
        model = _build_tiny_qwen3(vocab_size=128, hidden_size=128, max_seq_len=128)
        cfg = _cfg(loss_type="per_completion", kl_coef=0.0, loss_chunk_size=32)
        layout = _single_device_layout()
        rng = np.random.default_rng(11)
        batch = _make_batch(rng, B=2, Tp=96, vocab_size=128)

        _zero_grads(model)
        new_ref, _ = _unchunked_ref_and_backward(model, layout, cfg, *batch, global_len=2)
        grads_ref = _collect_grads(model)

        _zero_grads(model)
        new_chk = chunked_grpo_loss_and_backward(model, layout, cfg, *batch, global_len=2, chunk_size=32)
        grads_chk = _collect_grads(model)

        assert any("fc" in k for k in grads_chk), "Trainable lm_head (fc) parameter must have gradients"
        np.testing.assert_allclose(new_chk, new_ref, rtol=1e-4, atol=1e-4)
        # Verify fc.weight gradient specifically accumulated accurately across all 3 chunks
        _assert_grad_parity(grads_chk, grads_ref, rtol=1e-2, atol=1e-3)


@pytest.mark.requires_device
def test_chunked_loss_explicit_ref_model_single_chunk_ratio_mask_and_tis(fresh_device_mesh):
    """Explicit ref_model + single-chunk (loss_chunk_size >= Tp) + ratio_mask_min/max + TIS parity."""
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="chunked_explicit_ref"):
        model = _build_tiny_qwen3(vocab_size=128, hidden_size=128, max_seq_len=128)
        ttml.init.manual_seed(99)
        ref_model = _build_tiny_qwen3(vocab_size=128, hidden_size=128, max_seq_len=128)
        cfg = _cfg(
            loss_type="grpo",
            kl_coef=0.04,
            ratio_mask_min=0.5,
            ratio_mask_max=2.0,
            loss_chunk_size=128,  # >= Tp=64 => single chunk
        )
        layout = _single_device_layout()
        rng = np.random.default_rng(23)
        batch = _make_batch(rng, B=2, Tp=64, vocab_size=128)
        tis_np = rng.uniform(0.5, 1.5, size=(2, 64)).astype(np.float32)

        _zero_grads(model)
        new_ref, kl_ref = _unchunked_ref_and_backward(
            model, layout, cfg, *batch, global_len=2, ref_model=ref_model, tis_np=tis_np
        )
        grads_ref = _collect_grads(model)

        _zero_grads(model)
        kl_chk = chunked_ref_nlog_probs(
            ref_model, batch[0], batch[1], chunk_size=128, temperature=cfg.temperature, use_disable_adapters=False
        )
        new_chk = chunked_grpo_loss_and_backward(
            model, layout, cfg, *batch, global_len=2, chunk_size=128, ref_np=kl_chk, tis_np=tis_np
        )
        grads_chk = _collect_grads(model)

        np.testing.assert_allclose(kl_chk, kl_ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(new_chk, new_ref, rtol=1e-4, atol=1e-4)
        _assert_grad_parity(grads_chk, grads_ref, rtol=1e-2, atol=1e-3)


@pytest.mark.requires_device
def test_chunked_loss_llama_padded_vocab_parity(fresh_device_mesh):
    """Llama model (return_hidden + project_logits with padded_vocab_size != vocab_size) parity."""
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="chunked_llama"):
        model = _build_tiny_llama(vocab_size=100, hidden_size=128, max_seq_len=128)
        cfg = _cfg(loss_type="dr_grpo", kl_coef=0.0, loss_chunk_size=32)
        layout = _single_device_layout()
        rng = np.random.default_rng(31)
        batch = _make_batch(rng, B=2, Tp=96, vocab_size=100)

        _zero_grads(model)
        new_ref, _ = _unchunked_ref_and_backward(model, layout, cfg, *batch, global_len=2)
        grads_ref = _collect_grads(model)

        _zero_grads(model)
        new_chk = chunked_grpo_loss_and_backward(model, layout, cfg, *batch, global_len=2, chunk_size=32)
        grads_chk = _collect_grads(model)

        np.testing.assert_allclose(new_chk, new_ref, rtol=1e-4, atol=1e-4)
        _assert_grad_parity(grads_chk, grads_ref, rtol=1e-2, atol=1e-3)


@pytest.mark.requires_device
def test_chunked_loss_reduces_peak_dram(fresh_device_mesh):
    """Empirical device DRAM peak check: chunking over tokens reduces peak DRAM on large-vocab logits."""
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="chunked_dram_peak"):
        vocab_size = 16384
        Tp = 256
        base = _build_tiny_qwen3(vocab_size=vocab_size, hidden_size=128, max_seq_len=Tp)
        model = _wrap_lora(base, ["q_proj", "v_proj"])
        cfg = _cfg(loss_type="per_completion", kl_coef=0.0, loss_chunk_size=32)
        layout = _single_device_layout()
        rng = np.random.default_rng(55)
        batch = _make_batch(rng, B=2, Tp=Tp, vocab_size=vocab_size)

        tracker = ttml.core.utils.MemoryUsageTracker

        # Warmup once so lazy program/kernel buffers are outside the measurement.
        _zero_grads(model)
        _unchunked_ref_and_backward(model, layout, cfg, *batch, global_len=2)
        _zero_grads(model)
        chunked_grpo_loss_and_backward(model, layout, cfg, *batch, global_len=2, chunk_size=32)

        # Measure unchunked peak DRAM
        _zero_grads(model)
        tracker.clear()
        guard = tracker.begin_capture()
        _unchunked_ref_and_backward(model, layout, cfg, *batch, global_len=2)
        tracker.end_capture("UNCHUNKED")
        unchunked_peak = int(tracker.get_dram_usage("UNCHUNKED").peak)
        tracker.clear()
        del guard

        # Measure chunked peak DRAM (chunk_size=32 => 8x smaller logits slice!)
        _zero_grads(model)
        guard = tracker.begin_capture()
        chunked_grpo_loss_and_backward(model, layout, cfg, *batch, global_len=2, chunk_size=32)
        tracker.end_capture("CHUNKED")
        chunked_peak = int(tracker.get_dram_usage("CHUNKED").peak)
        tracker.clear()
        del guard

        assert chunked_peak < unchunked_peak * 0.5, (
            f"Expected chunked peak DRAM ({chunked_peak / 1e6:.2f} MB) to be < 50% of "
            f"unchunked peak DRAM ({unchunked_peak / 1e6:.2f} MB)"
        )


# ---------------------------------------------------------------------------
# Multi-device FSDP & TP vocab-sharded tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
@pytest.mark.multi_device
@pytest.mark.parametrize("use_lora", [False, True], ids=["dense_trainable_head", "lora_with_kl"])
def test_chunked_loss_fsdp_multi_device_parity(fresh_device_mesh, use_lora: bool):
    """2-chip FSDP ([1, 2] mesh) chunked vs unchunked parity for both dense (trainable lm_head) and LoRA."""
    with fresh_device_mesh((1, 2), ("dp", "fsdp"), what="chunked_fsdp"):
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        base = _build_tiny_qwen3(vocab_size=128, hidden_size=128, max_seq_len=128)
        _fully_shard(base, replicate=[])
        if use_lora:
            model: Any = _wrap_lora(base, ["q_proj", "v_proj", "o_proj"])
            rng_init = np.random.default_rng(13)
            for name, p in model.parameters().items():
                if "lora_B" in name:
                    arr = rng_init.normal(0.0, 0.05, size=list(p.shape())).astype(np.float32)
                    p.set_value(
                        ttml.autograd.Tensor.from_numpy(arr, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
                    )
        else:
            model = base

        layout = resolve_batch_layout()
        grad_composer = ttnn.ConcatMeshToTensor(dev, dim=0)

        cfg = _cfg(loss_type="per_completion", kl_coef=0.05 if use_lora else 0.0, loss_chunk_size=32)
        rng = np.random.default_rng(41)
        batch = _make_batch(rng, B=4, Tp=96, vocab_size=128)

        _zero_grads(model)
        new_ref, kl_ref = _unchunked_ref_and_backward(model, layout, cfg, *batch, global_len=4)
        grads_ref = _collect_grads(model, composer=grad_composer)

        _zero_grads(model)
        kl_chk = None
        if use_lora:
            kl_chk = chunked_ref_nlog_probs(
                model,
                batch[0],
                batch[1],
                chunk_size=32,
                mapper=layout.mapper,
                composer=layout.composer,
                temperature=cfg.temperature,
                use_disable_adapters=True,
            )
            np.testing.assert_allclose(kl_chk, kl_ref, rtol=1e-4, atol=1e-4)
        new_chk = chunked_grpo_loss_and_backward(model, layout, cfg, *batch, global_len=4, chunk_size=32, ref_np=kl_chk)
        grads_chk = _collect_grads(model, composer=grad_composer)

        np.testing.assert_allclose(new_chk, new_ref, rtol=1e-4, atol=1e-4)
        _assert_grad_parity(grads_chk, grads_ref, rtol=2e-2, atol=2e-3)


@pytest.mark.requires_device
@pytest.mark.multi_device
def test_chunked_loss_tp_vocab_sharded_llama_parity(fresh_device_mesh):
    """2-chip TP ([1, 2] mesh) Llama with vocab-sharded ColumnParallelLinear lm_head + padded vocab."""
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="chunked_tp_llama"):
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        model = _build_tiny_llama(vocab_size=100, hidden_size=128, max_seq_len=128, tp_strategy=TPStrategy.TENSOR)
        layout = _single_device_layout()
        grad_composer = ttnn.ConcatMeshToTensor(dev, dim=0)
        cfg = _cfg(loss_type="per_completion", kl_coef=0.0, loss_chunk_size=32)
        rng = np.random.default_rng(73)
        batch = _make_batch(rng, B=2, Tp=96, vocab_size=100)

        _zero_grads(model)
        new_ref, _ = _unchunked_ref_and_backward(model, layout, cfg, *batch, global_len=2)
        grads_ref = _collect_grads(model, composer=grad_composer)

        _zero_grads(model)
        new_chk = chunked_grpo_loss_and_backward(model, layout, cfg, *batch, global_len=2, chunk_size=32)
        grads_chk = _collect_grads(model, composer=grad_composer)

        np.testing.assert_allclose(new_chk, new_ref, rtol=1e-4, atol=1e-4)
        _assert_grad_parity(grads_chk, grads_ref, rtol=2e-2, atol=2e-3)
