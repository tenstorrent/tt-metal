# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Token-chunked GRPO log-probs, loss, and 150k Galaxy memory planning (#69966).

For long sequences (32k–150k) and large vocabularies (Qwen 3.8 ``V = 248,320``),
materializing the full ``[B, S, V]`` logits tensor is impossible:

    150,000 * 248,320 * 2 bytes (bf16) = 74.5 GB  (and 149 GB in fp32 softmax!)

This module keeps peak logits DRAM strictly ``O(B * chunk_size * V / tp)`` —
independent of sequence length ``S``:

  * :func:`chunked_ref_nlog_probs`: computes reference ``-log pi_ref`` under
    ``no_grad`` one ``chunk_size`` slice of final-normed hidden states at a time.
  * :func:`chunked_grpo_loss_and_backward`: splits final-normed hidden states
    ``[B_local, 1, Tp, H]`` with a single ``autograd_split``, recomputes
    ``lm_head(h_c) -> cross_entropy_loss -> GRPO surrogate`` per chunk inside
    ``recompute(...)``, accumulates exact loss + backward gradients into
    ``hidden`` (and ``lm_head`` if trainable), and never holds more than one
    chunk of logits on device.
  * :func:`estimate_qwen38_150k_galaxy_memory`: exact analytical DRAM budget for
    Qwen 3.8 27B LoRA GRPO at up to 150k context across a 32-chip Blackhole
    Galaxy (TP=4 + SP + CP=8, whole-layer recompute, chunked GRPO loss, and
    inter-CP-rank GDN state handoff).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import ttml
import ttnn

from ttml.common.utils import build_causal_mask, deallocate_tensors, no_grad, run_mode
from ttml.modules import RunMode
from ttml.modules.lora import LoraModel


class _ChunkSplit(ttml.autograd.Function):
    """Autograd-aware contiguous split along ``dim`` (inverse ``ttnn.concat`` in backward)."""

    @staticmethod
    def forward(ctx, tensor, sizes, dim):
        val = tensor.get_value()
        rank = len(val.shape)
        if dim < 0:
            dim += rank
        ctx.dim = dim
        if sum(sizes) != val.shape[dim]:
            raise ValueError(f"_ChunkSplit sizes {list(sizes)} must tile dim {dim} (size {val.shape[dim]})")
        return tuple(ttnn.split(val, list(sizes), dim))

    @staticmethod
    def backward(ctx, *grad_outputs):
        return ttnn.concat(list(grad_outputs), ctx.dim)


class _RecomputeChunk(ttml.autograd.Function):
    """Run one token-chunk loss without retaining its logits graph; recompute during backward."""

    @staticmethod
    def forward(ctx, fn, hidden_chunk):
        ctx.fn = fn
        ctx.save_for_backward(hidden_chunk)
        auto = ttml.autograd.AutoContext.get_instance()
        prev = auto.get_gradient_mode()
        auto.set_gradient_mode(ttml.autograd.GradMode.DISABLED)
        try:
            out = fn(hidden_chunk)
        finally:
            auto.set_gradient_mode(prev)
        return out.get_value()

    @staticmethod
    def backward(ctx, grad_output):
        (saved,) = ctx.saved_tensors
        detached = ttml.autograd.create_tensor(saved.get_value(), True)
        recomputed = ctx.fn(detached)
        recomputed.set_grad(grad_output)
        recomputed.backward(False)
        return detached.get_grad()


def _autograd_split(tensor: ttml.autograd.Tensor, sizes: List[int], dim: int) -> List[ttml.autograd.Tensor]:
    return list(_ChunkSplit.apply(tensor, list(sizes), dim))


def _recompute(fn: Any, hidden_chunk: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    return _RecomputeChunk.apply(fn, hidden_chunk)


def _unwrap_lm_head(model: Any) -> Any:
    base = model.model if isinstance(model, LoraModel) else model
    for attr in ("lm_head", "fc"):
        if hasattr(base, attr):
            return getattr(base, attr)
    raise AttributeError(f"Model {type(base).__name__} has no lm_head / fc projection for chunked GRPO loss")


def _model_hidden_states(
    model: Any,
    inputs: np.ndarray,
    *,
    mapper: Any = None,
) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor, int]:
    B, Tp = inputs.shape
    x = ttml.autograd.Tensor.from_numpy(
        inputs.reshape(B, 1, 1, Tp), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper
    )
    B_local = int(x.shape()[0])
    mask = build_causal_mask(Tp, device=True) if getattr(model.config, "use_composite_sdpa", False) else None
    hidden = model(x, mask, return_hidden=True)
    return hidden, x, B_local


def _chunk_nlog_probs(
    h_chunk: ttml.autograd.Tensor,
    targets_chunk: ttml.autograd.Tensor,
    lm_head: Any,
    *,
    temperature: float = 1.0,
) -> ttml.autograd.Tensor:
    b_local = int(h_chunk.shape()[0])
    c_len = int(h_chunk.shape()[2])
    logits = lm_head(h_chunk)
    if temperature > 0 and temperature != 1.0:
        logits = logits * (1.0 / temperature)
    nlog = ttml.ops.loss.cross_entropy_loss(logits, targets_chunk, ttml.ops.ReduceType.NONE)
    return ttml.ops.reshape.reshape(nlog, [b_local, c_len])


def chunked_ref_nlog_probs(
    model: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    chunk_size: int,
    mapper: Any = None,
    composer: Any = None,
    temperature: float = 1.0,
    use_disable_adapters: bool = True,
) -> np.ndarray:
    """Compute reference ``-log pi_ref`` of host shape ``[B, Tp]`` without ever materializing full ``[B, Tp, V]`` logits."""
    B, Tp = inputs.shape
    lm_head = _unwrap_lm_head(model)
    out_chunks: List[np.ndarray] = []

    def _run() -> None:
        hidden, x_t, b_local = _model_hidden_states(model, inputs, mapper=mapper)
        tgt_full = ttml.autograd.Tensor.from_numpy(targets, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper)
        tgt_val = tgt_full.get_value()
        h_val = hidden.get_value()
        for start in range(0, Tp, chunk_size):
            end = min(start + chunk_size, Tp)
            h_c = ttml.autograd.create_tensor(
                ttnn.slice(h_val, [0, 0, start, 0], [b_local, 1, end, int(h_val.shape[-1])]),
                requires_grad=False,
            )
            t_c = ttml.autograd.create_tensor(
                ttnn.slice(tgt_val, [0, start], [b_local, end]),
                requires_grad=False,
            )
            nlog_c = _chunk_nlog_probs(h_c, t_c, lm_head, temperature=temperature)
            out_chunks.append(nlog_c.to_numpy(ttnn.DataType.FLOAT32, composer=composer))
            deallocate_tensors([h_c, t_c, nlog_c])
        deallocate_tensors([hidden, x_t, tgt_full])
        ttml.autograd.AutoContext.get_instance().reset_graph()

    ctx_mode = run_mode(model, RunMode.EVAL) if hasattr(model, "get_run_mode") else None
    with no_grad():
        if use_disable_adapters and hasattr(model, "disable_adapters"):
            if ctx_mode is not None:
                with ctx_mode, model.disable_adapters():
                    _run()
            else:
                with model.disable_adapters():
                    _run()
        elif ctx_mode is not None:
            with ctx_mode:
                _run()
        else:
            _run()

    return np.concatenate(out_chunks, axis=1)


def chunked_grpo_loss_and_backward(
    trainer: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    mask_np: np.ndarray,
    old_np: np.ndarray,
    adv_slice: np.ndarray,
    global_len: int,
    *,
    chunk_size: int,
    ref_np: Optional[np.ndarray] = None,
    step_total_tokens: Optional[float] = None,
) -> np.ndarray:
    """Forward hidden states + token-chunked recomputed LM-head + GRPO loss + backward.

    Returns host ``new_np`` ``[B, Tp]`` float32 negative log-probs for metrics.
    Peak logits memory is ``O(B_local * chunk_size * V)``, completely independent of ``Tp``.
    """
    from .grpo_trainer import upload_micro_advantages

    B, Tp = inputs.shape
    if chunk_size <= 0 or chunk_size % 32 != 0:
        raise ValueError(f"loss_chunk_size must be a positive multiple of 32 (got {chunk_size})")

    mapper = trainer._batch_layout.mapper
    composer = trainer._batch_layout.composer
    num_shards = trainer._batch_layout.num_shards
    ddp_world_size = trainer._batch_layout.grad_sync_world_size
    cfg = trainer.config
    lm_head = _unwrap_lm_head(trainer.model)

    hidden, x_t, b_local = _model_hidden_states(trainer.model, inputs, mapper=mapper)

    # Pre-compute per-completion denominator once on host so every chunk uses the exact full-sequence token count!
    if cfg.loss_type == "token_mean":
        per_token_scale_np = mask_np.astype(np.float32)
        global_denom = max(float(step_total_tokens if step_total_tokens is not None else 1.0), 1.0)
    else:
        tokens_per_comp = np.maximum(mask_np.sum(axis=1, keepdims=True), 1.0).astype(np.float32)
        per_token_scale_np = (mask_np / tokens_per_comp).astype(np.float32)
        global_denom = float(global_len)
    per_device_denom = global_denom / float(ddp_world_size)

    adv_val = upload_micro_advantages(adv_slice, mapper, num_shards)
    adv_ttml = ttml.autograd.create_tensor(adv_val, requires_grad=False)

    # Build chunk sizes (all multiples of 32 since Tp is tile-rounded)
    sizes: List[int] = []
    rem = Tp
    while rem > 0:
        c = min(chunk_size, rem)
        sizes.append(c)
        rem -= c

    h_chunks = _autograd_split(hidden, sizes, 2) if len(sizes) > 1 else [hidden]

    new_np_chunks: List[np.ndarray] = []
    total_loss: Optional[ttml.autograd.Tensor] = None
    ephemeral: List[Any] = [adv_ttml, x_t]
    hi = float(cfg.epsilon if cfg.epsilon_high is None else cfg.epsilon_high)

    offset = 0
    for h_c, c_len in zip(h_chunks, sizes):
        sl = slice(offset, offset + c_len)
        offset += c_len

        tgt_c = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(targets[:, sl]), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper
        )
        old_c = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(old_np[:, sl]), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper
        )
        old_c.set_requires_grad(False)
        scale_c = ttml.autograd.Tensor.from_numpy(
            np.ascontiguousarray(per_token_scale_np[:, sl]), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper
        )
        scale_c.set_requires_grad(False)
        ref_c = None
        if ref_np is not None and cfg.kl_coef > 0.0:
            ref_c = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(ref_np[:, sl]), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper
            )
            ref_c.set_requires_grad(False)
            ephemeral.append(ref_c)
        ephemeral.extend([tgt_c, old_c, scale_c])

        # Capture chunk new_np on forward (no extra graph retention)
        captured_nlog: List[np.ndarray] = []

        def _chunk_loss_fn(
            h_in: ttml.autograd.Tensor,
            *,
            _tgt=tgt_c,
            _old=old_c,
            _scale=scale_c,
            _ref=ref_c,
            _c_len=c_len,
            _cap=captured_nlog,
        ) -> ttml.autograd.Tensor:
            nlog_new = _chunk_nlog_probs(h_in, _tgt, lm_head, temperature=cfg.temperature)
            if not _cap:
                _cap.append(nlog_new.to_numpy(ttnn.DataType.FLOAT32, composer=composer))

            ratio = ttml.ops.unary.exp(_old - nlog_new)
            clipped_ratio = ttml.ops.unary.clip(ratio, 1.0 - cfg.epsilon, 1.0 + hi)
            surr = ttml.ops.binary.min(ratio * adv_ttml, clipped_ratio * adv_ttml)

            per_token_obj = surr
            if _ref is not None and cfg.kl_coef > 0.0:
                log_ref_over_new = ttml.ops.unary.clip(nlog_new - _ref, -20.0, 20.0)
                ones = ttml.autograd.create_tensor(
                    ttml.core.ones_like(log_ref_over_new.get_value()), requires_grad=False
                )
                kl = ttml.ops.unary.exp(log_ref_over_new) - log_ref_over_new - ones
                per_token_obj = surr - (kl * float(cfg.kl_coef))

            eff_scale_val = _scale.get_value()
            if cfg.ratio_mask_min is not None or cfg.ratio_mask_max is not None:
                ratio_val = ratio.get_value()
                in_bounds = None
                if cfg.ratio_mask_min is not None:
                    in_bounds = ttnn.ge(ratio_val, float(cfg.ratio_mask_min))
                if cfg.ratio_mask_max is not None:
                    le_max = ttnn.le(ratio_val, float(cfg.ratio_mask_max))
                    in_bounds = le_max if in_bounds is None else ttnn.multiply(in_bounds, le_max)
                if in_bounds.layout != eff_scale_val.layout:
                    in_bounds = ttnn.to_layout(in_bounds, eff_scale_val.layout)
                if in_bounds.dtype != eff_scale_val.dtype:
                    in_bounds = ttnn.typecast(in_bounds, eff_scale_val.dtype)
                eff_scale_val = ttnn.multiply(eff_scale_val, in_bounds)

            weight_tt = ttml.autograd.create_tensor(eff_scale_val, requires_grad=False)
            weighted_4d = ttml.ops.reshape.reshape(per_token_obj * weight_tt, [1, 1, b_local, _c_len])
            return ttml.ops.unary.mean(weighted_4d) * (-float(b_local) * float(_c_len) / per_device_denom)

        chunk_loss = _recompute(_chunk_loss_fn, h_c)
        new_np_chunks.append(captured_nlog[0])
        total_loss = chunk_loss if total_loss is None else ttml.ops.binary.add(total_loss, chunk_loss)

    assert total_loss is not None
    total_loss.backward(retain_graph=False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    deallocate_tensors([total_loss, hidden] + ephemeral)
    return np.concatenate(new_np_chunks, axis=1)


# ---------------------------------------------------------------------------
# 150k Blackhole Galaxy memory & parallelism planner for Qwen 3.8 27B (#69966)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GalaxyMemoryBudget:
    """Per-chip DRAM breakdown (GB) for Qwen 3.8 27B LoRA GRPO on a 32-chip Blackhole Galaxy."""

    seq_len: int
    tp: int
    cp: int
    dp: int
    lora_rank: int
    loss_chunk_size: int
    base_weights_gb: float
    lora_weights_and_opt_gb: float
    saved_block_inputs_gb: float
    single_layer_recompute_gb: float
    gdn_inter_cp_state_gb: float
    chunked_logits_gb: float
    unchunked_logits_gb: float
    total_per_chip_gb: float
    chip_dram_gb: float = 32.0

    @property
    def headroom_gb(self) -> float:
        return self.chip_dram_gb - self.total_per_chip_gb

    @property
    def fits(self) -> bool:
        return self.total_per_chip_gb < self.chip_dram_gb


def estimate_qwen38_150k_galaxy_memory(
    *,
    seq_len: int = 150_000,
    tp: int = 4,
    cp: int = 8,
    dp: int = 1,
    lora_rank: int = 32,
    loss_chunk_size: int = 1024,
    include_mlp_lora: bool = True,
    chip_dram_gb: float = 32.0,
) -> GalaxyMemoryBudget:
    """Compute per-chip DRAM breakdown (GB) for Qwen 3.8 27B LoRA GRPO on Blackhole Galaxy.

    Configuration:
      * 64 layers (48 Gated DeltaNet + 16 Gated Attention), ``H=5120``, ``I=17408``, ``V=248,320``
      * Megatron TP=4 (capped by ``num_key_value_heads=4``) + Sequence Parallelism
      * Context Parallelism ``cp`` (default 8 on a 32-chip Galaxy: ``TP=4 x CP=8 = 32`` chips)
        with ring attention on the 16 full-attention layers and O(1) recurrent
        ``(conv_state, h_state)`` handoff across CP ranks on the 48 DeltaNet layers
      * Whole-layer recompute (``recompute_layers=True``): only per-block residual inputs
        ``[1, S / (tp * cp), H]`` are retained across the 64 layers
      * Token-chunked recomputed GRPO loss (``loss_chunk_size=1024``): eliminates the
        74.5 GB full logits + 149 GB fp32 softmax cliff
    """
    gib = float(1024**3)
    H = 5120
    I = 17408
    V = 248_320
    L_total, L_attn, L_gdn = 64, 16, 48

    # 1. Base weights (bf16, sharded across TP=4; embed + lm_head sharded on vocab)
    attn_params = 2 * H * (24 * 256) + H * (24 * 256) + 2 * H * (4 * 256)  # q(2x)+o+k+v
    gdn_params = H * 10240 + H * 6144 + 6144 * H + 2 * H * 48
    mlp_params = 3 * H * I
    total_base_params = L_attn * attn_params + L_gdn * gdn_params + L_total * mlp_params + 2 * V * H
    base_weights_gb = (total_base_params * 2.0 / tp) / gib

    # 2. LoRA r=32 weights (bf16) + fp32 AdamW master/m/v (14 bytes/param total)
    lora_attn = lora_rank * ((H + 12288) + (H + 1024) + (H + 1024) + (6144 + H))
    lora_gdn = lora_rank * ((H + 10240) + (H + 6144) + (6144 + H))
    lora_mlp = lora_rank * (2 * (H + I) + (I + H)) if include_mlp_lora else 0
    total_lora_params = L_attn * lora_attn + L_gdn * lora_gdn + L_total * lora_mlp
    lora_weights_and_opt_gb = (total_lora_params * 14.0 / tp) / gib

    # 3. Saved block inputs under whole-layer recompute + TP-SP + CP
    local_seq_sp = seq_len / float(tp * cp)
    saved_block_inputs_gb = (L_total * local_seq_sp * H * 2.0) / gib

    # 4. Peak transient activations of ONE recomputed layer (worst-case Gated Attention or MLP)
    local_seq_cp = seq_len / float(cp)
    # MLP transient: gate + up + silu(gate)*up on local_seq_cp, sharded by TP
    single_layer_recompute_gb = (4.0 * local_seq_cp * (I / tp) * 2.0 + 3.0 * local_seq_cp * H * 2.0) / gib

    # 5. GDN inter-CP-rank recurrent state handoff (48 layers x (48/tp) heads x 128 x 128 x fp32)
    gdn_inter_cp_state_gb = (L_gdn * (48 / tp) * 128 * 128 * 4.0) / gib

    # 6. Chunked vs unchunked logits + fp32 CE softmax buffer
    chunked_logits_gb = (loss_chunk_size * (V / tp) * (2.0 + 4.0)) / gib
    unchunked_logits_gb = (local_seq_cp * (V / tp) * (2.0 + 4.0)) / gib

    total = (
        base_weights_gb
        + lora_weights_and_opt_gb
        + saved_block_inputs_gb
        + single_layer_recompute_gb
        + gdn_inter_cp_state_gb
        + chunked_logits_gb
    )
    return GalaxyMemoryBudget(
        seq_len=seq_len,
        tp=tp,
        cp=cp,
        dp=dp,
        lora_rank=lora_rank,
        loss_chunk_size=loss_chunk_size,
        base_weights_gb=round(base_weights_gb, 3),
        lora_weights_and_opt_gb=round(lora_weights_and_opt_gb, 3),
        saved_block_inputs_gb=round(saved_block_inputs_gb, 3),
        single_layer_recompute_gb=round(single_layer_recompute_gb, 3),
        gdn_inter_cp_state_gb=round(gdn_inter_cp_state_gb, 3),
        chunked_logits_gb=round(chunked_logits_gb, 3),
        unchunked_logits_gb=round(unchunked_logits_gb, 3),
        total_per_chip_gb=round(total, 3),
        chip_dram_gb=chip_dram_gb,
    )
