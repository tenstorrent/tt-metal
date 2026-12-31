# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic token-chunked GRPO log-probs, loss, and backward.

For long sequences and large vocabularies, materializing the full ``[B, Tp, V]``
logits tensor dominates device DRAM. This module keeps peak logits DRAM strictly
``O(B_local * chunk_size * V / tp)`` — independent of sequence length ``Tp``:

* :func:`chunked_ref_nlog_probs`: computes reference ``-log pi_ref`` under
  ``no_grad`` one ``chunk_size`` slice of final-normed hidden states at a time.
* :func:`chunked_grpo_loss_and_backward`: runs the transformer backbone once with
  ``return_hidden=True``, iterates token chunks in a flat loop (computing
  ``project_logits -> cross_entropy_loss -> grpo_per_token_objective -> backward``
  per chunk so each chunk's logits graph is released immediately and ``lm_head``
  parameter gradients accumulate across chunks without nested backward graph
  mutation), and then runs a single backbone backward from the concatenated
  ``dL/dh`` tensor.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np
import ttml
import ttnn

from ttml.common.utils import build_causal_mask, deallocate_tensors, no_grad, run_mode
from ttml.modules import RunMode
from ttml.modules.lora import LoraModel


def _unwrap_base_model(model: Any) -> Any:
    return model.model if isinstance(model, LoraModel) else model


def _unwrap_lm_head(model: Any) -> Any:
    base = _unwrap_base_model(model)
    for attr in ("lm_head", "fc"):
        if hasattr(base, attr):
            return getattr(base, attr)
    raise AttributeError(f"Model {type(base).__name__} has no lm_head / fc projection for chunked GRPO loss")


def _root_fsdp_owns_head(base: Any, lm_head: Any) -> bool:
    """Return True if ``lm_head`` parameters are managed by ``base``'s root FSDP state rather than their own."""
    if hasattr(lm_head, "_fsdp_state"):
        return False
    root_state = getattr(base, "_fsdp_state", None)
    if root_state is None:
        return False
    head_param_ids = {id(p) for p in lm_head.parameters().values()}
    return any(id(param.tensor) in head_param_ids for param, _ in root_state.managed)


@contextlib.contextmanager
def _head_fsdp_guard(model: Any, lm_head: Any, *, require_grad: bool) -> Iterator[None]:
    """Ensure ``lm_head`` weights are gathered during the chunk loop under FSDP.

    - If ``lm_head`` is its own FSDP unit (``fully_shard(model.fc)``), FSDP hooks
      on ``lm_head.forward`` handle gathering, resharding, and grad reduce-scatter
      automatically per chunk.
    - If ``lm_head`` is managed by the root model's FSDP state:
      - When ``require_grad=False`` or all ``lm_head`` parameters are frozen (e.g.
        LoRA with tied or root-sharded ``fc``), unshard the root around the chunk
        loop and reshard on exit before backbone backward.
      - When ``require_grad=True`` and ``lm_head`` has trainable parameters managed
        by the root FSDP state, raise ``ValueError`` so callers wrap ``lm_head`` in
        its own ``fully_shard`` unit (or replicate it).
    """
    base = _unwrap_base_model(model)
    if not _root_fsdp_owns_head(base, lm_head):
        yield
        return

    if require_grad and any(p.get_requires_grad() for p in lm_head.parameters().values()):
        raise ValueError(
            "chunked_grpo_loss_and_backward: trainable lm_head/fc is managed by the root FSDP state. "
            "Wrap model.fc in its own ttml.fsdp.fully_shard(model.fc) unit (or replicate it via "
            "fsdp_replicate_params) when using loss_chunk_size with FSDP."
        )

    base.unshard()
    try:
        yield
    finally:
        base.reshard()


def _iter_chunk_spans(total_len: int, chunk_size: int) -> Iterator[Tuple[int, int]]:
    for offset in range(0, total_len, chunk_size):
        yield offset, min(chunk_size, total_len - offset)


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


def _tensor_to_host_f32(tensor: ttml.autograd.Tensor, composer: Any = None) -> np.ndarray:
    """Read ``tensor`` to a float32 host array across single-device, DP/FSDP-sharded, or TP-replicated meshes."""
    if composer is not None:
        return tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    if dev is not None and dev.get_num_devices() > 1:
        return np.asarray(ttml.sharding.Sharding.from_tensor(tensor).gather(tensor), dtype=np.float32)
    return tensor.to_numpy(ttnn.DataType.FLOAT32)


def _chunk_nlog_probs(
    h_chunk: ttml.autograd.Tensor,
    targets_chunk: ttml.autograd.Tensor,
    base_model: Any,
    lm_head: Any,
    *,
    temperature: float = 1.0,
) -> ttml.autograd.Tensor:
    b_local = int(h_chunk.shape()[0])
    c_len = int(h_chunk.shape()[2])
    if hasattr(base_model, "project_logits"):
        logits = base_model.project_logits(h_chunk)
    else:
        logits = lm_head(h_chunk)
    if temperature > 0 and temperature != 1.0:
        logits = logits * (1.0 / temperature)
    nlog = ttml.parallel.cross_entropy_loss(logits, targets_chunk, ttml.ops.ReduceType.NONE)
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
    """Compute reference ``-log pi_ref`` of host shape ``[B, Tp]`` without materializing full ``[B, Tp, V]`` logits."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0 or chunk_size % 32 != 0:
        raise ValueError(f"chunk_size must be a positive multiple of 32 (got {chunk_size!r})")
    if use_disable_adapters and not hasattr(model, "disable_adapters"):
        raise ValueError(
            "chunked_ref_nlog_probs: use_disable_adapters=True but model has no disable_adapters(); "
            "pass an explicit ref_model or a LoRA model."
        )

    _, Tp = inputs.shape
    base_model = _unwrap_base_model(model)
    lm_head = _unwrap_lm_head(model)
    out_chunks: List[np.ndarray] = []

    def _run() -> None:
        hidden, x_t, b_local = _model_hidden_states(model, inputs, mapper=mapper)
        tgt_full = ttml.autograd.Tensor.from_numpy(targets, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper)
        tgt_val = tgt_full.get_value()
        h_val = hidden.get_value()
        h_dim = int(h_val.shape[-1])
        with _head_fsdp_guard(model, lm_head, require_grad=False):
            for offset, c_len in _iter_chunk_spans(Tp, chunk_size):
                end = offset + c_len
                h_c = ttml.autograd.create_tensor(
                    ttnn.slice(h_val, [0, 0, offset, 0], [b_local, 1, end, h_dim]),
                    requires_grad=False,
                )
                t_c = ttml.autograd.create_tensor(
                    ttnn.slice(tgt_val, [0, offset], [b_local, end]),
                    requires_grad=False,
                )
                nlog_c = _chunk_nlog_probs(h_c, t_c, base_model, lm_head, temperature=temperature)
                out_chunks.append(_tensor_to_host_f32(nlog_c, composer=composer))
                deallocate_tensors([h_c, t_c, nlog_c])
        deallocate_tensors([hidden, x_t, tgt_full])
        ttml.autograd.AutoContext.get_instance().reset_graph()

    supports_run_mode = all(hasattr(model, a) for a in ("modules", "get_run_mode", "set_run_mode"))
    mode_ctx = run_mode(model, RunMode.EVAL) if supports_run_mode else contextlib.nullcontext()
    adapter_ctx = model.disable_adapters() if use_disable_adapters else contextlib.nullcontext()
    with no_grad(), mode_ctx, adapter_ctx:
        _run()

    return np.concatenate(out_chunks, axis=1)


def chunked_grpo_loss_and_backward(
    model: Any,
    batch_layout: Any,
    config: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    mask_np: np.ndarray,
    old_np: np.ndarray,
    adv_slice: np.ndarray,
    global_len: int,
    *,
    chunk_size: int,
    ref_np: Optional[np.ndarray] = None,
    tis_np: Optional[np.ndarray] = None,
    step_total_tokens: Optional[float] = None,
) -> np.ndarray:
    """Forward hidden states + flat token-chunked LM-head GRPO loss & backward.

    Returns host ``new_np`` ``[B, Tp]`` float32 negative log-probs for metrics.
    Peak logits memory is ``O(B_local * chunk_size * V / tp)``, independent of ``Tp``.
    """
    from .grpo_trainer import completion_weights, grpo_per_token_objective, upload_micro_advantages

    _, Tp = inputs.shape
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0 or chunk_size % 32 != 0:
        raise ValueError(f"loss_chunk_size must be a positive multiple of 32 (got {chunk_size!r})")

    mapper = batch_layout.mapper
    composer = batch_layout.composer
    num_shards = batch_layout.num_shards
    ddp_world_size = batch_layout.grad_sync_world_size
    loss_type = getattr(config, "loss_type", "grpo")
    kl_coef = float(getattr(config, "kl_coef", 0.0))

    if kl_coef > 0.0 and ref_np is None:
        raise ValueError("kl_coef > 0 requires ref_np")
    if loss_type == "token_mean":
        if step_total_tokens is None:
            raise ValueError("loss_type='token_mean' requires step_total_tokens")
        global_denom = max(float(step_total_tokens), 1.0)
    else:
        global_denom = float(global_len)
    per_device_denom = global_denom / float(ddp_world_size)

    base_model = _unwrap_base_model(model)
    lm_head = _unwrap_lm_head(model)

    # Compute per-token completion weights once over the full sequence so every chunk
    # uses the exact full-sequence normalization (e.g. per-completion length).
    weights_np = completion_weights(
        mask_np,
        loss_type=loss_type,
        max_completion_length=config.max_completion_length,
    )
    safe_old_np = np.where(mask_np > 0, old_np, np.float32(0.0))
    safe_ref_np = np.where(mask_np > 0, ref_np, np.float32(0.0)) if (ref_np is not None and kl_coef > 0.0) else None

    hidden, x_t, b_local = _model_hidden_states(model, inputs, mapper=mapper)
    h_val = hidden.get_value()
    h_dim = int(h_val.shape[-1])

    adv_val = upload_micro_advantages(adv_slice, mapper, num_shards)
    adv_ttml = ttml.autograd.create_tensor(adv_val, requires_grad=False)

    new_np_chunks: List[np.ndarray] = []
    d_h_chunks: List[ttnn.Tensor] = []

    with _head_fsdp_guard(model, lm_head, require_grad=True):
        for offset, c_len in _iter_chunk_spans(Tp, chunk_size):
            sl = slice(offset, offset + c_len)
            h_c = ttml.autograd.create_tensor(
                ttnn.slice(h_val, [0, 0, offset, 0], [b_local, 1, offset + c_len, h_dim]),
                requires_grad=True,
            )
            tgt_c = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(targets[:, sl]), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper
            )
            nlog_new = _chunk_nlog_probs(h_c, tgt_c, base_model, lm_head, temperature=config.temperature)
            new_np_chunks.append(_tensor_to_host_f32(nlog_new, composer=composer))

            new_val = nlog_new.get_value()
            old_c = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(safe_old_np[:, sl]), new_val.layout, new_val.dtype, mapper
            )
            old_c.set_requires_grad(False)
            w_c = ttml.autograd.Tensor.from_numpy(
                np.ascontiguousarray(weights_np[:, sl]), new_val.layout, new_val.dtype, mapper
            )
            w_c.set_requires_grad(False)

            ref_c = None
            if safe_ref_np is not None:
                ref_c = ttml.autograd.Tensor.from_numpy(
                    np.ascontiguousarray(safe_ref_np[:, sl]), new_val.layout, new_val.dtype, mapper
                )
                ref_c.set_requires_grad(False)

            tis_c = None
            if tis_np is not None:
                tis_c = ttml.autograd.Tensor.from_numpy(
                    np.ascontiguousarray(tis_np[:, sl]), new_val.layout, new_val.dtype, mapper
                )
                tis_c.set_requires_grad(False)

            weighted_obj = grpo_per_token_objective(
                old_c,
                nlog_new,
                w_c,
                adv_ttml,
                eps=config.epsilon,
                eps_high=getattr(config, "epsilon_high", None),
                tis_weights=tis_c,
                nlog_probs_ref=ref_c,
                kl_coef=kl_coef,
                kl_log_ratio_cap=getattr(config, "kl_log_ratio_cap", 2.0),
                ratio_mask_min=getattr(config, "ratio_mask_min", None),
                ratio_mask_max=getattr(config, "ratio_mask_max", None),
            )
            weighted_4d = ttml.ops.reshape.reshape(weighted_obj, [1, 1, b_local, c_len])
            chunk_loss = ttml.ops.unary.mean(weighted_4d) * (-float(b_local) * float(c_len) / per_device_denom)

            # Flat chunk backward: disjoint from hidden's backbone graph, accumulates dL/dW_head
            # into lm_head parameters and releases this chunk's logits graph immediately.
            chunk_loss.backward(retain_graph=False)
            d_h_chunks.append(h_c.get_grad())
            deallocate_tensors([chunk_loss, weighted_4d, weighted_obj, nlog_new, tgt_c, old_c, w_c, ref_c, tis_c, h_c])

    if len(d_h_chunks) == 1:
        d_h = d_h_chunks[0]
    else:
        d_h = ttnn.concat(d_h_chunks, 2)
        deallocate_tensors(d_h_chunks)

    hidden.set_grad(d_h)
    hidden.backward(retain_graph=False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    deallocate_tensors([hidden, adv_ttml, x_t])
    return np.concatenate(new_np_chunks, axis=1)
