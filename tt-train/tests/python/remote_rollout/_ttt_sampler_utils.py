# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the grpo_speedup update-method tests."""

from __future__ import annotations

import contextlib
import functools
import gc
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import ttml
import ttnn
from transformers import AutoTokenizer
from ttml.common.config import DeviceConfig, load_config
from ttml.trainers.grpo_trainer.remote_rollout.ttt_presets import (
    bf16_attn_bfp8_mlp_optimizations,
    stop_and_pad,
)
from ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler import TTTRolloutSampler

MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"  # not gated
TTML_DEVICE_CONFIG_REL = "tt-train/configs/training_configs/grpo_boolq_llama_1b_1dev.yaml"
MAX_SEQ_LEN = 2048

# Nonzero trace region required for tt-transformers decode trace; 50 MB matches
# the tt-transformers demo default.
_TRACE_REGION_SIZE = 50_000_000

REPO_ROOT = Path(__file__).resolve().parents[4]  # .../tt-metal


def load_device_config(device_config_rel: str = TTML_DEVICE_CONFIG_REL):
    """Parse the ttml training yaml; return ``(DeviceConfig, raw_dict)``."""
    raw = load_config(os.path.join(REPO_ROOT, device_config_rel))
    return DeviceConfig(raw), raw


def open_device(device_config) -> Any:
    """Open the ttml ``AutoContext`` mesh (enabling fabric when multi-device);
    return the ``ttnn.MeshDevice``. Pair with :func:`close_device`.

    Only enables fabric when it isn't already configured. Under tt-run the
    remote_rollout ``conftest.py`` ``_set_fabric_2d`` fixture, which must
    be requested via ``pytest.mark.usefixtures``, sets FABRIC_2D
    on every rank before the test body runs; calling ``enable_fabric`` again from just
    this rank (asymmetrically with the peer rank, which reaches the same
    ControlPlane through ``ttnn.open_mesh_device``) triggers the non-idempotent
    ``SetFabricConfig`` reinit branch in ``MetalEnvImpl::set_fabric_config``.
    That branch calls ``initialize_control_plane_impl`` → new ``ControlPlane``
    → ``run_physical_system_discovery`` (extra ``MPI_Barrier``), which the peer
    rank never makes, and hangs ``init_control_plane``. The proper fix is to
    make ``SetFabricConfig(same_value)`` idempotent upstream in metal_env.cpp;
    this guard keeps the tests working in the meantime.
    """
    if device_config.total_devices() > 1 and ttnn.get_fabric_config() == ttnn.FabricConfig.DISABLED:
        ttml.core.distributed.enable_fabric(device_config.total_devices())
    autograd_ctx = ttml.autograd.AutoContext.get_instance()
    autograd_ctx.open_device(device_config.mesh_shape, device_config.device_ids)
    return autograd_ctx.get_device()


def close_device() -> None:
    """Close the ``AutoContext`` device opened by :func:`open_device`."""
    ttml.autograd.AutoContext.get_instance().close_device()


class _TttSampler:
    """Adapter over :class:`TTTRolloutSampler` that forwards its attributes
    and adds a lazily-loaded ``.tokenizer`` so dummy-weight tests stay
    HF-auth-free (only tests that touch ``.tokenizer`` pay for the download)."""

    def __init__(self, worker: Any, model_source: str) -> None:
        self._worker = worker
        self._model_source = model_source

    @functools.cached_property
    def tokenizer(self) -> Any:
        # Reuse the ModelArgs tokenizer if already loaded; else load on demand.
        tok = getattr(self._worker.model_args[0], "tokenizer", None)
        if tok is not None:
            return tok
        return AutoTokenizer.from_pretrained(self._model_source)

    def __getattr__(self, name: str) -> Any:
        # Forward unknown attrs to the worker; guard ``_worker`` against
        # recursion before __init__ sets it.
        if name == "_worker":
            raise AttributeError(name)
        return getattr(self._worker, name)


def build_sampler(
    mesh_device: Any,
    *,
    dummy_weights: bool,
    max_batch_size: int = 1,
    max_seq_len: int = MAX_SEQ_LEN,
    model_source: str = MODEL_ID,
    instruct: bool = True,
    **sampler_kwargs: Any,
):
    """Build a :class:`TTTRolloutSampler` wrapped in :class:`_TttSampler`.

    Prefer ``dummy_weights=False``: dummy weights are random-initialized and
    converted on the host at every build, while real weights are read from the
    on-disk cache after the first build. Call from a module-scoped fixture so
    the cost is paid once per file.
    """
    if dummy_weights:
        # Skip the HF tokenizer; stop/pad IDs are immaterial here.
        stop_token_ids: Any = ()
        pad_token_id = 0
    else:
        stop_token_ids, pad_token_id = stop_and_pad(model_source)

    sampler_kwargs = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0, **sampler_kwargs}
    worker = TTTRolloutSampler(
        mesh_device=mesh_device,
        model_source=model_source,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        instruct=instruct,
        optimizations=bf16_attn_bfp8_mlp_optimizations,
        stop_token_ids=stop_token_ids,
        pad_token_id=pad_token_id,
        completions_per_prompt=1,
        max_completion_length=max_seq_len // 2,
        dummy_weights=dummy_weights,
        **sampler_kwargs,
    )
    return _TttSampler(worker, model_source)


@contextlib.contextmanager
def open_sampler(
    *,
    dummy_weights: bool,
    max_batch_size: int = 1,
    max_seq_len: int = MAX_SEQ_LEN,
    model_source: str = MODEL_ID,
    instruct: bool = True,
    mesh_shape: Optional[Sequence[int]] = None,
    **sampler_kwargs: Any,
):
    """Open the device, build a TTT sampler, and tear both down on exit.

    Cleanup order matters: drop the sampler (freeing its on-device tensors),
    GC, then close the mesh.
    """
    device_config, _ = load_device_config()
    # HARDWARE-SPECIFIC: open via ttnn (not ttml AutoContext) so we can request
    # the trace region the tt-transformers decode needs. Targets Blackhole
    # (p100 / BH loudbox); BH rejects DispatchCoreType.ETH ("COL axis is not
    # supported for ETH dispatch core type"), so let ttnn pick the arch default
    # (WORKER + COL on BH).
    mesh_device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(*(mesh_shape or device_config.mesh_shape)),
        trace_region_size=_TRACE_REGION_SIZE,
    )
    sampler = None
    try:
        sampler = build_sampler(
            mesh_device,
            dummy_weights=dummy_weights,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            model_source=model_source,
            instruct=instruct,
            **sampler_kwargs,
        )
        yield sampler
    finally:
        if sampler is not None:
            sampler.close()
        sampler = None
        gc.collect()
        ttnn.close_mesh_device(mesh_device)


def as_update_input(t, mesh_device):
    """Upload a natural-HF-shape tensor as the canonical ``.update()`` input:
    4D ``bfloat16`` ``ttnn.Tensor``, mesh-replicated, DRAM-interleaved,
    ``TILE_LAYOUT``. Casts non-bf16 and makes non-contiguous inputs contiguous.
    """
    if t.dtype != torch.bfloat16:
        t = t.to(torch.bfloat16)
    while t.dim() < 4:
        t = t.unsqueeze(0)
    return ttnn.from_torch(
        t.contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def to_torch_2d(t):
    """``ttnn.to_torch`` + strip leading unit dims to the natural ``(rows,
    cols)`` shape (TTT buffers are stored 4D as ``(1, 1, rows, cols)``)."""
    out = ttnn.to_torch(t)
    while out.dim() > 2 and out.shape[0] == 1:
        out = out.squeeze(0)
    return out


def generate_one(sampler, prompt_ids, *, max_new_tokens: int):
    """Single-prompt completion helper: return the generated token list.

    Sampling params (temperature/top_k/top_p) are baked into the worker at
    construction; per-call overrides are not supported.
    """
    return sampler.generate_tokens([prompt_ids], max_new_tokens=max_new_tokens)[0]
