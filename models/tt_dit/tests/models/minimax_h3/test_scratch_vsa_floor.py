# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# EXPLORATION (not for merge): where sparse_ring_sdpa's fixed floor comes from. The op at ~1 % and ~0.1 % kept
# (nothing exempt) across the ref2va ladder, so the floor's scaling with rows/device shows whether it is per K piece
# (linear) or per (Q block, K piece) (quadratic); and the K/V ring all-gather alone at each size.
#
#   TT_METAL_OPERATION_TIMEOUT_SECONDS=300 pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_floor.py

from __future__ import annotations

import math
import statistics

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from ....models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, vsa_min_padded_len
from ....utils.tensor import bf16_tensor_2dshard
from .test_scratch_vsa_ref_policy import WH_RING_TRACE
from .test_vsa_attention_minimax_h3 import HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, QK_NORM_EPS, _traced_replay_ms

SEGMENTS = (2330,)  # one dense prefix segment (made sparse below with everything else)
RUNGS = (65280, 106496, 147712, 204544, 240640)
VARIANTS = ("sparse_s0.99", "sparse_s0.999", "allgather_kv")


def _frames_for(rung: int, sp: int) -> int:
    f = (rung - sum(SEGMENTS)) // (24 * 42)
    while vsa_min_padded_len(SEGMENTS, (f, 24, 42), sp) > rung:
        f -= 1
    return f


@WH_RING_TRACE
@pytest.mark.parametrize("rung", RUNGS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_scratch_vsa_floor(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, rung, variant, reset_seeds):
    sp = tuple(mesh_device.shape)[sp_axis]
    tp = tuple(mesh_device.shape)[tp_axis]
    rows = rung // sp
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    shard = {sp_axis: 2, tp_axis: 1}

    if variant == "allgather_kv":
        # K and V together (heads stacked): the bytes the ring gathers for one attention op.
        kv = bf16_tensor_2dshard(torch.randn(1, 2 * NUM_HEADS, rung, HEAD_DIM), device=mesh_device, shard_mapping=shard)

        def op():
            return ccl_manager.all_gather(kv, dim=2, mesh_axis=sp_axis, use_hyperparams=True)

        extra = f"gathered_MB/dev={2 * NUM_HEADS // tp * rung * HEAD_DIM * 2 * (sp - 1) / sp / 1e6:.0f}"
    else:
        sparsity = float(variant.split("_s")[1])
        parallel_config = DiTParallelConfig(
            tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp),
            sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp),
            cfg_parallel=None,
        )
        model = MiniMaxH3Attention(
            hidden_size=HIDDEN_SIZE,
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=HEAD_DIM // 2,
            qk_norm_eps=QK_NORM_EPS,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=is_fsdp,
            vsa_config=MiniMaxH3VSAConfig(sparsity=sparsity),
        )
        q, k, v = (
            bf16_tensor_2dshard(torch.randn(1, NUM_HEADS, rung, HEAD_DIM), device=mesh_device, shard_mapping=shard)
            for _ in range(3)
        )
        grid = (_frames_for(rung, sp), 24, 42)
        geometry = build_vsa_geometry(SEGMENTS, grid, sp_factor=sp, padded_len=rung)
        geometry.is_exempt[:] = False
        geometry.is_candidate[:] = geometry.valid_counts > 0
        prepass = VSAPrepass(
            rung=rung,
            sp_factor=sp,
            sparsity=sparsity,
            num_heads=NUM_HEADS // tp,
            head_dim=HEAD_DIM,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
        )
        prepass.update(geometry, traced=False)
        model.set_vsa_prepass(prepass)
        routing = prepass(q, k, v)
        ttnn.deallocate(routing["coarse_out"])
        cfg = model._vsa_program_config(rows)
        n_cand = int(geometry.is_candidate.sum())
        keep = max(1, math.ceil((1 - sparsity) * n_cand))
        q_blocks = rows // 64
        pieces = math.ceil(rows / cfg.k_chunk_size) * sp
        extra = (
            f"q{cfg.q_chunk_size}k{cfg.k_chunk_size} seq={sum(SEGMENTS) + math.prod(grid)} kept_blocks/qblock={keep} "
            f"q_blocks/dev/head={q_blocks} pieces/head={pieces}"
        )

        def op():
            return model._sparse_attention(q, k, v, routing)

    ttnn.deallocate(op())
    ttnn.synchronize_device(mesh_device)
    times = _traced_replay_ms(mesh_device, op)
    logger.info(
        f"RESULT variant={variant} rung={rung} rows/dev={rows} op_ms={statistics.median(times):.2f} "
        f"min={min(times):.2f} max={max(times):.2f} {extra}"
    )
