# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# EXPLORATION (not for merge): UC6 15 s (REF2VA-H, 230849 rows, rung 240640) attention kernels only, dense ring SDPA vs
# sparse_ring_sdpa, each op traced on its own from random Q/K/V. The sparse variants read their block mask back so the
# kept work is measured, not estimated.
#
#   TT_METAL_OPERATION_TIMEOUT_SECONDS=300 pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_uc6_kernels.py

from __future__ import annotations

import statistics

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from ....models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry
from ....utils.tensor import bf16_tensor_2dshard
from .test_scratch_vsa_ref_policy import WH_RING_TRACE, _sparse_reference_videos
from .test_transformer_minimax_h3 import logical_length_tensor
from .test_vsa_attention_minimax_h3 import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_HEADS,
    QK_NORM_EPS,
    REF2VA_H_15S_SEGMENTS,
    _traced_replay_ms,
)

SEGMENTS = REF2VA_H_15S_SEGMENTS
GRID = (107, 24, 42)
RUNG = 240640
REF_SEGMENTS = (len(SEGMENTS) - 2,)

# name -> (kind, args)
VARIANTS = {
    "dense_q256k512": ("dense", (256, 512)),  # what the dense module runs
    "dense_q128k512": ("dense", (128, 512)),
    "dense_q64k512": ("dense", (64, 512)),  # the sparse op's Q geometry
    "sparse_main_s0.9": ("sparse", ("main", 0.9)),  # what VSA on main runs
    "sparse_main_s0.0": ("sparse", ("main", 0.0)),  # every block kept: the sparse op doing dense work
    "sparse_ref_s0.9": ("sparse", ("ref", 0.9)),  # reference videos sparse
    "sparse_all_s0.9": ("sparse", ("all", 0.9)),  # nothing exempt: ~10 % of blocks
    "sparse_all_s0.99": ("sparse", ("all", 0.99)),  # ~1 %: the op's floor
    # Forced Q blocks per core per pass (more passes): does the floor scale with the pass count?
    **{f"sparse_all_s0.99_qbpp{n}": ("sparse", ("all", 0.99, n)) for n in (8, 6, 4, 2)},
}


def _mask_stats(mask: ttnn.Tensor, geometry) -> str:
    """Kept (Q block, K block) pairs over valid pairs, from every device's mask; token-weighted when the padded
    per-shard numbering is the geometry's."""
    counts = geometry.valid_counts.double()
    n_valid = int((counts > 0).sum())
    bps = geometry.blocks_per_shard
    kept_blocks = 0
    kept_tokens = 0.0
    rows_total = 0
    shards = ttnn.get_device_tensors(mask)
    per_dev = []
    for dev, t in enumerate(shards):
        m = ttnn.to_torch(t.cpu()).to(torch.int64)  # [1, H, nb_pad, n_blocks_pad]
        if dev == 0:
            maxval = int(m.max())
            shape = tuple(m.shape)
        assert int(m.max()) <= 1, "expected one element per block"
        nb_pad = m.shape[2]
        cols = m.shape[3]
        m = m[..., :bps, :]  # local Q blocks of this shard
        kept = int(m.sum())
        kept_blocks += kept
        per_dev.append(kept)
        rows_total += m.shape[1] * bps
        if nb_pad == bps and cols >= geometry.n_blocks:
            kept_tokens += float((m[..., : geometry.n_blocks].double() * counts).sum())
    dense_pairs = NUM_HEADS * n_valid * n_valid
    dense_tokens = NUM_HEADS * float(counts.sum()) * n_valid  # per Q block, all real key tokens
    frac_tok = kept_tokens / dense_tokens if kept_tokens else float("nan")
    return (
        f"mask{shape} max={maxval} kept_block_frac={kept_blocks / dense_pairs:.4f} "
        f"kept_token_frac~={frac_tok:.4f} per_dev_min/max={min(per_dev)}/{max(per_dev)}"
    )


@WH_RING_TRACE
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_scratch_vsa_uc6_kernels(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, variant, reset_seeds):
    kind, args = VARIANTS[variant]
    sp = tuple(mesh_device.shape)[sp_axis]
    tp = tuple(mesh_device.shape)[tp_axis]
    seq_len = sum(SEGMENTS) + GRID[0] * GRID[1] * GRID[2]
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp),
        cfg_parallel=None,
    )
    sparsity = args[1] if kind == "sparse" else 0.9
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
        vsa_config=MiniMaxH3VSAConfig(sparsity=sparsity) if kind == "sparse" else None,
    )
    shard = {sp_axis: 2, tp_axis: 1}
    q, k, v = (
        bf16_tensor_2dshard(torch.randn(1, NUM_HEADS, RUNG, HEAD_DIM), device=mesh_device, shard_mapping=shard)
        for _ in range(3)
    )
    rows = RUNG // sp
    extra = ""

    if kind == "dense":
        q_chunk, k_chunk = args
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(*model.sdpa_worker_grid),
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
            min_blocked_pack_tiles=2,
        )
        tt_logical_n = logical_length_tensor(mesh_device, seq_len)
        default = model._ring_sdpa_program_config(rows)
        extra = f"module_default=q{default.q_chunk_size}k{default.k_chunk_size}"

        def op():
            out, _p, _l = ttnn.transformer.ring_joint_scaled_dot_product_attention(
                input_tensor_q=q,
                input_tensor_k=k,
                input_tensor_v=v,
                joint_tensor_q=model.dummy_joint_input,
                joint_tensor_k=model.dummy_joint_input,
                joint_tensor_v=model.dummy_joint_input,
                persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(
                    k.shape, 2, model.sp_mesh_axis, dtype=k.dtype, capacity=model.kv_gather_capacity
                ),
                persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(
                    v.shape, 2, model.sp_mesh_axis, dtype=v.dtype, capacity=model.kv_gather_capacity
                ),
                joint_strategy="rear",
                logical_n=tt_logical_n,
                program_config=cfg,
                compute_kernel_config=model.sdpa_compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(model.sp_mesh_axis),
                num_links=ccl_manager.num_links,
                cluster_axis=model.sp_mesh_axis,
                mesh_device=mesh_device,
                topology=ccl_manager.topology,
                subdevice_id=ccl_manager.ccl_sub_device_id,
                ccl_core_grid_offset=(model.sdpa_worker_grid[0], 0),
                use_column_major_ccl=True,
                dynamic_local_n=False,
            )
            return out

    else:
        policy = args[0]
        qbpp = args[2] if len(args) > 2 else None
        geometry = build_vsa_geometry(SEGMENTS, GRID, sp_factor=sp, padded_len=RUNG)
        if policy == "ref":
            _sparse_reference_videos(geometry, SEGMENTS, REF_SEGMENTS)
        elif policy == "all":
            geometry.is_exempt[:] = False
            geometry.is_candidate[:] = geometry.valid_counts > 0
        prepass = VSAPrepass(
            rung=RUNG,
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
        extra = f"q{cfg.q_chunk_size}k{cfg.k_chunk_size} exempt={int(geometry.is_exempt.sum())} " + _mask_stats(
            routing["block_mask"], geometry
        )

        def op():
            if qbpp is None:
                return model._sparse_attention(q, k, v, routing)
            real = ttnn.transformer.sparse_ring_sdpa
            ttnn.transformer.sparse_ring_sdpa = lambda *a, **kw: real(*a, q_blocks_per_pass=qbpp, **kw)
            try:
                return model._sparse_attention(q, k, v, routing)
            finally:
                ttnn.transformer.sparse_ring_sdpa = real

    ttnn.deallocate(op())
    ttnn.synchronize_device(mesh_device)
    times = _traced_replay_ms(mesh_device, op)
    logger.info(
        f"RESULT variant={variant} op_ms={statistics.median(times):.2f} min={min(times):.2f} max={max(times):.2f} "
        f"rows/dev={rows} {extra}"
    )
