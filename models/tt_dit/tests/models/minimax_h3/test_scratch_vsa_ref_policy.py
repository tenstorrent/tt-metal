# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# EXPLORATION (not for merge): why VSA does not beat dense on the Wormhole 4x8 for FastH3 Omni ref2va.
#
# One MiniMaxH3Attention (prepass + sparse op + gate + to_out for VSA; ring SDPA + to_out for dense) at the campaign's
# request layouts, timed as captured traces. Modes:
#   dense_own    dense at the rung dense serves the request at
#   dense_vsa    dense at the rung VSA serves it at (separates rung inflation from attention cost)
#   vsa_main     main's policy: every prefix tile, reference videos included, is exempt (dense row, always-kept key)
#   vsa_ref      FastVideo's trained p2_multi_region policy, approximated: reference-video tiles become sparse
#                queries and top-k candidates. One shared top-k over target + reference tiles keeps the same number of
#                blocks as the trained per-region top-k (10 % of each); only which blocks differ, not the work.
#   vsa_sub      vsa_main split into prepass / sparse op / gate+out
#
#   TT_METAL_OPERATION_TIMEOUT_SECONDS=300 pytest -s models/tt_dit/tests/models/minimax_h3/test_scratch_vsa_ref_policy.py

from __future__ import annotations

import math
import statistics

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention as TorchAttention
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention, prepare_rope_tables
from ....models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8, select_bucket
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, chop_prefix_segments, vsa_min_padded_len
from ....utils.tensor import bf16_tensor_2dshard
from .common import _BH_ONLY, _WH_ONLY, ROPE_FREQ_DIM, ROPE_THETA, _ring_4k, _ring_8k, grid_position_ids, upload_rope
from .test_transformer_minimax_h3 import logical_length_tensor
from .test_vsa_attention_minimax_h3 import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_HEADS,
    QK_NORM_EPS,
    REF2VA_H_15S_SEGMENTS,
    REF2VA_M_10S_SEGMENTS,
    SPARSITY,
    _traced_replay_ms,
)

FRAME = 24 * 42  # 1344x768 latent tokens per frame

WH_RING_TRACE = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            4,
            {**_ring_4k, "trace_region_size": 200_000_000},
            ttnn.Topology.Ring,
            True,
            id="wh4x8_fsdp1",
            marks=_WH_ONLY,
        ),
        # One BH Galaxy, same mesh and TP4/SP8 axes as WH: 2 links, 8 KB router payload (GALAXY_RING's BH 4x8 row).
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "trace_region_size": 200_000_000},
            ttnn.Topology.Ring,
            True,
            id="bh4x8_fsdp1",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


def _synthetic(dense_rows: int, ref_video_rows: int, audio_rows: int) -> tuple[int, ...]:
    return (dense_rows - audio_rows, ref_video_rows, audio_rows)


# name -> (prefix segments, latent frames, indices of the segments that are reference video)
CASES = {
    # Real server layouts (main's test constants): UC6 15 s = 230849 rows, UC5 10 s = 132191 rows.
    "uc6_15s": (REF2VA_H_15S_SEGMENTS, 107, (len(REF2VA_H_15S_SEGMENTS) - 2,)),
    "uc5_10s": (REF2VA_M_10S_SEGMENTS, 72, (len(REF2VA_M_10S_SEGMENTS) - 4, len(REF2VA_M_10S_SEGMENTS) - 2)),
    # From the logged packed length and condition rows (175410 / 57456, 125563 / 13104).
    "uc7_15s": (_synthetic(175410 - 57456 - 107 * FRAME, 57456, 2330), 107, (1,)),
    "uc4_15s": (_synthetic(125563 - 13104 - 107 * FRAME, 13104, 2330), 107, (1,)),
    # test_pdd_ref2va_end_to_end[15s_768p] (pshah 069337f4716, "3.74 s/forward VSA vs 6.06 dense"): one reference
    # image, no reference video or audio. ~111 K rows, rung 125440.
    "pdd_1img_15s": ((6, 1010, 2330), 107, ()),
    # Rung inflation: dense serves 167867 rows at 173824, VSA at 204544.
    "uc5_15s": (_synthetic(167867 - 47376 - 107 * FRAME, 47376, 2330), 107, (1,)),
}


def _sparse_reference_videos(geometry, segments, ref_segments) -> None:
    """Turn the reference-video prefix tiles into sparse queries and top-k candidates (in place)."""
    sp, bps = geometry.sp_factor, geometry.blocks_per_shard
    tile = 0
    for i, seg in enumerate(segments):
        n = len(chop_prefix_segments((seg,)))
        if i in ref_segments:
            for t in range(tile, tile + n):
                block = (t % sp) * bps + t // sp
                geometry.is_exempt[block] = False
                geometry.is_candidate[block] = True
        tile += n


def _work_fraction(geometry) -> float:
    """Kept (query row x key row) pairs over dense, from the geometry's flags and the shared top-k."""
    counts = geometry.valid_counts.double()
    exempt = geometry.is_exempt
    cand = geometry.is_candidate
    n = counts.sum()
    dense_rows = counts[exempt].sum()
    cand_rows = counts[cand].sum()
    k = max(1, math.ceil((1 - SPARSITY) * int(cand.sum())))
    mean_cand = cand_rows / int(cand.sum())
    kept = dense_rows * n + cand_rows * (dense_rows + k * mean_cand)
    return float(kept / (n * n))


@WH_RING_TRACE
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("mode", ["dense_own", "dense_vsa", "vsa_main", "vsa_ref", "vsa_sub"])
def test_scratch_vsa_ref_policy(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, case, mode, reset_seeds
) -> None:
    segments, frames, ref_segments = CASES[case]
    grid = (frames, 24, 42)
    sp = tuple(mesh_device.shape)[sp_axis]
    tp = tuple(mesh_device.shape)[tp_axis]
    seq_len = sum(segments) + math.prod(grid)
    ladder = MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8
    vsa_rung = select_bucket(vsa_min_padded_len(segments, grid, sp), ladder)
    own_rung = select_bucket(seq_len, ladder)
    vsa = mode.startswith("vsa")
    rung = own_rung if mode == "dense_own" else vsa_rung

    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tp),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=sp),
        cfg_parallel=None,
    )
    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    rope_cos, rope_sin = rope(grid_position_ids(rung))
    model = MiniMaxH3Attention(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=rope_cos.shape[-1],
        qk_norm_eps=QK_NORM_EPS,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=is_fsdp,
        vsa_config=MiniMaxH3VSAConfig(sparsity=SPARSITY) if vsa else None,
    )
    logger.info(f"use_exp_ring_sdpa={getattr(model, 'use_exp_ring_sdpa', None)} grid={model.sdpa_worker_grid}")
    torch.manual_seed(0)
    torch_model = TorchAttention(hidden_size=HIDDEN_SIZE, heads=NUM_HEADS, dim_head=HEAD_DIM, qk_norm_eps=QK_NORM_EPS)
    state = dict(torch_model.state_dict())
    if vsa:
        state["to_gate_compress.weight"] = 0.02 * torch.randn(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE)
    model.load_torch_state_dict(state)

    work = 1.0
    geometry = None
    if vsa:
        geometry = build_vsa_geometry(segments, grid, sp_factor=sp, padded_len=rung)
        if mode == "vsa_ref":
            _sparse_reference_videos(geometry, segments, ref_segments)
        work = _work_fraction(geometry)
        prepass = VSAPrepass(
            rung=rung,
            sp_factor=sp,
            sparsity=SPARSITY,
            num_heads=NUM_HEADS // tp,
            head_dim=HEAD_DIM,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
        )
        prepass.update(geometry, traced=False)
        model.set_vsa_prepass(prepass)

    # Timing only: random activations, RoPE over the rung's rows.
    cos_t, sin_t = prepare_rope_tables(rope_cos, rope_sin, HEAD_DIM)
    tt_cos, tt_sin = upload_rope(cos_t, sin_t, mesh_device=mesh_device, sp_axis=sp_axis)
    tt_x = bf16_tensor_2dshard(
        torch.randn(1, 1, rung, HIDDEN_SIZE), device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 3}
    )
    logical_n = geometry.logical_n if geometry is not None else seq_len
    tt_logical_n = logical_length_tensor(mesh_device, logical_n)

    def full():
        return model(tt_x, logical_n=tt_logical_n, rope_cos=tt_cos, rope_sin=tt_sin)

    ttnn.deallocate(full())
    ttnn.synchronize_device(mesh_device)
    ms = statistics.median(_traced_replay_ms(mesh_device, full))
    msg = (
        f"RESULT case={case} mode={mode} seq={seq_len} rung={rung} own_rung={own_rung} work={work:.3f} "
        f"attention_ms={ms:.2f}"
    )

    if mode == "vsa_sub":
        # The pieces of the VSA path, each traced on its own from the module's own Q/K/V.
        rows = rung // sp
        heads = NUM_HEADS // tp
        q = bf16_tensor_2dshard(
            torch.randn(1, NUM_HEADS, rung, HEAD_DIM), device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 1}
        )
        k = bf16_tensor_2dshard(
            torch.randn(1, NUM_HEADS, rung, HEAD_DIM), device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 1}
        )
        v = bf16_tensor_2dshard(
            torch.randn(1, NUM_HEADS, rung, HEAD_DIM), device=mesh_device, shard_mapping={sp_axis: 2, tp_axis: 1}
        )
        assert q.shape[2] == rows and q.shape[1] == heads, q.shape

        def prepass_only():
            out = model.vsa_prepass(q, k, v)
            ttnn.deallocate(out["coarse_out"])
            return out["block_mask"]

        routing = model.vsa_prepass(q, k, v)

        def fine_only():
            return model._sparse_attention(q, k, v, routing)

        for name, fn in (("prepass", prepass_only), ("sparse_op", fine_only)):
            ttnn.deallocate(fn())
            ttnn.synchronize_device(mesh_device)
            msg += f" {name}_ms={statistics.median(_traced_replay_ms(mesh_device, fn)):.2f}"
    logger.info(msg)
