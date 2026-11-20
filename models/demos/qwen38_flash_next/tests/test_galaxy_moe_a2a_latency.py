# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device latency of the MoE all_to_all dispatch / combine at the one-user-per-chip decode, on the Galaxy (8, 4).

Flash-Next dims, 512 experts, random weights, the tensors and arguments of Qwen38MoE._routed_partial. Each mesh row
holds its 4 users side by side, one token each (a slot decode step), or 32 tokens per row for comparison. Each target
is captured in a trace and replayed: WARMUP_REPLAYS, then REPLAYS back to back and one synchronize, median over
REPEATS of the time per replay, so the host does not dispatch per op (as in the traced decode).

  dispatch          all_to_all_dispatch of the row's tokens (x and expert ids row-major, as _routed_partial passes them)
  combine-untilize  all_to_all_combine_untilize of the tiled expert outputs (hit blocks only)
  combine           all_to_all_combine (fast metadata scan) of the untilized expert outputs
  routed            Qwen38MoE._routed_partial: dispatch, experts, combine and the layout conversions around them
  moe               Qwen38MoE.forward: router, routed experts, shared expert, add, TP all-reduce

The kernels are JIT-built from the tree the test runs in (its working directory), so running the same file from two
checkouts compares their kernels:

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_a2a_latency.py -s | grep MOE_A2A_LATENCY

"""

import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE

# One user per chip: a mesh row's users side by side, one decode token each.
SLOT_DECODE_TOKENS_PER_ROW = GALAXY_MESH[1]
TRACE_REGION_BYTES = 64 << 20
WARMUP_REPLAYS = 10
REPLAYS = 100
REPEATS = 5


def _free(out):
    for t in out if isinstance(out, (tuple, list)) else (out,):
        ttnn.deallocate(t)


def replay_ms(mesh_device, call):
    """Median device time per replay (ms) of call() captured in a trace."""
    _free(call())  # compiles every program
    ttnn.synchronize_device(mesh_device)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = call()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for _ in range(WARMUP_REPLAYS):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        samples = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            samples.append((time.perf_counter() - t0) * 1e3 / REPLAYS)
        return statistics.median(samples)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        _free(out)


def _dispatch_inputs(moe, x, indices):
    """x and the expert ids row-major, as Qwen38MoE._routed_partial hands them to all_to_all_dispatch."""
    n, k = x.shape[-2], moe.cfg.top_k
    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    idx_rm = ttnn.to_layout(ttnn.reshape(indices, (1, 1, n, k)), ttnn.ROW_MAJOR_LAYOUT)
    if idx_rm.dtype != ttnn.uint16:
        idx_u16 = ttnn.typecast(idx_rm, ttnn.uint16)
        ttnn.deallocate(idx_rm)
        idx_rm = idx_u16
    return x_rm, idx_rm


def _dispatch(moe, x_rm, idx_rm):
    return ttnn.all_to_all_dispatch(
        x_rm,
        idx_rm,
        moe.mapping,
        cluster_axis=moe.cfg.ep_axis,
        output_concat_dim=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _combine(moe, out, metadata):
    return ttnn.all_to_all_combine(
        out,
        metadata,
        moe.mapping,
        cluster_axis=moe.cfg.ep_axis,
        output_shard_dim=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        fast_metadata_scan=True,
    )


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("tokens_per_row", [SLOT_DECODE_TOKENS_PER_ROW, 32], ids=["slot-decode", "32-per-row"])
@pytest.mark.parametrize("target", ["dispatch", "combine-untilize", "combine", "routed", "moe"])
def test_moe_a2a_latency(mesh_device, target, tokens_per_row):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    assert not moe.uses_sparse_experts(tokens_per_row), "decode-sized calls run the dense routed path"
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens_per_row, cfg.hidden_size).to(torch.bfloat16))
    indices, weights = moe.route(x)
    x_rm, idx_rm = _dispatch_inputs(moe, x, indices)
    keep = [x, indices, weights, x_rm, idx_rm]

    if target == "dispatch":
        call = lambda: _dispatch(moe, x_rm, idx_rm)
    elif target in ("combine-untilize", "combine"):
        # The combine side's inputs: the metadata of one dispatch, and tiled expert outputs [experts per device, 1,
        # dispatched rows, H] (random: the combine moves rows, it does not look at their values).
        dispatched, metadata = _dispatch(moe, x_rm, idx_rm)
        ttnn.deallocate(dispatched)
        m = tokens_per_row * moe.ep_size
        out_tiled = ttnn.from_torch(
            torch.randn(moe.experts_per_device, 1, m, cfg.hidden_size).to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        keep += [metadata, out_tiled]
        if target == "combine-untilize":
            call = lambda: ttnn.all_to_all_combine_untilize(out_tiled, metadata, moe.mapping)
        else:
            out_rm = ttnn.all_to_all_combine_untilize(out_tiled, metadata, moe.mapping)
            keep.append(out_rm)
            call = lambda: _combine(moe, out_rm, metadata)
    elif target == "routed":
        call = lambda: moe._routed_partial(x, indices, weights)
    else:
        call = lambda: moe.forward(x)

    ms = replay_ms(mesh_device, call)
    print(
        f"MOE_A2A_LATENCY target={target} tokens_per_row={tokens_per_row} us_per_call={ms * 1e3:.1f} "
        f"ms_per_48_layers={ms * 48:.2f}",
        flush=True,
    )
    _free(keep)


# all_to_all_dispatch around the reader's switch between reading only the selected mapping rows (tokens x k < 512
# rows) and the whole table: (token, k) pairs per device 40, 320, 480 (just below), 520 (just above) and 1280. Run it
# from main and from this branch: at 520 and 1280 both read the whole table (a control).
# Expert overlap: "random" tokens select mostly different experts; "same" repeats one token across the row, so every
# token selects the same k experts (the most repeated mapping rows).
CROSSOVER_TOKENS_PER_ROW = [4, 32, 48, 52, 128]


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("overlap", ["random", "same"])
@pytest.mark.parametrize("tokens_per_row", CROSSOVER_TOKENS_PER_ROW, ids=lambda n: f"{n}-per-row")
def test_dispatch_crossover(mesh_device, tokens_per_row, overlap):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))
    tokens_per_row_drawn = tokens_per_row if overlap == "random" else 1
    x = torch.randn(rows, 1, tokens_per_row_drawn, cfg.hidden_size).expand(rows, 1, tokens_per_row, cfg.hidden_size)
    x = to_rows(mesh_device, x.contiguous().to(torch.bfloat16))
    indices, weights = moe.route(x)
    x_rm, idx_rm = _dispatch_inputs(moe, x, indices)
    ms = replay_ms(mesh_device, lambda: _dispatch(moe, x_rm, idx_rm))
    pairs = tokens_per_row * cfg.num_experts_per_tok
    print(
        f"MOE_A2A_LATENCY target=dispatch-crossover overlap={overlap} tokens_per_row={tokens_per_row} pairs={pairs} "
        f"mapping_rows={cfg.num_experts} us_per_call={ms * 1e3:.1f}",
        flush=True,
    )
    _free([x, indices, weights, x_rm, idx_rm])
