# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device latency (and bitwise check vs plain decode) of one MoE layer at speculative verify shapes, on the Galaxy (8, 4): what each extra verify input
per user costs in the MoE (Task 104).

A verify step of width k gives every user k + 1 rows, so each mesh row's MoE call takes cols * (k + 1) tokens and the
expert-parallel dispatch gathers m = 8 * cols * (k + 1) rows per chip (32 at k = 0, a plain decode step). The decode
tunings assume one tile row (m = 32): intermediates in L1 (decode_l1), the per-expert split as a view (decode_glue);
at k >= 1 the routed path takes DRAM intermediates and 16 slices + a concat. Measured per k, traced (the replay
method of test_galaxy_moe_decode_latency), with the serving defaults (multicore router, fused shared expert, decode
L1 / glue / matmul configs on):

  full-moe   Qwen38MoE.forward: router, routed experts, shared expert, add, TP all-reduce
  router     Qwen38MoE.route
  routed     Qwen38MoE._routed_partial on precomputed routing: dispatch, tilize, expert matmuls, combine, weighted sum
  shared     Qwen38MoE._shared_partial

The routed down projection at k >= 1, three ways (the serving path is `routed`):

  routed                one tile row at a time (tt/moe.py row_tiled_down, the default since 2026-11-26): each 32-row
                        slice split as a view, on the decode step's tuned program (matmul_configs routed_down)
  routed-whole-default  the whole m at once: 16 slices + concat, the default matmul program (the path before)
  routed-whole-tuned    the whole m at once: 16 slices + concat, the tuned 1D program with per_core_M = m / 32 (reads
                        each expert's weights once, where row-tiled reads them m / 32 times)

The L1 intermediates are kept up to m = 128 in all three (tt/moe.py L1_ROUTED_MAX_ROWS, measured 2026-11-26).

Random weights: today's routed path computes all local experts for every dispatched row whatever the routing, so its
cost does not depend on which experts are picked. Prints `MOE_VERIFY_ROWS ...` lines; per extra input over the 48
layers = (ms(k) - ms(0)) / k * 48.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_verify_rows.py -s | grep MOE_VERIFY_ROWS
"""

from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tests.test_galaxy_moe_decode_latency import TRACE_REGION_BYTES, replay_ms
from models.demos.qwen38_flash_next.tt.matmul_configs import DECODE_CONFIGS, DECODE_MATMULS, check, mcast_1d_config
from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI2, MoEConfig, Qwen38MoE, row_tiled_down, split_experts

USERS_PER_ROW = GALAXY_MESH[1]
MODEL_MOE_LAYERS = 48
MAX_K = 3


ROUTED_VARIANTS = ("routed-whole-default", "routed-whole-tuned")


def _down_whole_tuned(moe, act, m, mem):
    """The whole-m down projection on the tuned 1D program of routed_down with per_core_M = m / 32 (a sweep candidate
    against the row-tiled serving path; at m = 32 it is the decode step's program)."""
    cfg, epd = moe.cfg, moe.experts_per_device
    per_expert, act = split_experts(act, epd, cfg.inter, mem, as_view=m == ttnn.TILE_SIZE)
    grid, in0_block_w = DECODE_CONFIGS["routed_down"]
    mm = replace(DECODE_MATMULS["routed_down"], m=m, k=cfg.inter, n=cfg.hidden, batch=epd)
    config = mcast_1d_config(mm, grid, in0_block_w)
    problems = check(mm, config, moe.grid)
    assert not problems, f"routed-whole-tuned at m = {m}: {problems}"
    out = ttnn.matmul(
        per_expert, moe.w_down, program_config=config, compute_kernel_config=COMPUTE_HIFI2, memory_config=mem
    )
    ttnn.deallocate(act)
    return out


def _serving_moe(mesh_device):
    cfg = ref.text_config()
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        multicore_router=True,
        fused_shared_expert=True,
        decode_l1=True,
        decode_glue=True,
        decode_matmul_configs=True,
    )
    return cfg, Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(ref.moe(cfg)))


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("k", list(range(MAX_K + 1)))
@pytest.mark.parametrize(
    "target", ["full-moe", "router", "routed", "routed-whole-default", "routed-whole-tuned", "shared"]
)
def test_moe_verify_rows(mesh_device, target, k):
    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    n = USERS_PER_ROW * (k + 1)  # tokens per mesh row (token-major verify rows)
    m = n * moe.ep_size  # rows each chip's experts take after dispatch
    x = to_rows(mesh_device, torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16))
    indices = weights = None
    if target.startswith("routed"):
        indices, weights = moe.route(x)
    if target == "routed-whole-default":
        moe._routed_down = moe._down_one
    if target == "routed-whole-tuned":
        moe._routed_down = lambda act, n_, m_, mem: _down_whole_tuned(moe, act, m_, mem)
    calls = {
        "full-moe": lambda: moe.forward(x),
        "router": lambda: moe.route(x),
        "shared": lambda: moe._shared_partial(x),
    }
    calls.update({t: (lambda: moe._routed_partial(x, indices, weights)) for t in ("routed", *ROUTED_VARIANTS)})
    ms = replay_ms(mesh_device, calls[target])
    path = "l1" if moe._routed_memory_config(m) == ttnn.L1_MEMORY_CONFIG else "dram"
    down = (
        target.removeprefix("routed-")
        if target in ROUTED_VARIANTS
        else ("row-tiled" if row_tiled_down(m, True) else "one")
    )
    print(
        f"MOE_VERIFY_ROWS target={target} k={k} tokens_per_row={n} dispatched_rows={m} routed_intermediates={path} "
        f"down={down} "
        f"ms_per_layer={ms:.4f} ms_per_{MODEL_MOE_LAYERS}_layers={ms * MODEL_MOE_LAYERS:.3f}",
        flush=True,
    )
    for t in (x, indices, weights):
        if t is not None:
            ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("k", list(range(1, MAX_K + 1)))
def test_moe_rows_bitwise_vs_plain(mesh_device, k):
    """The same 4 tokens per mesh row through the MoE alone (a plain decode step's shape, m = 32 dispatched rows) and
    as the first rows of a width-k verify call (m = 32 (k + 1)): bitwise equal unless the verify shape runs other
    programs. Until 2026-11-26 the routed down projection lost its tuned decode config above one tile row of
    dispatched rows (11-26 morning: 75 / 10240 values differed); it now runs one tile row at a time on the decode
    program (row_tiled_down), so its rows round as the plain step's. The gate / up matmuls still pick their default
    program by shape; a different K blocking there can still round bf16 outputs differently (a suspect for
    speculative outputs leaving plain greedy at near-ties). Prints MOE_ROWS_BITWISE; asserts nothing about equality,
    only that the outputs are close."""
    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    n = USERS_PER_ROW * (k + 1)
    host = torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16)
    big = to_rows(mesh_device, host)
    small = to_rows(mesh_device, host[:, :, :USERS_PER_ROW].contiguous())
    out_big, out_small = moe.forward(big), moe.forward(small)
    a = ttnn.to_torch(ttnn.get_device_tensors(out_big)[0]).float()[..., :USERS_PER_ROW, :]
    b = ttnn.to_torch(ttnn.get_device_tensors(out_small)[0]).float()
    diff = (a - b).abs()
    equal = bool(torch.equal(a, b))
    print(
        f"MOE_ROWS_BITWISE k={k} dispatched_rows={n * moe.ep_size} vs {USERS_PER_ROW * moe.ep_size} bitwise={equal} "
        f"max_abs_diff={diff.max().item():.3e} differing={int((diff > 0).sum())}/{diff.numel()}",
        flush=True,
    )
    assert diff.max().item() <= 0.05 * b.abs().max().item() + 1e-3, "verify-shape MoE rows far from plain decode's"
    for t in (big, small, out_big, out_small):
        ttnn.deallocate(t)


def _chip0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _diff(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return f"bitwise={bool(torch.equal(a, b))} differing={int((d > 0).sum())}/{d.numel()} max={d.max().item():.3e}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("k", [1, 3])
def test_moe_rows_bitwise_by_stage(mesh_device, k):
    """Where the verify-shape MoE leaves the plain step's rounding (test_moe_rows_bitwise_vs_plain: 75 / 10240 values
    differ at every k, before and after the row-tiled down projection): the same 4 tokens per mesh row through each
    stage at the plain shape (4 tokens per row) and as the first rows of a width-k verify call, compared on chip 0.
    Stages: router (indices, weights), the combine output (each token's k expert outputs: dispatch + gate / up + down
    + combine), the routing-weight sum (weighted_sum_over_k), the routed partial, the shared partial, their sum and the
    cross-column all_reduce (forward). Prints MOE_STAGE lines; asserts nothing."""
    from models.demos.qwen38_flash_next.tt import moe as moe_module

    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    u = USERS_PER_ROW
    n = u * (k + 1)
    host = torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16)
    shapes = {"verify": to_rows(mesh_device, host), "plain": to_rows(mesh_device, host[:, :, :u].contiguous())}
    seen = {}
    real_sum = moe_module.weighted_sum_over_k

    def capture(combined, weights, expand, mask, memory_config):
        seen["combined"] = _chip0(combined)  # ROW_MAJOR [k, 1, N, H]
        out = real_sum(combined, weights, expand, mask, memory_config)
        seen["weighted_sum"] = _chip0(out)
        return out

    moe_module.weighted_sum_over_k = capture
    got = {}
    try:
        for name, x in shapes.items():
            seen.clear()
            indices, weights = moe.route(x)
            routed = moe._routed_partial(x, indices, weights)
            shared = moe._shared_partial(x)
            total = ttnn.add(routed, shared, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = moe.forward(x)
            got[name] = {
                "router indices": _chip0(indices)[..., :u, :],
                "router weights": _chip0(weights)[..., :u, :],
                "expert outputs (combine)": seen["combined"][:, :, :u],
                "routing-weight sum": seen["weighted_sum"][..., :u, :],
                "routed partial": _chip0(routed)[..., :u, :],
                "shared partial": _chip0(shared)[..., :u, :],
                "routed + shared": _chip0(total)[..., :u, :],
                "all_reduce (forward)": _chip0(out)[..., :u, :],
            }
            for t in (indices, weights, routed, shared, total, out):
                ttnn.deallocate(t)
    finally:
        moe_module.weighted_sum_over_k = real_sum
    for stage in got["plain"]:
        print(f"MOE_STAGE k={k} stage={stage!r}: {_diff(got['verify'][stage], got['plain'][stage])}", flush=True)
    for x in shapes.values():
        ttnn.deallocate(x)
