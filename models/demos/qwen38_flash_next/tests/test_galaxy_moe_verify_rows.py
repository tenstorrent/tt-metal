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

plus `routed-l1`: the routed part with the L1 intermediates kept up to m = 128 (k <= 3), an A/B of the decode_l1
limit (the split stays slices + concat: a view needs m = 32). Since 2026-11-26 the default keeps L1 to 128 rows too
(tt/moe.py L1_ROUTED_MAX_ROWS, from this A/B), so both targets now run the same path.

Random weights: today's routed path computes all local experts for every dispatched row whatever the routing, so its
cost does not depend on which experts are picked. Prints `MOE_VERIFY_ROWS ...` lines; per extra input over the 48
layers = (ms(k) - ms(0)) / k * 48.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_verify_rows.py -s | grep MOE_VERIFY_ROWS
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tests.test_galaxy_moe_decode_latency import TRACE_REGION_BYTES, replay_ms
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE

USERS_PER_ROW = GALAXY_MESH[1]
MODEL_MOE_LAYERS = 48
MAX_K = 3
# The A/B limit of the routed path's L1 intermediates: k <= 3 (m = 128 dispatched rows).
L1_ROWS_AB = 4 * ttnn.TILE_SIZE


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
@pytest.mark.parametrize("target", ["full-moe", "router", "routed", "routed-l1", "shared"])
def test_moe_verify_rows(mesh_device, target, k):
    rows = mesh_device.shape[0]
    cfg, moe = _serving_moe(mesh_device)
    n = USERS_PER_ROW * (k + 1)  # tokens per mesh row (token-major verify rows)
    m = n * moe.ep_size  # rows each chip's experts take after dispatch
    x = to_rows(mesh_device, torch.randn(rows, 1, n, cfg.hidden_size).to(torch.bfloat16))
    indices = weights = None
    if target in ("routed", "routed-l1"):
        indices, weights = moe.route(x)
    if target == "routed-l1":
        l1 = lambda mm: ttnn.L1_MEMORY_CONFIG if mm <= L1_ROWS_AB else ttnn.DRAM_MEMORY_CONFIG
        moe._routed_memory_config = l1
    calls = {
        "full-moe": lambda: moe.forward(x),
        "router": lambda: moe.route(x),
        "routed": lambda: moe._routed_partial(x, indices, weights),
        "routed-l1": lambda: moe._routed_partial(x, indices, weights),
        "shared": lambda: moe._shared_partial(x),
    }
    ms = replay_ms(mesh_device, calls[target])
    path = "l1" if moe._routed_memory_config(m) == ttnn.L1_MEMORY_CONFIG else "dram"
    print(
        f"MOE_VERIFY_ROWS target={target} k={k} tokens_per_row={n} dispatched_rows={m} routed_intermediates={path} "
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
    programs. Today it does: the routed down projection loses its tuned decode config above one tile row of
    dispatched rows (down_program_config needs 8 row tiles, decode_program_config one) and the gate / up matmuls
    pick their default program by shape; a different K blocking can round bf16 outputs differently (a suspect for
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
