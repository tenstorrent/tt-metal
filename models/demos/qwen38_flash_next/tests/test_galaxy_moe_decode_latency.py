# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device latency of one MoE layer in the one-user-per-chip decode of 32 users, on the Galaxy (8, 4).

Flash-Next dims, 512 experts, random weights. Each mesh row holds its cols users side by side, one token each (the
input of a slot decode step's MoE). The call is captured in a trace and replayed: --replays back to back, then one
synchronize, median over REPEATS of the time per replay, so the host does not dispatch per op (as in the traced
decode). Every (router, shared expert) combination, three targets:

  full-moe       Qwen38MoE.forward: router, routed experts (dispatch / experts / combine), shared expert, add and the
                 TP all-reduce: the module's whole latency, layout conversions and collectives included
  router         Qwen38MoE.route: router linear, expert selection (standard TopK or multicore TopK16) and weights
  shared-expert  Qwen38MoE._shared_partial: the shared expert alone (three linears + scale, or the fused linear)

Results print as `MOE_DECODE_LATENCY ...` lines (per layer and per 4-layer stack step). Run them all in one process:

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe_decode_latency.py -s | grep MOE_DECODE_LATENCY

The per-op split of the same calls (which ops the router or the fused shared expert adds or removes, layout
conversions included) is the Tracy profile of tests/test_profile_moe.py (the slot32 cases).
"""

import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE, router_path

# One user per chip: a mesh row's users side by side, one decode token each.
SLOT_DECODE_TOKENS_PER_ROW = GALAXY_MESH[1]
# MoE layers of the 4-layer stack the decode measurements use (one GDN / attention cycle).
STACK_LAYERS = 4
# Trace region for the one captured call (the MoE's trace is a few MB).
TRACE_REGION_BYTES = 64 << 20
WARMUP_REPLAYS = 10
REPLAYS = 50
REPEATS = 5


def _free(out):
    for t in out if isinstance(out, tuple) else (out,):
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


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("target", ["full-moe", "router", "shared-expert"])
@pytest.mark.parametrize(
    "fused_shared_expert", [pytest.param(False, id="separate-shared"), pytest.param(True, id="fused-shared")]
)
@pytest.mark.parametrize(
    "multicore_router", [pytest.param(False, id="standard-router"), pytest.param(True, id="multicore-router")]
)
def test_moe_decode_latency(mesh_device, multicore_router, fused_shared_expert, target):
    rows = mesh_device.shape[0]
    cfg = ref.text_config()
    hf_moe = ref.moe(cfg)
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        multicore_router=multicore_router,
        fused_shared_expert=fused_shared_expert,
    )
    moe = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(hf_moe))
    x = to_rows(mesh_device, torch.randn(rows, 1, SLOT_DECODE_TOKENS_PER_ROW, cfg.hidden_size).to(torch.bfloat16))
    call = {"full-moe": moe.forward, "router": moe.route, "shared-expert": moe._shared_partial}[target]
    ms = replay_ms(mesh_device, lambda: call(x))
    if target != "shared-expert":
        assert set(moe.router_calls) == {router_path(moe_cfg)}, f"ran {dict(moe.router_calls)}"
    print(
        f"MOE_DECODE_LATENCY target={target} router={moe.router_path} "
        f"shared={'fused' if fused_shared_expert else 'separate'} tokens_per_row={SLOT_DECODE_TOKENS_PER_ROW} "
        f"ms_per_layer={ms:.3f} ms_per_{STACK_LAYERS}_layers={ms * STACK_LAYERS:.3f}",
        flush=True,
    )
    ttnn.deallocate(x)
