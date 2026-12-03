# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E5: the deepseek_prefill routed-expert ops at our shapes, one chip, many experts a call.

Ops (all gated SwiGLU, Silu, bf4 weights, LoFi, x = the bf16 ROW_MAJOR dispatch buffer = their production path):
  unified    ttnn.experimental.deepseek_prefill.unified_routed_expert_moe   (fixed 11x8 grid)
  swiglu     ttnn.experimental.deepseek_prefill.moe_fused_swiglu, core_grid = 11x8 (as the hybrid / module call it)
  swiglu110  moe_fused_swiglu on its default grid (the full compute grid: 11x10 under fast dispatch)
  hybrid     ttnn.experimental.deepseek_prefill.hybrid_routed_expert_moe, threshold E5_THRESHOLD (default 320,
             GLM / Kimi's shipped value: counts <= 320 go to the fused half, > 320 to the unified half)

Case id: "<op>-<model>-<E>-<R>-<nd|il>" (E experts a call, R rows an expert, weights DRAM ND-sharded (production
default on Blackhole) or interleaved). Models: dsv3 (7168/2048), glm (6144/2048), ergo2k (8192/2048: gate + up bytes =
Ergo's up), ergo4k (8192/4096: Ergo's I, gated).

  perf: test_e5_perf[<case>] - 1 warm-up + E5_CALLS calls, each after a signpost "E5 <case> it=<n>"; parse the tracy
        CSV with e5_parse.py. PCC of experts 0 and E-1 vs torch (fp32 weights; bf4 alone costs ~0.985) on the warm-up.
Env: E5_CASES "case,case,..." (default below), E5_CALLS (6), E5_THRESHOLD (320).
"""

import os

import pytest
import torch
import ttnn
from loguru import logger
from tracy import signpost

from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import (
    COMPUTE_KERNEL_CONFIG_LOFI,
    _fused_compute_config,
    routed_expert_weight_address_table,
    routed_expert_weight_memory_config,
)

MODELS = {"dsv3": (7168, 2048), "glm": (6144, 2048), "ergo2k": (8192, 2048), "ergo4k": (8192, 4096)}
DEFAULT_CASES = "unified-ergo2k-16-160-nd"
CASES = [c for c in os.environ.get("E5_CASES", DEFAULT_CASES).split(",") if c]
CALLS = int(os.environ.get("E5_CALLS", "6"))
THRESHOLD = int(os.environ.get("E5_THRESHOLD", "320"))
SCALE = 0.02
# One device for the module: the weight cache below holds device tensors across cases (a function-scoped device would
# leave them on a closed device).
pytestmark = pytest.mark.use_module_device

_W = {}  # (model, E, nd) -> (torch weights, gates, ups, downs, table)


def _weights(device, model, E, nd):
    key = (model, E, nd)
    if key in _W:
        return _W[key]
    for k in list(_W):  # one weight set on the device at a time
        _, g, u, d, t = _W.pop(k)
        for w in g + u + d + [t]:
            ttnn.deallocate(w)
    H, I = MODELS[model]
    torch.manual_seed(42)
    tw = {
        "gate": torch.randn(I, H) * SCALE,
        "up": torch.randn(I, H) * SCALE,
        "down": torch.randn(H, I) * SCALE,
    }
    rep = ttnn.ReplicateTensorToMesh(device)
    host = {
        n: ttnn.as_tensor(w.T.contiguous(), mesh_mapper=rep, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat4_b)
        for n, w in tw.items()
    }
    lists = {n: [] for n in host}
    for _ in range(E):  # E separate DRAM buffers holding the same bytes
        for n, h in host.items():
            mc = routed_expert_weight_memory_config(device, h.shape[-1], dram_nd_sharded=nd)
            lists[n].append(ttnn.to_device(h, device, memory_config=mc))
    table = routed_expert_weight_address_table(device, lists["gate"], lists["up"], lists["down"])
    _W[key] = (tw, lists["gate"], lists["up"], lists["down"], table)
    return _W[key]


def _u32(device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


def _ref(x, tw):
    g = x @ tw["gate"].T
    u = x @ tw["up"].T
    return (torch.nn.functional.silu(g) * u) @ tw["down"].T


@pytest.mark.parametrize("case", CASES)
def test_e5_perf(device, case):
    op, model, E, R, place, *rest = case.split("-")
    E, R, nd = int(E), int(R), place == "nd"
    # per-expert capacity the program is sized for (max_dispatched_tokens_per_expert / input_m_tiles); the hybrid
    # requires threshold < it. Optional 6th field "m<tokens>".
    M = int(rest[0][1:]) if rest else (max(R, THRESHOLD + 32) if op == "hybrid" else R)
    H, I = MODELS[model]
    grid = device.compute_with_storage_grid_size()
    logger.info(f"E5 case {case}: H {H} I {I} E {E} R {R} M {M} nd {nd} grid {grid.x}x{grid.y}")
    tw, gates, ups, downs, table = _weights(device, model, E, nd)

    torch.manual_seed(7)
    rows = (E - 1) * R + M  # experts packed R apart; the last region holds a full capacity M
    x = torch.randn(rows, H)
    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )
    idx = _u32(device, list(range(E)))
    counts = _u32(device, [R] * E)
    offsets = _u32(device, [e * R for e in range(E)])

    def call():
        if op == "unified":
            return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                tx, offsets, counts, idx, gates, ups, downs,
                max_dispatched_tokens_per_expert=M,
                compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
                activation=ttnn.RoutedExpertActivation.Silu,
            )
        if op in ("swiglu", "swiglu110"):
            out = ttnn.empty((rows, H), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.experimental.deepseek_prefill.moe_fused_swiglu(
                tx, gates, ups, downs, counts, idx,
                input_m_tiles=M // 32,
                core_grid=ttnn.UNIFIED_ROUTED_EXPERT_CORE_GRID if op == "swiglu" else None,
                compute_kernel_config=_fused_compute_config(COMPUTE_KERNEL_CONFIG_LOFI),
                activation=ttnn.RoutedExpertActivation.Silu,
                output=out,
                expert_region_offsets=offsets,
                read_x_at_offset=True,
            )
            return out
        if op == "hybrid":
            return ttnn.experimental.deepseek_prefill.hybrid_routed_expert_moe(
                tx, offsets, counts, idx, gates, ups, downs,
                max_dispatched_tokens_per_expert=M,
                hybrid_token_threshold=THRESHOLD,
                compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
                activation=ttnn.RoutedExpertActivation.Silu,
                weight_address_table=table,
            )
        raise ValueError(op)

    for it in range(CALLS + 1):
        signpost(f"E5 {case} it={it}")
        out = call()
        if it == 0:
            y = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0)).float()
            y = y.reshape(-1, H)[: E * R]
            for e in sorted({0, E - 1}):
                ref = _ref(x[e * R : (e + 1) * R].float(), tw)
                _, pcc = comp_pcc(ref, y[e * R : (e + 1) * R])
                logger.info(f"E5 {case} expert {e} PCC {pcc:.5f}")
                assert pcc >= 0.97, f"{case} expert {e} PCC {pcc}"
        ttnn.deallocate(out)
    ttnn.synchronize_device(device)
    signpost(f"E5 end {case}")
    for t in (tx, idx, counts, offsets):
        ttnn.deallocate(t)
    if hasattr(ttnn, "ReadDeviceProfiler"):
        ttnn.ReadDeviceProfiler(device)
