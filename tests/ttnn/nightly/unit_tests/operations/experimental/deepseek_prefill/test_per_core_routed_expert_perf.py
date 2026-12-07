# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device time of per_core_routed_expert_moe against unified_routed_expert_moe on the same rows, one chip.

Shapes: many small experts, the case the per-core path is for: 96 local experts (3 groups of 32, each group's tokens
routed top-6 over 256 experts, of which the chip holds 32), d 256, hidden 1280, 14848 tokens per group, Zipf-skewed
or uniform expert popularity. Time per call: calls captured in a trace and replayed (no host dispatch in the time).
unified_routed_expert_moe runs at LoFi (its only setting), per_core_routed_expert_moe at HiFi2 and at LoFi, with
blocked gate / up weights (and at HiFi2 with [E, d, H] ones).
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole

GROUPS, LOCAL_PER_GROUP, GLOBAL_PER_GROUP = 3, 32, 256
TOKENS_PER_GROUP, TOP_K, D, HIDDEN = 14848, 6, 256, 1280
EXPERTS = GROUPS * LOCAL_PER_GROUP
TRACE_PARAMS = [
    pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED, "trace_region_size": 32_000_000}, id="single-chip")
]


def routing(zipf, gen):
    """(x_row_index [EXPERTS * TOKENS_PER_GROUP], counts [EXPERTS]): group g's tokens are x rows
    g * TOKENS_PER_GROUP ...; local expert g * 32 + j holds its tokens in order from row (g * 32 + j) * TOKENS_PER_GROUP.
    """
    n = TOKENS_PER_GROUP
    row_index = torch.zeros(EXPERTS * n, dtype=torch.int64)
    counts = []
    for g in range(GROUPS):
        logp = -zipf * torch.log(torch.randperm(GLOBAL_PER_GROUP, generator=gen).float() + 1.0)
        u = torch.rand(n, GLOBAL_PER_GROUP, generator=gen).clamp_min(1e-9)
        ids = (logp - torch.log(-torch.log(u))).topk(TOP_K, dim=-1).indices
        for j in range(LOCAL_PER_GROUP):
            tok = (ids == j).any(dim=-1).nonzero().flatten() + g * n
            e = g * LOCAL_PER_GROUP + j
            row_index[e * n : e * n + len(tok)] = tok
            counts.append(len(tok))
    return row_index, counts


def traced_ms(mesh_device, fn, reps=4):
    fn()
    ttnn.synchronize_device(mesh_device)
    outs = []
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(reps):
        outs.append(fn())
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    t0 = time.time()
    for _ in range(5):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    ms = (time.time() - t0) * 1000 / (5 * reps)
    ttnn.release_trace(mesh_device, tid)
    del outs
    return ms


def setup(mesh_device, zipf, seed=3):
    """Device tensors of one routing and weight set, and the per-expert counts."""
    gen = torch.Generator().manual_seed(seed)
    row_index, counts = routing(zipf, gen)
    n = TOKENS_PER_GROUP

    def dev(t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def row(values):
        return dev(torch.tensor(values, dtype=torch.int64).to(torch.int32).reshape(1, -1), ttnn.uint32)

    w_gate = (torch.randn(EXPERTS, D, HIDDEN, generator=gen) * D**-0.5).bfloat16()
    w_up = (torch.randn(EXPERTS, D, HIDDEN, generator=gen) * D**-0.5).bfloat16()
    w_down = (torch.randn(EXPERTS, HIDDEN, D, generator=gen) * HIDDEN**-0.5).bfloat16()
    inputs = {
        "x": dev(torch.randn(GROUPS * n, D, generator=gen).bfloat16(), ttnn.bfloat16),
        "offsets": row([e * n for e in range(EXPERTS)]),
        "counts": row(counts),
        "table": row(list(range(EXPERTS))),
        "x_row_index": row(row_index.tolist()),
        "w": [dev(w, ttnn.bfloat16, ttnn.TILE_LAYOUT) for w in (w_gate, w_up, w_down)],
        # gate / up blocked [E, H / 128, d, 128]: each 4-tile hidden block contiguous
        "w_blocked": [
            dev(
                w.reshape(EXPERTS, D, HIDDEN // 128, 128).permute(0, 2, 1, 3).contiguous(),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            )
            for w in (w_gate, w_up)
        ],
        "w_lists": [
            [dev(w[e], ttnn.bfloat16, ttnn.TILE_LAYOUT) for e in range(EXPERTS)] for w in (w_gate, w_up, w_down)
        ],
        "output": dev(torch.zeros(EXPERTS * n, D).bfloat16(), ttnn.bfloat16),
    }
    return inputs, counts


def per_core_call(t, fidelity, blocked=True):
    weights = [*t["w_blocked"], t["w"][2]] if blocked else t["w"]
    cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
    return lambda: ttnn.experimental.deepseek_prefill.per_core_routed_expert_moe(
        t["x"],
        t["offsets"],
        t["counts"],
        t["table"],
        *weights,
        TOKENS_PER_GROUP,
        compute_kernel_config=cfg,
        activation=ttnn.RoutedExpertActivation.SwiGluOai,
        x_row_index=t["x_row_index"],
        output=t["output"],
    )


def unified_call(t):
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False
    )
    return lambda: ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        t["x"],
        t["offsets"],
        t["counts"],
        t["table"],
        *t["w_lists"],
        TOKENS_PER_GROUP,
        compute_kernel_config=cfg,
        activation=ttnn.RoutedExpertActivation.SwiGluOai,
        x_row_index=t["x_row_index"],
        output_row_major=True,
    )


@pytest.mark.skipif(not is_blackhole(), reason="per_core_routed_expert_moe is Blackhole-only")
@pytest.mark.parametrize("zipf", [1.2, 0.0], ids=["zipf1.2", "uniform"])
@pytest.mark.parametrize("mesh_device, device_params", TRACE_PARAMS, indirect=["mesh_device", "device_params"])
def test_per_core_routed_expert_perf(mesh_device, device_params, zipf):
    t, counts = setup(mesh_device, zipf)
    res = {"rows": sum(counts), "max_rows": max(counts), "row_tiles": sum((c + 31) // 32 for c in counts)}
    res["per_core_hifi2_ms"] = traced_ms(mesh_device, per_core_call(t, ttnn.MathFidelity.HiFi2))
    res["per_core_lofi_ms"] = traced_ms(mesh_device, per_core_call(t, ttnn.MathFidelity.LoFi))
    res["per_core_hifi2_unblocked_ms"] = traced_ms(mesh_device, per_core_call(t, ttnn.MathFidelity.HiFi2, False))
    res["unified_lofi_ms"] = traced_ms(mesh_device, unified_call(t))
    logger.info(f"PER-CORE EXPERTS zipf {zipf}: {res}")
    assert res["per_core_lofi_ms"] < res["unified_lofi_ms"], res
