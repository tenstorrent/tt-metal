# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MO.2 probe (F340): ttnn.bringup.ds41.moe_head at DeepSeek-V4.1-Flash's shapes on the model's mesh (resident runner,
no model load), the build under test (a C++ sync of main's #68566 / #66734 / #66282: one build per side, so the
committed side is the same test on the committed build).

Cases (chunk 8192 tokens a mesh, the model's dims, seeded random weights, tests/moe_block/test_shared_scatter_columns):
- single8192: MOE_HEAD_ORDER=source (a single-request chunk): the rows scatter, the router's owner-first sum;
- packed4x2k: MOE_HEAD_ORDER=free (a packed 4x2k chunk): the columns scatter + router_canonical_sum.
Per case: MO2_ITERS calls after MO2_WARM warm calls, enqueued back to back: the wall a call (one synchronize at the
end) and the device time a call (the real-time profiler, slowest chip; testing/profiler rt); determinism (two calls, same bytes); PCC vs the fp32 torch shared expert; with
MO2_SAVE=<dir>/<side>, the outputs and routing rows go to <dir>/<side>_<case>.pt and, when the other side's file is
there, the max abs difference to it is printed. Prints one line `MO2 <case> device_ms_per_call=<x> wall_ms_per_call=<y> ...` a case."""

import os
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True


def _time_case(mesh, columns: bool, iters: int, warm: int):
    from models.demos.deepseek_v41_flash_d_p.tests.moe_block import test_shared_scatter_columns as sc

    d = sc.DS41
    chunk = 8192
    w = sc._weights(d, 7)
    g = torch.Generator().manual_seed(1007)
    x_host = torch.randn(chunk, d.H, generator=g).to(torch.bfloat16)
    head = sc.Head(mesh, chunk, columns, w, d)
    try:
        sp, tp = head.sp, head.tp
        x = ttnn.from_torch(
            x_host.reshape(1, 1, *x_host.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(2, 3)),
        )
        mb = ttnn.bringup.ds41.moe_block

        def call():
            out = mb.moe_head(x, head.tw, resources=head.res, dtypes=head.dtypes, accumulators=head.A)
            return out

        for _ in range(warm):
            call()
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(iters):
            call()
        ttnn.synchronize_device(mesh)
        wall_ms = (time.perf_counter() - t0) * 1e3 / iters
        # device time a call: the real-time profiler, the slowest chip's program time (testing/profiler)
        from models.demos.common.bringup.testing import profiler

        profiler.enable(mesh, rt=True)
        try:
            profiler.signpost("head")
            for _ in range(iters):
                call()
            profiler.signpost("end")
            profiler.finish_rt()
            prof = profiler.result()
        finally:
            profiler.disable()
        ms = (prof["kernel_ns"].get("head", float("nan")) / iters / 1e6, wall_ms)
        a = head.se(x_host)
        ra = head.routing
        a2 = head.se(x_host)
        ra2 = head.routing
        ttnn.deallocate(x)
    finally:
        head.close()
    ref = sc._shared_ref(d, w, x_host.float())
    pcc = float(torch.corrcoef(torch.stack([ref.reshape(-1).double(), a.double().reshape(-1)]))[0, 1])
    det = float((a.float() - a2.float()).abs().max())
    det_r = int((ra != ra2).any(-1).sum())
    return ms, pcc, det, det_r, a, ra


@mesh_parametrize(timeout_s=1800)
def test_mo2_head_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    if tuple(mesh_device.shape)[1] < 2:
        pytest.skip("needs TP >= 2")
    iters = int(os.environ.get("MO2_ITERS", "20"))
    warm = int(os.environ.get("MO2_WARM", "3"))
    save = os.environ.get("MO2_SAVE")
    for case, columns in (("single8192", False), ("packed4x2k", True)):
        ms, pcc, det, det_r, out, routing = _time_case(mesh_device, columns, iters, warm)
        line = f"MO2 {case} device_ms_per_call={ms[0]:.4f} wall_ms_per_call={ms[1]:.4f} pcc={pcc:.6f} determinism={det} routing_rows_differ={det_r}"
        if save:
            side = Path(save)
            side.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"out": out, "routing": routing}, f"{side}_{case}.pt")
            others = [p for p in side.parent.glob(f"*_{case}.pt") if p.name != f"{side.name}_{case}.pt"]
            for o in others:
                ref = torch.load(o)
                dd = float((ref["out"].float() - out.float()).abs().max())
                rr = int((ref["routing"] != routing).any(-1).sum())
                line += f" vs_{o.name.rsplit('_', 1)[0]}: max_abs={dd} routing_rows_differ={rr}"
        print(line, flush=True)
        assert det == 0.0 and det_r == 0, f"{case}: not deterministic"
        assert pcc > 0.999, f"{case}: pcc {pcc}"
