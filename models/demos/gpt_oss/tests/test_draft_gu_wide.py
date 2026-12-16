# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_DRAFT_GU_WIDE: one drafter layer's gate / up + silu * up (BatchedDraft._gate_up) on one chip, the wide path
(1D matmul, width shards on ncores cores) vs the 10-column one, random weights / inputs as one TP4 device's slice
(K = 2880, I / 4 = 1920; BFP8 weights, FP32 input, HiFi2 as BatchedDraft). Checks act wide == act 10-column (and the
10-column grid on the wide weight layout, SM_GRP, == the default) and times each traced over 100 calls.

    pytest models/demos/gpt_oss/tests/test_draft_gu_wide.py -s
    python3 -m models.demos.gpt_oss.tests.test_draft_gu_wide [--ncores 60] [--device 0]
"""

import os
import time
from types import SimpleNamespace

import pytest
import torch

import models.demos.gpt_oss.tt.dflash.batched as bm
import ttnn
from models.demos.gpt_oss.tt.dflash.batched import BatchedDraft, _gu_joint

K, I_DEV, ITERS = 2880, 1920, 100


def _layer(mesh, g, u, nw):
    gu = _gu_joint(g.T, u.T, 1, nw or 10)
    L = {"gu": ttnn.from_torch(gu.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)}  # fmt: skip
    if nw:
        L["gu_wide"] = nw
    return L


def _run(mesh, rows, x, L, wide):
    """(act, us per traced call) of BatchedDraft._gate_up; wide=False: the 10-column grid even with gu_wide set."""
    me = SimpleNamespace(rows=rows, mesh_device=mesh, mm_ck=ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True))  # fmt: skip
    fn = lambda: BatchedDraft._gate_up(me, x, L)
    cap = bm.GU_WIDE_ROWS
    bm.GU_WIDE_ROWS = cap if wide else 0
    try:
        act = fn()
        out = ttnn.to_torch(ttnn.get_device_tensors(act)[0]).float()
        act.deallocate(True)
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        act = fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        t = (time.perf_counter() - t0) / ITERS * 1e6
        ttnn.release_trace(mesh, tid)
        act.deallocate(True)
    finally:
        bm.GU_WIDE_ROWS = cap
    return out, t


def check(mesh, rows, nw):
    torch.manual_seed(rows)
    g, u = torch.randn(I_DEV, K) * K**-0.5, torch.randn(I_DEV, K) * K**-0.5
    xt = torch.randn(1, 1, rows, K)
    x = ttnn.from_torch(xt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                        memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
    L0, Lw = _layer(mesh, g, u, 0), _layer(mesh, g, u, nw)
    a0, t0 = _run(mesh, rows, x, L0, wide=False)  # today's path (default weights, no defines)
    ag, tg = _run(mesh, rows, x, Lw, wide=False)  # 10-column grid on the wide weights (SM_GRP: the 16 / 32 lanes)
    aw, tw = _run(mesh, rows, x, Lw, wide=True)
    ref = torch.nn.functional.silu(xt[0, 0] @ g.T) * (xt[0, 0] @ u.T)
    rel = lambda a, b: ((a - b).abs().max() / b.abs().max()).item()
    print(f"rows {rows} ncores {nw}: 10-col {t0:.1f} us, 10-col/SM_GRP {tg:.1f} us, wide {tw:.1f} us per call; "
          f"wide vs 10-col max|d| {(aw - a0).abs().max().item():.3g} (bit-exact {torch.equal(aw, a0)}), "
          f"SM_GRP bit-exact {torch.equal(ag, a0)}, vs torch rel {rel(a0[0, 0], ref):.3g}")  # fmt: skip
    assert torch.equal(ag, a0)
    assert rel(aw[0, 0], a0[0, 0]) < 1e-2
    x.deallocate(True)
    return t0, tw


@pytest.mark.parametrize("rows", [32, 64])
def test_draft_gu_wide(rows):
    nw = int(os.environ.get("DFLASH_DRAFT_GU_WIDE", "60"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=8 << 20)
    try:
        check(mesh, rows, nw)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=60)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[a.device], l1_small_size=16384,
                                 trace_region_size=8 << 20)  # fmt: skip
    try:
        for r in (32, 64):
            check(mesh, r, a.ncores)
    finally:
        ttnn.close_mesh_device(mesh)
