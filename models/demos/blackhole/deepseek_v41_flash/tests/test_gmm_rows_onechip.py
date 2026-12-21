# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.bringup.grouped_matmul row_split on one chip (rf-pstep lane, DSV41_RFP_WO_ROWS): the unit cases of
ttnn/ttnn/bringup/grouped_matmul_ttnn/tests/unit/test_grouped_matmul.py (row_split == row_split 1 bit for bit, the w_k0 and
base cases unchanged) on a 1 x 1 mesh, plus a repeat loop of the served shape (GMM_ROWS_LOOP calls, every output equal)."""

import os

import pytest
import torch

import ttnn


def _stress(md, n, bw, depth, rs, ws, per_trace=500):
    """n row-split calls at the served 1280-row shape, traced (per_trace a trace, replayed): every call's output compared on device with
    the row_split 1 output (typecast to bf16, ne, summed into a counter): the counter's sum must be 0."""
    from ttnn.bringup.grouped_matmul_ttnn.tests.unit import test_grouped_matmul as T

    g = torch.Generator().manual_seed(4242)
    xt = torch.randn(1, 1, 1280, 4096, generator=g)
    wt = torch.randn(1, 1, 4608, 1024, generator=g) / 64
    wt[:, :, :512] = 0
    x, w = T._dev(xt, md, ttnn.bfloat8_b), T._dev(wt, md, ttnn.bfloat8_b)
    kw = dict(
        dtype=ttnn.bfloat8_b, compute_kernel_config=T._ckc(md), max_grid=ttnn.CoreCoord(11, 10), depth=depth, w_k0=512
    )
    ref = ttnn.bringup.grouped_matmul(x, w, block_w=4, **kw)
    refb = ttnn.typecast(ref, ttnn.bfloat16)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1280, 1024]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md)
    acc = ttnn.from_torch(torch.zeros(1, 1, 1280, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md)

    def one():
        ttnn.bringup.grouped_matmul(x, w, block_w=bw, row_split=rs, wsplit=ws, output_tensor=out, **kw)
        yb = ttnn.typecast(out, ttnn.bfloat16)
        m = ttnn.ne(yb, refb)
        ttnn.add(acc, m, output_tensor=acc)
        ttnn.deallocate(yb)
        ttnn.deallocate(m)

    one()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(per_trace):
        one()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    reps = max(1, n // per_trace)
    for _ in range(reps):
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ttnn.release_trace(md, tid)
    bad = float(ttnn.to_torch(acc).float().abs().sum())
    return reps * per_trace + 1, bad


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 400_000_000}], indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_gmm_rows_onechip(mesh_device):
    from ttnn.bringup.grouped_matmul_ttnn.tests.unit import test_grouped_matmul as T

    md = mesh_device
    for case, name in zip(T.CASES, T.IDS):
        T.check(md, *case)
        print(f"GR base {name} ok", flush=True)
    T.check_w_k0(md, 1, 1280, 4096, 1024, 512, 4, 2)
    print("GR w_k0 ok", flush=True)
    for case, name in zip(T.ROW_CASES, T.ROW_IDS):
        T.check_rows(md, *case)
        print(f"GR rows {name} ok", flush=True)
    n = int(os.environ.get("GMM_ROWS_LOOP", "2000"))
    if n:
        # GMM_ROWS_LOOP_CFG = "block_w,depth,row_split,wsplit" (the served shape's config under test)
        bw, depth, rs, ws = (int(v) for v in os.environ.get("GMM_ROWS_LOOP_CFG", "4,4,10,0").split(","))
        T.check_rows(md, 1, 1280, 4096, 1024, 512, bw, depth, (11, 10), rs, reps=n, wsplits=(bool(ws),))
        print(f"GR loop {n} bw {bw} depth {depth} R {rs} wsplit {ws} ok", flush=True)
    ns = int(os.environ.get("GMM_ROWS_STRESS", "0"))
    if ns:
        bw, depth, rs, ws = (int(v) for v in os.environ.get("GMM_ROWS_LOOP_CFG", "4,4,10,0").split(","))
        calls, bad = _stress(md, ns, bw, depth, rs, bool(ws))
        print(f"GR stress {calls} calls bw {bw} depth {depth} R {rs} wsplit {ws}: mismatch count sum {bad}", flush=True)
        assert bad == 0, bad
    print("GR_DONE", flush=True)
