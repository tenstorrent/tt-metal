# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2 D: the down core's side of the per-route norm, one core, [32 tokens x 256 columns] blocks (8 tiles).

  D0  baseline: y -> DEST -> bf16 out (the pack the down core does anyway)
  D1  y x g (row broadcast) -> out, + partial sums of squares diag(Y Y^T) (8 tile matmuls) -> fp32 tile
  D2  y x g only;  D3  copy + partial sums only
  YQ0 / YQ1  the quantize branch's y_quant pass (fp8 or int8), without / with the sum of squares on the same SFPU loads
Run: scripts/run_safe_pytest_fanout.sh --chip 2 --slow [--profile] models/demos/moe_block/lab_ergo/test_e2_down.py
Env: E2_RS, E2_TIMED as test_e2_norm.py; E2_FID=hifi2 for D at HiFi2
"""
import os

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo import e2_common as c

NT = 8
K = 32  # blocks resident in L1
E = 8
CB_Y, CB_G, CB_OUT, CB_PART, CB_CELLS = 0, 4, 16, 17, 18

D_CONFIGS = {"D0_copy": 0, "D1_g_ss": 1, "D2_g": 2, "D3_ss": 3}
YQ_CONFIGS = {
    "YQ0_fp8": (1, 0),
    "YQ1_fp8_ss": (1, 1),
    "YQ2_fp8_ss_noadd": (1, 2),
    "YQ0_int8": (2, 0),
    "YQ1_int8_ss": (2, 1),
    "YQ2_int8_ss_noadd": (2, 2),
}


def _data(seed=1):
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(K * 32, NT * 32, generator=g) * (0.5 + torch.rand(K * 32, 1, generator=g) * 2)
    gam = 1 + 0.2 * torch.randn(E, NT * 32, generator=g)
    return y, gam


def _runs(device, name, R, io, cbs, kernels):
    timed = int(os.environ.get("E2_TIMED", "0"))
    for i in range(1 + timed):
        c.run(io, cbs, kernels)
        ttnn.synchronize_device(device)
        c.log({"test": "down", "name": name, "R": R, "i": i})


@pytest.mark.parametrize("name", list(D_CONFIGS))
def test_e2_down(device, name):
    mode = D_CONFIGS[name]
    fid = ttnn.MathFidelity.HiFi2 if os.environ.get("E2_FID") == "hifi2" else ttnn.MathFidelity.HiFi4
    y, gam = _data()
    y_t = c.to_l1(device, y, ttnn.bfloat16)
    y_dev = ttnn.to_torch(y_t).float()
    gt = gam[:, None, :].expand(E, 32, NT * 32).reshape(E * 32, NT * 32).contiguous()
    g_t = c.to_l1(device, gt, ttnn.bfloat16)
    g_dev = ttnn.to_torch(g_t).float().reshape(E, 32, -1)[:, 0]
    out_t = c.to_l1(device, torch.zeros(K * 32, NT * 32), ttnn.bfloat16)
    part_t = c.to_l1(device, torch.zeros(K * 32, 32), ttnn.float32)
    for R in [int(x) for x in os.environ.get("E2_RS", "64").split(",")]:
        cbs = [
            c.backed_cb(CB_Y, y_t, ttnn.bfloat16, 2048),
            c.backed_cb(CB_G, g_t, ttnn.bfloat16, 2048),
            c.backed_cb(CB_OUT, out_t, ttnn.bfloat16, 2048),
            c.backed_cb(CB_PART, part_t, ttnn.float32, 4096),
        ]
        g_mode = 1 if mode in (1, 2) else 0
        feed_cta = [CB_Y, 1, CB_G, NT, R, 0, g_mode, E, K, 0]
        feed_cta += ttnn.TensorAccessorArgs(y_t).get_compile_time_args()
        feed_cta += ttnn.TensorAccessorArgs(g_t).get_compile_time_args()
        feed = c.dm_kernel("e2_feed.cpp", feed_cta, [y_t.buffer_address(), g_t.buffer_address()])
        n_part = 1 if mode in (1, 3) else 0
        sink = c.dm_kernel("e2_sink.cpp", [CB_OUT, NT, CB_PART, n_part, R, CB_CELLS, 0], [], reader=False)
        comp = c.compute_kernel("e2_down_compute.cpp", [CB_Y, CB_G, CB_OUT, CB_PART, NT, R, E, mode], fidelity=fid)
        _runs(device, name, R, [y_t, g_t, out_t, part_t], cbs, [feed, sink, comp])
        # numerics (R a multiple of K: block k's last writer used expert k % E)
        yb = y_dev.reshape(K, 32, NT * 32).double()
        out = ttnn.to_torch(out_t).float().reshape(K, 32, NT * 32).double()
        ref = yb * g_dev.double()[torch.arange(K) % E][:, None, :] if g_mode else yb
        err_out = (out - ref).abs().max().item() / ref.abs().max().item()
        msg = f"E2 {name} R={R}: out rel err {err_out:.3e}"
        rec = {"test": "down_err", "name": name, "R": R, "out_rel": err_out}
        if n_part:
            part = ttnn.to_torch(part_t).float().reshape(K, 32, 32).double()
            diag = torch.diagonal(part, dim1=1, dim2=2)
            ss_ref = (yb**2).sum(-1)
            ss_rel = ((diag - ss_ref).abs() / ss_ref).max().item()
            msg += f", sumsq max rel err {ss_rel:.3e} (mean signed {((diag - ss_ref) / ss_ref).mean().item():+.3e})"
            rec["ss_rel"] = ss_rel
            assert ss_rel < 2e-2
        print(msg)
        c.log(rec)
        ttnn.ReadDeviceProfiler(device)
        assert err_out < 2e-2


@pytest.mark.parametrize("name", list(YQ_CONFIGS))
def test_e2_yquant(device, name):
    qfmt, ss = YQ_CONFIGS[name]
    y, _ = _data()
    y_t = c.to_l1(device, y, ttnn.bfloat16)
    y_dev = ttnn.to_torch(y_t).float()
    g_t = c.to_l1(device, torch.zeros(32, 32), ttnn.bfloat16)  # (unused)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(c.CORE, [K, 1024], ttnn.ShardOrientation.ROW_MAJOR),
    )
    part_t = ttnn.from_torch(
        torch.zeros(K, 1024), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc
    )
    for R in [int(x) for x in os.environ.get("E2_RS", "64").split(",")]:
        cbs = [
            c.backed_cb(CB_Y, y_t, ttnn.bfloat16, 2048),
            c.plain_cb(CB_OUT, ttnn.uint8, 1024, 2 * NT),
            c.backed_cb(CB_PART, part_t, ttnn.float32, 4096),
            c.plain_cb(CB_CELLS, ttnn.uint8, 512, 2),
        ]
        feed_cta = [CB_Y, 1, CB_G, NT, R, 0, 0, E, K, 0]
        feed_cta += ttnn.TensorAccessorArgs(y_t).get_compile_time_args()
        feed_cta += ttnn.TensorAccessorArgs(g_t).get_compile_time_args()
        feed = c.dm_kernel("e2_feed.cpp", feed_cta, [y_t.buffer_address(), g_t.buffer_address()])
        sink = c.dm_kernel("e2_sink.cpp", [CB_OUT, NT, CB_PART, 1 if ss else 0, R, CB_CELLS, 1], [], reader=False)
        comp = c.compute_kernel("e2_yquant_compute.cpp", [CB_Y, CB_OUT, CB_CELLS, CB_PART, NT, R, qfmt, ss])
        _runs(device, name, R, [y_t, g_t, part_t], cbs, [feed, sink, comp])
        msg = f"E2 {name} R={R}"
        if ss:
            part = ttnn.to_torch(part_t).float().double()
            part = part[:, :32] if ss == 1 else part[:, :128].reshape(K, 4, 32).sum(1)
            ss_ref = (y_dev.reshape(K, 32, NT * 32).double() ** 2).sum(-1)
            ss_rel = ((part - ss_ref).abs() / ss_ref).max().item()
            msg += f": sumsq max rel err {ss_rel:.3e}"
            c.log({"test": "down_err", "name": name, "R": R, "ss_rel": ss_rel})
            assert ss_rel < 1e-3
        print(msg)
        ttnn.ReadDeviceProfiler(device)
