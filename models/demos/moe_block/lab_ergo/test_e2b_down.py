# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2b down side + the combine's batched partial-to-scale step, one core.

test_e2b_down:     per [32 tokens x 256 columns] block (kernels/e2b_down_compute.cpp): E2's diag(Y Y^T) vs tt-blaze's
                   RowRms (squares, matmul against ones). R counts blocks.
test_e2b_partials: per batch of 32 routes (kernels/e2b_partials_compute.cpp): 32 partials a route -> w x rsqrt(sum/H+eps),
                   SFPU fp32 row sum vs matmul against ones. R counts batches.
Run as test_e2b_combine.py (E2_RS, E2_TIMED, results/e2b_runlog.jsonl, e2_parse.py).
"""
import os

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo import e2_common as c

c.LOG = os.path.join(os.path.dirname(__file__), "results", "e2b_runlog.jsonl")
BLAZE = os.environ.get("E2B_BLAZE_ROOT", "/localdev/mstaletovic/tt-blaze")

NT = 8
K = 32
E = 8
H = 8192
EPS = 1e-6
CB_Y, CB_G, CB_OUT, CB_PART, CB_SQ, CB_ONES = 0, 4, 16, 17, 18, 19

D_CONFIGS = {"D0_copy": 0, "D1_g_diag": 1, "D3_diag": 3, "D4_ones": 4, "D5_g_ones": 5}
P_CONFIGS = {"P0_sfpu": (0, False), "P0_sfpu_u2d": (0, True), "P1_ones": (1, False)}


def compute_kernel(src, cta, unpack_fp32_cbs=()):
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=False, math_approx_mode=False
    )
    if unpack_fp32_cbs:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in unpack_fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    return ttnn.KernelDescriptor(
        kernel_source=c.KDIR + src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=c.CORE,
        compile_time_args=list(cta),
        runtime_args=[],
        config=cfg,
        compiler_include_paths=[BLAZE],
    )


def _runs(device, name, R, io, cbs, kernels, timed):
    for i in range(1 + timed):
        c.run(io, cbs, kernels)
        ttnn.synchronize_device(device)
        c.log({"test": "e2b_down", "name": name, "R": R, "i": i})


def _rs():
    return [int(x) for x in os.environ.get("E2_RS", "64").split(",") if x]


@pytest.mark.parametrize("name", list(D_CONFIGS))
def test_e2b_down(device, name):
    mode = D_CONFIGS[name]
    timed = int(os.environ.get("E2_TIMED", "0"))
    g = torch.Generator().manual_seed(1)
    y = torch.randn(K * 32, NT * 32, generator=g) * (0.5 + torch.rand(K * 32, 1, generator=g) * 2)
    gam = 1 + 0.2 * torch.randn(E, NT * 32, generator=g)
    y_t = c.to_l1(device, y, ttnn.bfloat16)
    y_dev = ttnn.to_torch(y_t).float().double()
    gt = gam[:, None, :].expand(E, 32, NT * 32).reshape(E * 32, NT * 32).contiguous()
    g_t = c.to_l1(device, gt, ttnn.bfloat16)
    out_t = c.to_l1(device, torch.zeros(K * 32, NT * 32), ttnn.bfloat16)
    part_t = c.to_l1(device, torch.zeros(K * 32, 32), ttnn.float32)
    ones_t = c.to_l1(device, torch.ones(NT * 32, 32), ttnn.bfloat16)
    for R in _rs():
        cbs = [
            c.backed_cb(CB_Y, y_t, ttnn.bfloat16, 2048),
            c.backed_cb(CB_G, g_t, ttnn.bfloat16, 2048),
            c.backed_cb(CB_OUT, out_t, ttnn.bfloat16, 2048),
            c.backed_cb(CB_PART, part_t, ttnn.float32, 4096),
            c.plain_cb(CB_SQ, ttnn.bfloat16, 2048, NT),
            c.backed_cb(CB_ONES, ones_t, ttnn.bfloat16, 2048),
        ]
        g_mode = 1 if mode in (1, 5) else 0
        feed_cta = [CB_Y, 1, CB_G, NT, R, 0, g_mode, E, K, 0]
        feed_cta += ttnn.TensorAccessorArgs(y_t).get_compile_time_args()
        feed_cta += ttnn.TensorAccessorArgs(g_t).get_compile_time_args()
        feed = c.dm_kernel("e2_feed.cpp", feed_cta, [y_t.buffer_address(), g_t.buffer_address()])
        n_part = 0 if mode == 0 else 1
        sink = c.dm_kernel("e2_sink.cpp", [CB_OUT, NT, CB_PART, n_part, R, CB_SQ, 0], [], reader=False)
        comp = compute_kernel("e2b_down_compute.cpp", [CB_Y, CB_G, CB_OUT, CB_PART, NT, R, E, mode, CB_SQ, CB_ONES])
        _runs(device, name, R, [y_t, g_t, out_t, part_t, ones_t], cbs, [feed, sink, comp], timed)
        msg = f"E2B {name} R={R}"
        if n_part:
            part = ttnn.to_torch(part_t).float().double().reshape(K, 32, 32)
            col = torch.diagonal(part, dim1=1, dim2=2) if mode in (1, 3) else part[:, :, 0]
            ss_ref = (y_dev.reshape(K, 32, NT * 32) ** 2).sum(-1)
            d = (col - ss_ref) / ss_ref
            msg += f": sumsq rel err max {d.abs().max().item():.3e} mean signed {d.mean().item():+.3e}"
            c.log({"test": "e2b_down_err", "name": name, "R": R, "ss_max": d.abs().max().item(), "ss_mean": d.mean().item()})
            assert d.abs().max().item() < 2e-2
        print(msg)
        ttnn.ReadDeviceProfiler(device)


@pytest.mark.parametrize("name", list(P_CONFIGS))
def test_e2b_partials(device, name):
    pmode, u2d = P_CONFIGS[name]
    timed = int(os.environ.get("E2_TIMED", "0"))
    g = torch.Generator().manual_seed(2)
    # K batches of 32 routes x 32 down-core partials (each partial ~ 256 values of y^2, rms 0.5..2)
    rms = 0.5 + torch.rand(K, 32, 1, generator=g) * 1.5
    part = (rms**2) * 256 * (1 + 0.1 * torch.randn(K, 32, 32, generator=g))
    w = torch.rand(32, generator=g) * 0.25 + 0.05
    part_t = c.to_l1(device, part.reshape(K * 32, 32), ttnn.float32)
    part_dev = ttnn.to_torch(part_t).double().reshape(K, 32, 32)
    w_t = c.to_l1(device, w[:, None].expand(32, 32).contiguous(), ttnn.float32)
    w_dev = ttnn.to_torch(w_t).double()[:, 0]
    ones_t = c.to_l1(device, torch.ones(32, 32), ttnn.float32)
    out_t = c.to_l1(device, torch.zeros(K * 32, 32), ttnn.float32)
    CB_P, CB_W, CB_1, CB_O = 0, 1, 2, 16
    for R in _rs():
        cbs = [
            c.backed_cb(CB_P, part_t, ttnn.float32, 4096),
            c.backed_cb(CB_W, w_t, ttnn.float32, 4096),
            c.backed_cb(CB_1, ones_t, ttnn.float32, 4096),
            c.backed_cb(CB_O, out_t, ttnn.float32, 4096),
        ]
        feed_cta = [CB_P, 1, 3, 1, R, 0, 0, E, K, 0]
        feed_cta += ttnn.TensorAccessorArgs(part_t).get_compile_time_args()
        feed_cta += ttnn.TensorAccessorArgs(part_t).get_compile_time_args()
        feed = c.dm_kernel("e2_feed.cpp", feed_cta, [part_t.buffer_address(), part_t.buffer_address()])
        sink = c.dm_kernel("e2_sink.cpp", [CB_O, 1, 0, 0, R, 0, 0], [], reader=False)
        cta = [CB_P, CB_W, CB_1, CB_O, R, pmode, c.fbits(EPS), c.fbits(1.0 / H)]
        comp = compute_kernel("e2b_partials_compute.cpp", cta, (CB_P, CB_W) if u2d else ())
        _runs(device, name, R, [part_t, w_t, ones_t, out_t], cbs, [feed, sink, comp], timed)
        out = ttnn.to_torch(out_t).double().reshape(K, 32, 32)
        ref = w_dev[None, :] * torch.rsqrt(part_dev.sum(-1) / H + EPS)
        n = min(R, K)
        d = out[:n, :, :] / ref[:n, :, None] - 1
        msg = f"E2B {name} R={R}: scale rel err max {d.abs().max().item():.3e} mean signed {d.mean().item():+.3e}"
        print(msg)
        c.log({"test": "e2b_p_err", "name": name, "R": R, "max": d.abs().max().item(), "mean": d.mean().item()})
        ttnn.ReadDeviceProfiler(device)
        assert d.abs().max().item() < 1e-2
