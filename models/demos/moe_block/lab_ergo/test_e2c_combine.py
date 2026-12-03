# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2c combine side: a per-route RMS norm on metal's api/compute/experimental/rmsnorm.h (DEST-scalar reuse
multiply + chunked mul_reduce_scalar), one core, H 8192 (a landed row = 8 flat 32x32 tiles). E2b's harness
(feed, L1-backed CBs, fp32 sums with packer L1 accumulation). See kernels/e2c_combine_compute.cpp.

Run (timing, slow dispatch, one core):
  rm -f models/demos/moe_block/lab_ergo/results/e2c_runlog.jsonl
  E2_RS=256,1024 E2_TIMED=5 scripts/run_safe_pytest_fanout.sh --chip 2 --slow --profile \
      models/demos/moe_block/lab_ergo/test_e2c_combine.py::test_e2c_combine[R1o_fp32full] ...
  python models/demos/moe_block/lab_ergo/e2_parse.py <csv> models/demos/moe_block/lab_ergo/results/e2c_runlog.jsonl
Env: E2B_FID=hifi2|lofi, E2C_TF32A=0 / E2C_TF32B=0 (turn off the fp32 srcA / srcB reconfig), E2C_TAG.
Accuracy: every test first runs R = MAXT (one row a token) and prints the per-row scale error vs torch float64.
"""
import math
import os

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo import e2_common as c

c.LOG = os.path.join(os.path.dirname(__file__), "results", "e2c_runlog.jsonl")
FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3}.get(
    os.environ.get("E2B_FID", ""), ttnn.MathFidelity.HiFi4
)
TF32A = int(os.environ.get("E2C_TF32A", "1"))
TF32B = int(os.environ.get("E2C_TF32B", "1"))
TAG = os.environ.get("E2C_TAG", "")

H = 8192
NT = H // 1024
MAXT = 8
K = 32  # rows resident in L1 (cycled)
E = 8
EPS = 1e-6
CB_ROW, CB_W, CB_ACC, CB_S, CB_G, CB_SC = 0, 1, 2, 3, 4, 5

# name: (VARIANT, fp32 DEST, full sync, G, SUM_MODE (0 chunked, 1 one-tile), row format, ISCALE)
CONFIGS = {
    "A_fp32": (0, True, False, 0, 1, "bf16", 1),
    "A_bf16": (0, False, False, 0, 1, "bf16", 1),
    "A_fp32full": (0, True, True, 0, 1, "bf16", 1),
    "R1c_fp32full": (1, True, True, 0, 0, "bf16", 1),
    "R1o_fp32full": (1, True, True, 0, 1, "bf16", 1),
    "R1c_bf16": (1, False, False, 0, 0, "bf16", 1),
    "R1o_bf16": (1, False, False, 0, 1, "bf16", 1),
    "R1c_fp32half": (2, True, False, 0, 0, "bf16", 1),
    "R1o_fp32half": (2, True, False, 0, 1, "bf16", 1),
    "R1o_fp32full_noiscale": (1, True, True, 0, 1, "bf16", 0),
    "R1c_fp32full_noiscale": (1, True, True, 0, 0, "bf16", 0),
    "R2s_fp32": (3, True, False, 0, 1, "bf16", 1),
    "R2s_bf16": (3, False, False, 0, 1, "bf16", 1),
    "R2s_fp32full": (3, True, True, 0, 1, "bf16", 1),
    "R2t_fp32": (4, True, False, 0, 1, "bf16", 1),
    "R2t_bf16": (4, False, False, 0, 1, "bf16", 1),
    "A_int8": (0, True, False, 0, 1, "bfp8", 1),
    "R2p_fp32": (6, True, False, 0, 1, "bf16", 1),
    "R2p_bf16": (6, False, False, 0, 1, "bf16", 1),
    "R2s1_fp32": (5, True, False, 0, 1, "bf16", 1),
    "R2s1_fp32_int8": (5, True, False, 0, 1, "bfp8", 1),
    # (multi-tile rmsnorm calls on Bfp8_b rows give garbage (1e38): R1*_int8 / R2s_fp32_int8 dropped, see results/E2c.md)
    # R3: + g[e] (fast dispatch hung every E2b g variant: run these with --slow)
    "A_fp32_g": (0, True, False, 1, 1, "bf16", 1),
    "R1o_fp32full_g": (1, True, True, 1, 1, "bf16", 1),
    "R1c_fp32full_g": (1, True, True, 1, 0, "bf16", 1),
    "R1o_bf16_g": (1, False, False, 1, 1, "bf16", 1),
    "R2s_fp32_g": (3, True, False, 1, 1, "bf16", 1),
}


def compute_kernel(src, cta, fp32, full_sync):
    return ttnn.KernelDescriptor(
        kernel_source=c.KDIR + src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=c.CORE,
        compile_time_args=list(cta),
        runtime_args=[],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=FID,
            fp32_dest_acc_en=fp32,
            dst_full_sync_en=full_sync,
            math_approx_mode=False,
        ),
    )


def _data(seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(K, H, generator=g) * 0.5 * (1 + torch.rand(K, 1, generator=g) * 3)  # rms 0.5..2
    w = torch.rand(K, generator=g) * 0.25 + 0.05
    gam = 1 + 0.2 * torch.randn(E, H, generator=g)
    return rows, w, gam


def _tiles(x):
    return x.reshape(-1, NT, 32, 32).reshape(-1, 32)


def _untile(x):
    return x.reshape(-1, NT, 32, 32).reshape(-1, H)


def build(device, name, R):
    var, fp32, full, gm, sum_mode, rfmt, iscale = CONFIGS[name]
    dcap = (8 if full else 4) if fp32 else (16 if full else 8)
    rows, w, gam = _data()
    rdt, rpage = (ttnn.bfloat8_b, 1088) if rfmt == "bfp8" else (ttnn.bfloat16, 2048)
    rows_t = c.to_l1(device, _tiles(rows), rdt)
    rows_dev = _untile(ttnn.to_torch(rows_t).float()).double()  # (the quantized values for bfp8)
    wt = torch.zeros(K * 32, 32)
    wt[::32, 0] = w
    w_t = c.to_l1(device, wt, ttnn.bfloat16)
    w_dev = ttnn.to_torch(w_t).double()[::32, 0]
    gam_t = c.to_l1(device, _tiles(gam), ttnn.bfloat16)
    gam_dev = _untile(ttnn.to_torch(gam_t).float()).double()
    acc_t = c.to_l1(device, torch.zeros(MAXT * NT * 32, 32), ttnn.float32)
    ss = (rows_dev**2).sum(-1)
    scale = w_dev * torch.rsqrt(ss / H + EPS)
    # R2s: the row's sum of squares (fp32, as the trailer's added partials); R2t: the ready scale (E2b T)
    sct = torch.zeros(32, 32)
    sct[:, 0] = (ss if var in (3, 5) else scale).float()
    if var == 6:  # R2p: tile q row 0 = row q's 32 down-core partial sums of squares (fp32)
        sct = torch.zeros(K * 32, 32)
        sct[::32, :] = (rows_dev**2).reshape(K, 32, H // 32).sum(-1).float()
    sc_t = c.to_l1(device, sct, ttnn.float32)
    ones_t = c.to_l1(device, torch.ones(32, 32), ttnn.float32)

    cbs = [
        c.backed_cb(CB_ROW, rows_t, rdt, rpage),
        c.backed_cb(CB_W, w_t, ttnn.bfloat16, 2048),
        c.backed_cb(CB_ACC, acc_t, ttnn.float32, 4096),
        c.backed_cb(CB_S, ones_t, ttnn.float32, 4096) if var == 6 else c.plain_cb(CB_S, ttnn.float32, 4096, 2),
        c.backed_cb(CB_G, gam_t, ttnn.bfloat16, 2048),
        c.backed_cb(CB_SC, sc_t, ttnn.float32, 4096),
    ]
    feed_cta = [CB_ROW, CB_W, CB_G, NT, R, 0, 1 if gm else 0, E, K, 1]
    feed_cta += ttnn.TensorAccessorArgs(rows_t).get_compile_time_args()
    feed_cta += ttnn.TensorAccessorArgs(gam_t).get_compile_time_args()
    feed = c.dm_kernel("e2_feed.cpp", feed_cta, [rows_t.buffer_address(), gam_t.buffer_address()])
    scaler = 1.0 if iscale else 1.0 / math.sqrt(H)
    cta = [CB_ROW, CB_W, CB_ACC, CB_S, CB_G, NT, MAXT, R, var, E, c.fbits(EPS), c.fbits(1.0 / H), gm, dcap, CB_SC, K,
           TF32B, TF32A, sum_mode, 4, iscale, c.fbits(scaler)]
    comp = compute_kernel("e2c_combine_compute.cpp", cta, fp32, full)

    idx = torch.arange(R)
    ridx = idx % K
    y = rows_dev[ridx]
    s = w_dev[ridx] if var == 0 else scale[ridx]
    contrib = y * s[:, None]
    if gm:
        contrib = contrib * gam_dev[idx % E]
    ref = torch.zeros(MAXT, H, dtype=torch.float64)
    ref.index_add_(0, idx % MAXT, contrib)
    return [rows_t, w_t, gam_t, acc_t, sc_t, ones_t], cbs, [feed, comp], acc_t, ref


def check(acc_t, ref):
    out = _untile(ttnn.to_torch(acc_t).float()).double()
    err = (out - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    ratio = (out * ref).sum(-1) / (ref * ref).sum(-1) - 1  # per token least-squares scale error
    return rel, ratio


@pytest.mark.parametrize("name", list(CONFIGS))
def test_e2c_combine(device, name):
    rs = [int(x) for x in os.environ.get("E2_RS", "").split(",") if x]
    timed = int(os.environ.get("E2_TIMED", "0"))
    io, cbs, kernels, acc_t, ref = build(device, name, MAXT)
    c.run(io, cbs, kernels)
    ttnn.synchronize_device(device)
    rel, ratio = check(acc_t, ref)
    print(
        f"E2C {name}{TAG} acc: max abs err / max |ref| {rel:.3e}; scale err per row: mean {ratio.mean().item():+.3e} "
        f"min {ratio.min().item():+.3e} max {ratio.max().item():+.3e}"
    )
    c.log({"test": "e2c_acc", "name": name + TAG, "R": MAXT, "i": -1, "rel": rel, "scale_mean": ratio.mean().item(),
           "scale_min": ratio.min().item(), "scale_max": ratio.max().item()})
    for t in io:
        ttnn.deallocate(t)
    assert rel < 2e-2
    for R in rs:
        io, cbs, kernels, acc_t, ref = build(device, name, R)
        for i in range(1 + timed):
            c.run(io, cbs, kernels)
            ttnn.synchronize_device(device)
            c.log({"test": "e2c", "name": name + TAG, "R": R, "i": i})
        rel, _ = check(acc_t, ref)
        print(f"E2C {name}{TAG} R={R}: rel err {rel:.3e}")
        ttnn.ReadDeviceProfiler(device)
        for t in io:
            ttnn.deallocate(t)
        assert rel < 2e-2
