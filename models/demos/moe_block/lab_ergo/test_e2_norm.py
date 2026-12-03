# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2: per-route expert-output RMS norm micro benchmark on one core (H 8192).

Combine side (kernels/e2_combine_compute.cpp): A today's weighted accumulate, B + sum of squares / rsqrt (two passes),
C + g[e] multiply; bf16 rows or int8 (Bfp8_b) rows; rows resident in L1 (compute only) or read from DRAM.
Run:  scripts/run_safe_pytest_fanout.sh --chip 2 --slow [--profile] models/demos/moe_block/lab_ergo/test_e2_norm.py
Env:  E2_RS="256,1024" (rows a call), E2_TIMED=5 (timed calls after one warm-up), E2_ONLY=name,name
Perf: python models/demos/moe_block/lab_ergo/e2_parse.py <ops_perf csv> (maps the CSV rows to results/e2_runlog.jsonl)
"""
import os

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo import e2_common as c

H = 8192
NT = H // 1024
MAXT = 8  # tokens a core holds (sums 8 x 32 KB)
K = 32  # rows resident in L1 (cycled)
KD = 64  # rows in the DRAM tensor
E = 8  # experts in the g table
EPS = 1e-6
DBG = int(os.environ.get("E2_DBG", "0"))
CB_ROW, CB_W, CB_ACC, CB_S, CB_G = 0, 1, 2, 3, 4

# name: (VARIANT, PASS2, ROW_FMT, G_MODE, DRAM_ROWS, NT1)
CONFIGS = {
    "A_bf16": (0, 0, 0, 0, 0, NT),
    "A_bf16_sfpu": (0, 1, 0, 0, 0, NT),
    "B_bf16_fpu": (1, 0, 0, 0, 0, NT),
    "B_bf16_sfpu": (1, 1, 0, 0, 0, NT),
    "B1_bf16_trailer": (1, 1, 0, 0, 0, 1),
    "C_bf16_fpu": (2, 0, 0, 1, 0, NT),
    "C_bf16_sfpu": (2, 1, 0, 1, 0, NT),
    "A_int8": (0, 1, 2, 0, 0, NT),
    "B_int8": (1, 1, 2, 0, 0, NT),
    "C_int8": (2, 1, 2, 1, 0, NT),
    "A_bf16_dram": (0, 0, 0, 0, 1, NT),
    "B_bf16_sfpu_dram": (1, 1, 0, 0, 1, NT),
    "C_bf16_sfpu_dram_g": (2, 1, 0, 2, 1, NT),
    "A_int8_dram": (0, 1, 2, 0, 1, NT),
}


def _data(seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(KD, H, generator=g) * 0.5 * (1 + torch.rand(KD, 1, generator=g) * 3)  # rms 0.5..2
    w = torch.rand(KD, generator=g) * 0.25 + 0.05
    gam = 1 + 0.2 * torch.randn(E, H, generator=g)
    return rows, w, gam


def _tiles(x):
    # x [n, H] -> tile tensor [n * NT * 32, 32]: row n's flat tile j is tile (n * NT + j)
    return x.reshape(-1, NT, 32, 32).reshape(-1, 32)


def _untile(x):
    return x.reshape(-1, NT, 32, 32).reshape(-1, H)


def build(device, name, R):
    var, pass2, fmt, gmode, dram, nt1 = CONFIGS[name]
    rows, w, gam = _data()
    rdt = ttnn.bfloat8_b if fmt == 2 else ttnn.bfloat16
    rfmt_page = 1088 if fmt == 2 else 2048
    nrows = KD if dram else K
    rows_t = (c.to_dram if dram else c.to_l1)(device, _tiles(rows[:nrows]), rdt)
    rows_dev = _untile(ttnn.to_torch(rows_t).float())  # (the quantized values for int8)
    wt = torch.zeros(nrows * 32, 32)
    wt[::32, 0] = w[:nrows]
    w_t = c.to_l1(device, wt, ttnn.bfloat16)
    w_dev = ttnn.to_torch(w_t).float()[::32, 0]
    gam_t = (c.to_dram if gmode == 2 else c.to_l1)(device, _tiles(gam), ttnn.bfloat16)
    gam_dev = _untile(ttnn.to_torch(gam_t).float())
    acc_t = c.to_l1(device, torch.zeros(MAXT * NT * 32, 32), ttnn.float32)

    cbs = []
    if dram:
        cbs.append(c.plain_cb(CB_ROW, rdt, rfmt_page, 4 * NT))
    else:
        cbs.append(c.backed_cb(CB_ROW, rows_t, rdt, rfmt_page))
    cbs.append(c.backed_cb(CB_W, w_t, ttnn.bfloat16, 2048))
    cbs.append(c.backed_cb(CB_ACC, acc_t, ttnn.float32, 4096))
    cbs.append(c.plain_cb(CB_S, ttnn.float32, 4096, 2))
    if gmode == 1:
        cbs.append(c.backed_cb(CB_G, gam_t, ttnn.bfloat16, 2048))
    elif gmode == 2:
        cbs.append(c.plain_cb(CB_G, ttnn.bfloat16, 2048, 2 * NT))
    else:
        cbs.append(c.plain_cb(CB_G, ttnn.bfloat16, 2048, 1))

    feed_cta = [CB_ROW, CB_W, CB_G, NT, R, dram, gmode, E, KD, 1]
    feed_cta += ttnn.TensorAccessorArgs(rows_t).get_compile_time_args()
    feed_cta += ttnn.TensorAccessorArgs(gam_t).get_compile_time_args()
    feed = c.dm_kernel("e2_feed.cpp", feed_cta, [rows_t.buffer_address(), gam_t.buffer_address()])
    cta = [CB_ROW, CB_W, CB_ACC, CB_S, CB_G, NT, MAXT, R, var, nt1, E, 1 if gmode == 2 else 0, c.fbits(EPS), fmt,
           c.fbits(1.0 / H), pass2, int(os.environ.get("E2_TF32", "1")), DBG]
    comp = c.compute_kernel("e2_combine_compute.cpp", cta)

    # reference (float64)
    idx = torch.arange(R)
    ridx = idx % nrows
    y = rows_dev.double()[ridx]
    s = w_dev.double()[ridx]
    if var >= 1:
        ss = (y[:, : nt1 * 1024] ** 2).sum(-1)
        s = s * torch.rsqrt(ss / H + EPS)
        if DBG == 1:
            s = ss
        elif DBG == 2:
            s = torch.rsqrt(ss / H + EPS)
    contrib = y * s[:, None]
    if var == 2:
        contrib = contrib * gam_dev.double()[idx % E]
    ref = torch.zeros(MAXT, H, dtype=torch.float64)
    ref.index_add_(0, idx % MAXT, contrib)

    io = [rows_t, w_t, gam_t, acc_t]
    return io, cbs, [feed, comp], acc_t, ref


def check(acc_t, ref):
    out = _untile(ttnn.to_torch(acc_t).float()).double()
    err = (out - ref).abs().max().item()
    scale = ref.abs().max().item()
    if os.environ.get("E2_RATIO"):
        m = ref.abs() > 0.1 * scale
        for t in range(ref.shape[0]):
            q = (out[t][m[t]] / ref[t][m[t]])
            print(f"  token {t}: ratio median {q.median().item():.6f} min {q.min().item():.6f} max {q.max().item():.6f}")
    return err, err / scale


@pytest.mark.parametrize("name", list(CONFIGS))
def test_e2_combine(device, name):
    only = os.environ.get("E2_ONLY")
    if only and name not in only.split(","):
        pytest.skip("E2_ONLY")
    rs = [int(x) for x in os.environ.get("E2_RS", "64").split(",")]
    timed = int(os.environ.get("E2_TIMED", "0"))
    for R in rs:
        io, cbs, kernels, acc_t, ref = build(device, name, R)
        for i in range(1 + timed):
            c.run(io, cbs, kernels)
            ttnn.synchronize_device(device)
            c.log({"test": "combine", "name": name, "R": R, "i": i})
        err, rel = check(acc_t, ref)  # (every call starts the sums fresh: the first row of a token overwrites)
        print(f"E2 {name} R={R}: max abs err {err:.3e} (rel to max |ref| {rel:.3e})")
        c.log({"test": "combine_err", "name": name, "R": R, "err": err, "rel": rel})
        ttnn.ReadDeviceProfiler(device)
        for t in io:
            ttnn.deallocate(t)
        assert rel < 2e-2, f"{name}: rel err {rel}"
