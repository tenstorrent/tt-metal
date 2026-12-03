# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2b combine side: tt-blaze's RMS norm (batched_row_norm LLK + bcast_col_dest_reuse) in the combine's
accumulate, one core, H 8192 (a landed row = 8 flat 32x32 tiles). See kernels/e2b_combine_compute.cpp.

Run (timing, fast dispatch):
  rm -f models/demos/moe_block/lab_ergo/results/e2b_runlog.jsonl
  E2_RS=256,1024 E2_TIMED=5 scripts/run_safe_pytest_fanout.sh --chip 2 --profile \
      models/demos/moe_block/lab_ergo/test_e2b_combine.py::test_e2b_combine[S_bf16] ...
  python models/demos/moe_block/lab_ergo/e2_parse.py <csv> models/demos/moe_block/lab_ergo/results/e2b_runlog.jsonl
Accuracy: every test first runs R = MAXT (one row a token) and prints the per-row scale error vs torch float64.
Needs tt-blaze (read only): E2B_BLAZE_ROOT, default /localdev/mstaletovic/tt-blaze.
"""
import os

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo import e2_common as c

c.LOG = os.path.join(os.path.dirname(__file__), "results", "e2b_runlog.jsonl")
FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3}.get(
    os.environ.get("E2B_FID", ""), ttnn.MathFidelity.HiFi4
)
FID_N = {"lofi": 0, "hifi2": 2, "hifi3": 3}.get(os.environ.get("E2B_FID", ""), 4)
TF32B = int(os.environ.get("E2B_TF32B", "1"))
BLAZE = os.environ.get("E2B_BLAZE_ROOT", "/localdev/mstaletovic/tt-blaze")

H = 8192
NT = H // 1024
MAXT = 8
K = 32  # rows resident in L1 (cycled)
E = 8
EPS = 1e-6
CB_ROW, CB_W, CB_ACC, CB_S, CB_G, CB_SC = 0, 1, 2, 3, 4, 5

# name: (VARIANT, fp32 DEST, full sync, G)
CONFIGS = {
    "A_fp32": (0, True, False, 0),
    "A_bf16": (0, False, False, 0),
    "S_bf16": (1, False, False, 0),
    "S_fp32full": (1, True, True, 0),
    "F_bf16": (2, False, False, 0),
    "F_fp32full": (2, True, True, 0),
    "Fw_fp32": (3, True, False, 0),
    "T_fp32": (4, True, False, 0),
    "T_bf16": (4, False, False, 0),
    "T_fp32full": (4, True, True, 0),
    "A_fp32_g": (0, True, False, 1),
    "S_bf16_g": (1, False, False, 1),
    "S_fp32full_g": (1, True, True, 1),
    "F_bf16_g": (2, False, False, 1),
    "F_fp32full_g": (2, True, True, 1),
    "Fw_fp32_g": (3, True, False, 1),
    "T_fp32_g": (4, True, False, 1),
    "T_bf16_g": (4, False, False, 1),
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
        compiler_include_paths=[BLAZE],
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
    var, fp32, full, gm = CONFIGS[name]
    dcap = (8 if full else 4) if fp32 else (16 if full else 8)
    rows, w, gam = _data()
    rows_t = c.to_l1(device, _tiles(rows), ttnn.bfloat16)
    rows_dev = _untile(ttnn.to_torch(rows_t).float()).double()
    wt = torch.zeros(K * 32, 32)
    wt[::32, 0] = w
    w_t = c.to_l1(device, wt, ttnn.bfloat16)
    w_dev = ttnn.to_torch(w_t).double()[::32, 0]
    gam_t = c.to_l1(device, _tiles(gam), ttnn.bfloat16)
    gam_dev = _untile(ttnn.to_torch(gam_t).float()).double()
    acc_t = c.to_l1(device, torch.zeros(MAXT * NT * 32, 32), ttnn.float32)
    # the per-row scale (VARIANT 4: computed elsewhere, batched); float64 -> fp32 in a tile, row q column 0
    scale = w_dev * torch.rsqrt((rows_dev**2).sum(-1) / H + EPS)
    sct = torch.zeros(32, 32)
    sct[:, 0] = scale.float()
    sc_t = c.to_l1(device, sct, ttnn.float32)
    sc_dev = ttnn.to_torch(sc_t).double()[:, 0]

    cbs = [
        c.backed_cb(CB_ROW, rows_t, ttnn.bfloat16, 2048),
        c.backed_cb(CB_W, w_t, ttnn.bfloat16, 2048),
        c.backed_cb(CB_ACC, acc_t, ttnn.float32, 4096),
        c.plain_cb(CB_S, ttnn.float32, 4096, 2),
        c.backed_cb(CB_G, gam_t, ttnn.bfloat16, 2048),
        c.backed_cb(CB_SC, sc_t, ttnn.float32, 4096),
    ]
    feed_cta = [CB_ROW, CB_W, CB_G, NT, R, 0, 1 if gm else 0, E, K, 1]
    feed_cta += ttnn.TensorAccessorArgs(rows_t).get_compile_time_args()
    feed_cta += ttnn.TensorAccessorArgs(gam_t).get_compile_time_args()
    feed = c.dm_kernel("e2_feed.cpp", feed_cta, [rows_t.buffer_address(), gam_t.buffer_address()])
    cta = [CB_ROW, CB_W, CB_ACC, CB_S, CB_G, NT, MAXT, R, var, E, c.fbits(EPS), c.fbits(1.0 / H), gm, dcap, CB_SC, K, TF32B, FID_N]
    comp = compute_kernel("e2b_combine_compute.cpp", cta, fp32, full)

    idx = torch.arange(R)
    ridx = idx % K
    y = rows_dev[ridx]
    s = w_dev[ridx] if var == 0 else scale[ridx]
    contrib = y * s[:, None]
    if gm:
        contrib = contrib * gam_dev[idx % E]
    ref = torch.zeros(MAXT, H, dtype=torch.float64)
    ref.index_add_(0, idx % MAXT, contrib)
    return [rows_t, w_t, gam_t, acc_t, sc_t], cbs, [feed, comp], acc_t, ref


def check(acc_t, ref):
    out = _untile(ttnn.to_torch(acc_t).float()).double()
    err = (out - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    ratio = (out * ref).sum(-1) / (ref * ref).sum(-1) - 1  # per token least-squares scale error
    return rel, ratio


@pytest.mark.parametrize("name", list(CONFIGS))
def test_e2b_combine(device, name):
    rs = [int(x) for x in os.environ.get("E2_RS", "").split(",") if x]
    timed = int(os.environ.get("E2_TIMED", "0"))
    # accuracy: R = MAXT, one row a token
    io, cbs, kernels, acc_t, ref = build(device, name, MAXT)
    c.run(io, cbs, kernels)
    ttnn.synchronize_device(device)
    rel, ratio = check(acc_t, ref)
    print(
        f"E2B {name} acc: max abs err / max |ref| {rel:.3e}; scale err per row: mean {ratio.mean().item():+.3e} "
        f"min {ratio.min().item():+.3e} max {ratio.max().item():+.3e}"
    )
    c.log({"test": "e2b_acc", "name": name + os.environ.get("E2B_TAG", ""), "R": MAXT, "i": -1, "rel": rel, "scale_mean": ratio.mean().item(),
           "scale_min": ratio.min().item(), "scale_max": ratio.max().item()})
    for t in io:
        ttnn.deallocate(t)
    assert rel < 2e-2
    for R in rs:
        io, cbs, kernels, acc_t, ref = build(device, name, R)
        for i in range(1 + timed):
            c.run(io, cbs, kernels)
            ttnn.synchronize_device(device)
            c.log({"test": "e2b", "name": name + os.environ.get("E2B_TAG", ""), "R": R, "i": i})
        rel, _ = check(acc_t, ref)
        print(f"E2B {name} R={R}: rel err {rel:.3e}")
        ttnn.ReadDeviceProfiler(device)
        for t in io:
            ttnn.deallocate(t)
        assert rel < 2e-2
