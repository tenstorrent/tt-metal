# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE K1-HC: stock ttnn.matmul on the FLAT prefill HC shapes (down [M,8192]x[8192,288], up [M,288]x[288,8192]) at M tokens,
bf8 / bf16 weights, default and explicit program configs; trace timing + PCC vs torch.  Run under chips.sh."""
import argparse
import json
import signal

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    open_dev,
    pcc,
    trace_time,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--M", default="2048")
ap.add_argument("--wdtype", default="bf8")
ap.add_argument("--secs", type=float, default=1.0)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev(256)
hw = prepare_from(load_hc_weights(30, "mlp"))
wdt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[args.wdtype]
dram = ttnn.DRAM_MEMORY_CONFIG
up_t = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
    t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram
)  # noqa: E731
down_w = up_t(hw["down_inject"].reshape(1, 1, 8192, 288).contiguous(), wdt)
up_w = up_t(hw["up"].reshape(1, 1, 288, 8192).contiguous(), wdt)
fid = ttnn.MathFidelity.HiFi4 if args.wdtype == "bf16" else ttnn.MathFidelity.HiFi2
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)
for M in [int(x) for x in args.M.split(",")]:
    x = make_residual(1, rows=M).reshape(4, M, 2048).permute(1, 0, 2).reshape(1, 1, M, 8192).float() * 0.3
    xd = up_t(x.bfloat16())
    lr = torch.nn.functional.silu(torch.randn(1, 1, M, 288) * 2)
    lr[..., 256:] = 0
    lrd = up_t(lr.bfloat16())
    C = ttnn.CoreCoord
    P1 = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig
    P2 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig
    mt = M // 32

    def p1(gx, gy, pm, pn, kb, sh, sw, mcast_in0=False):
        return P1(
            compute_with_storage_grid_size=C(gx, gy),
            in0_block_w=kb,
            out_subblock_h=sh,
            out_subblock_w=sw,
            per_core_M=pm,
            per_core_N=pn,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=mcast_in0,
        )

    def p2(gx, gy, pm, pn, kb, sh, sw):
        return P2(
            compute_with_storage_grid_size=C(gx, gy),
            in0_block_w=kb,
            out_subblock_h=sh,
            out_subblock_w=sw,
            per_core_M=pm,
            per_core_N=pn,
            transpose_mcast=False,
            fused_activation=None,
        )

    def divs(n, cap):
        return max(d for d in range(1, cap + 1) if n % d == 0)

    cfgs = {"down": [], "up": []}
    for nc in sorted({divs(mt, 64), divs(mt, 110), divs(mt, 32)}):
        gx = min(nc, 11)
        gy = -(-nc // gx)
        if gx * gy != nc:  # rectangle must be exact for the 1D config
            gx, gy = nc, 1
            if nc > 11:
                continue
        pm = mt // nc
        for kb in (4, 8, 16):
            cfgs["down"].append((f"1d_in1_{gx}x{gy}_pm{pm}_kb{kb}", p1(gx, gy, pm, 9, kb, 1, 3)))
    cfgs["down"].insert(0, ("default", None))
    cfgs["up"].append(("default", None))
    mte = min(mt, 64)
    for gy in (8, 4, 2, 1):
        if mte % gy:
            continue
        for kb in (1, 3, 9):
            for sw in (4, 8):
                cfgs["up"].append(
                    (f"2d_11x{gy}_pm{mte // gy}_pn24_kb{kb}_s1x{sw}", p2(11, gy, mte // gy, 24, kb, 1, sw))
                )
    for name, a, w, out_dt, ref in (
        ("down", xd, down_w, ttnn.float32, x.bfloat16().float() @ hw["down_inject"].reshape(8192, 288).float()),
        ("up", lrd, up_w, ttnn.bfloat16, lr.bfloat16().float() @ hw["up"].reshape(288, 8192).float()),
    ):
        if name == "up" and mt > 64:
            a = ttnn.reshape(lrd, (mt // 64, 1, 2048, 288))
        for cfg, pc in cfgs[name]:
            r = dict(M=M, wdtype=args.wdtype, mm=name, cfg=cfg)
            kw = dict(dtype=out_dt, memory_config=dram, compute_kernel_config=ckc)
            if pc is not None:
                kw["program_config"] = pc
            try:
                got = ttnn.to_torch(ttnn.matmul(a, w, **kw)).float().reshape(ref.shape)
                r["pcc"] = round(pcc(got, ref), 6)
                r.update(
                    trace_time(dev, lambda: ttnn.matmul(a, w, **kw), reps=3, secs=args.secs, min_windows=6, replays=3)
                )
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {str(e)[:200]}".replace("\n", " ")
            print(json.dumps(r), flush=True)
            open(args.out, "a").write(json.dumps(r) + "\n")
ttnn.close_mesh_device(dev)
