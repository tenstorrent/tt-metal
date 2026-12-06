# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE P2b: per-zone timeline of the single-program gr_read from the device profiler (TT_METAL_DEVICE_PROFILER=1,
TT_METAL_PROFILER_DIR=<dir> set by the caller).  Runs the read eagerly N times, reads the zone log of the LAST run and prints, per
zone, the start / end (us after the earliest kernel start of the program) median / min / max over cores, plus the program span."""
import argparse
import csv
import os
import signal
import statistics as st

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import load_hc_weights, make_residual, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--wdtype", default="bf16")
ap.add_argument("--red-l1", action="store_true", help="absorb: the all-reduced block in L1 (default DRAM)")
ap.add_argument(
    "--coef-l1",
    action="store_true",
    help="absorb: the previous coefficient vector in L1 (instead of one DRAM page read by 96 cores)",
)
ap.add_argument(
    "--absorb", action="store_true", help="profile the absorbed read (the preceding gr_write folded in; random reduced)"
)
ap.add_argument("--layer", default="20:mlp")
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--out", default="")
ap.add_argument("--analyze-only", action="store_true")
ap.add_argument("--sigmoid-mode", type=int, default=2, help="0 exact fp32, 1 fast approx, 2 exact bf16-precision")
ap.add_argument("--up-delay-us", type=float, default=None)
ap.add_argument("--bank-noc", default="none", help="0 | 1 | none: worker placement by DRAM bank")
ap.add_argument("--weights-noc", type=int, default=1)
ap.add_argument("--part-chunk", type=int, default=8)
ap.add_argument("--up-depth", type=int, default=1)
ap.add_argument("--down-depth", type=int, default=1)
ap.add_argument("--gate-pipe", type=int, default=-1, help="-1 auto (bf16), 0 off, 1 on")
ap.add_argument("--mem", default="dram")
ap.add_argument("--risc", default="", help="comma list of RISC types to keep (e.g. TRISC_0,BRISC); default all")
args = ap.parse_args()
KW = dict(
    sigmoid_mode=args.sigmoid_mode,
    up_delay_us=args.up_delay_us,
    weights_noc=args.weights_noc,
    part_chunk=args.part_chunk,
    gate_pipe=None if args.gate_pipe < 0 else bool(args.gate_pipe),
    up_depth=args.up_depth,
    down_depth=args.down_depth,
)
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
if not args.analyze_only:
    dev = open_dev()
    layer, kind = args.layer.split(":")
    host_w = prepare_from(load_hc_weights(int(layer), kind))
    state = grr.prepare(dev, host_w, args.wdtype)
    layout = grr.Layout(dev, None if args.bank_noc == "none" else int(args.bank_noc))
    Rd = ttnn.from_torch(
        make_residual(5).reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
        memory_config={"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}[args.mem],
    )  # fmt: skip
    ab = {}
    if args.absorb:
        import torch

        _b, coef = grr.gr_read(Rd, state, layout=layout, **KW)
        red = ttnn.from_torch(
            (torch.randn(1, 1, 32, 2048) * 3).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.L1_MEMORY_CONFIG if args.red_l1 else ttnn.DRAM_MEMORY_CONFIG,
        )  # fmt: skip
        if args.coef_l1:
            coef = ttnn.to_memory_config(coef, ttnn.L1_MEMORY_CONFIG)
        ab = dict(absorb=(red, coef))
    for _ in range(args.runs):
        grr.gr_read(Rd, state, layout=layout, **KW, **ab)
        ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
    ttnn.close_mesh_device(dev)

log = os.path.join(os.environ["TT_METAL_PROFILER_DIR"], ".logs", "profile_log_device.csv")
rows = []
with open(log) as f:
    f.readline()
    for r in csv.DictReader(f, skipinitialspace=True):
        rows.append(r)
runs = sorted({int(r["run host ID"]) for r in rows if r["run host ID"] and not r["zone name"].endswith("-FW")})
print("run ids", runs[-6:])
# the last gr_read program: the highest run id that carries our zones
ours = ("wr_", "wc_", "ww_", "sr_", "sc_", "sw_", "dr_", "dc_", "dw_", "g_")
rid = max(int(r["run host ID"]) for r in rows if r["zone name"].startswith(ours))
ev = [r for r in rows if r["run host ID"] and int(r["run host ID"]) == rid]
t = {}
for r in ev:
    if r["type"] not in ("ZONE_START", "ZONE_END"):
        continue
    nm = r["zone name"] + (
        "/" + r["RISC processor type"][-1] if r["zone name"].startswith(("wc_", "dc_", "sc_", "g_")) else ""
    )
    key = (nm, r["core_x"], r["core_y"], r["RISC processor type"])
    t.setdefault(key, {})[r["type"]] = int(r["time[cycles since reset]"])
t0 = min(v["ZONE_START"] for k, v in t.items() if k[0].endswith("KERNEL") and "ZONE_START" in v)
t1 = max(v["ZONE_END"] for k, v in t.items() if k[0].endswith("KERNEL") and "ZONE_END" in v)
us = lambda c: (c - t0) / 1350.0  # CHIP_FREQ 1350 MHz  # noqa: E731
print(f"run {rid}: kernel span {us(t1):.2f} us")
names = sorted(
    {k[0] for k in t},
    key=lambda n: (min(us(v["ZONE_START"]) for k, v in t.items() if k[0] == n and "ZONE_START" in v), n),
)
lines = []
for n in names:
    s = [us(v["ZONE_START"]) for k, v in t.items() if k[0] == n and "ZONE_START" in v and "ZONE_END" in v]
    e = [us(v["ZONE_END"]) for k, v in t.items() if k[0] == n and "ZONE_START" in v and "ZONE_END" in v]
    if not s:
        continue
    d = [b - a for a, b in zip(s, e)]
    line = (
        f"{n:14s} n={len(s):3d} start med {st.median(s):7.2f} [{min(s):7.2f},{max(s):7.2f}]  end med {st.median(e):7.2f} "
        f"[{min(e):7.2f},{max(e):7.2f}]  dur med {st.median(d):7.2f} max {max(d):7.2f}"
    )
    print(line)
    lines.append(line)
if args.out:
    open(args.out, "w").write("\n".join(lines) + "\n")
