# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE K1-HC: per-stage cost of the C3 stock prefill HC read (ttnn/prefill/hc.py) at M tokens, cumulative-prefix trace
timing (stage k = the chain up to and including op k), one JSON line per (M, wdtype).  Run under chips.sh."""
import argparse
import json
import signal

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    open_dev,
    trace_time,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import BRANCHES, EPS, INJECT_COLS, RANK
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import hc as ph

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--M", default="2048")
ap.add_argument("--wdtype", default="bf8")
ap.add_argument("--layer", default="30:mlp")
ap.add_argument("--secs", type=float, default=1.0)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev(256)
layer, kind = args.layer.split(":")
hw = prepare_from(load_hc_weights(int(layer), kind))
hc = ph.HCPrefill(dev, hw, wdtype=args.wdtype)
dram = hc.dram
NAMES = ["rms_norm", "gamma_mul", "down_matmul", "reduce_nc", "typecast", "inj_slice_mul", "silu", "repeat", "up_matmul",
         "sigmoid", "gate_mul", "reduce_nc2", "write_permute", "write_mul", "write_add"]  # fmt: skip


def chain(R, upto):
    live = []

    def keep(t):
        live.append(t)
        return t

    def fin(t):
        for x in live:
            if x is not t:
                ttnn.deallocate(x)
        return t

    unit = keep(ttnn.rms_norm(R, epsilon=EPS, memory_config=dram, compute_kernel_config=hc.ckc))
    if upto == 1:
        return fin(unit)
    nws = keep(ttnn.multiply(unit, hc.norm_scale, dtype=ttnn.bfloat16, memory_config=dram))
    if upto == 2:
        return fin(nws)
    p4 = keep(ttnn.matmul(nws, hc.down, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=hc.ckc_w))
    if upto == 3:
        return fin(p4)
    p = keep(
        ttnn.experimental.fast_reduce_nc(p4, dims=[1], output=None, compute_kernel_config=hc.ckc, memory_config=dram)
    )
    if upto == 4:
        return fin(p)
    p_bf = keep(ttnn.typecast(p, ttnn.bfloat16, memory_config=dram))
    if upto == 5:
        return fin(p_bf)
    m = int(p_bf.shape[2])
    inj_rows = keep(ttnn.slice(p_bf, (0, 0, 0, RANK), (1, 1, m, RANK + INJECT_COLS), memory_config=dram))
    inj = keep(
        ttnn.multiply(inj_rows, 2.0, input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)], memory_config=dram)
    )  # fmt: skip
    if upto == 6:
        return fin(inj)
    lr = keep(ttnn.silu(p_bf, memory_config=dram))
    if upto == 7:
        return fin(lr)
    lr4 = keep(ttnn.repeat(lr, ttnn.Shape((1, BRANCHES, 1, 1)), memory_config=dram))
    if upto == 8:
        return fin(lr4)
    g = keep(ttnn.matmul(lr4, hc.up, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=hc.ckc_w))
    if upto == 9:
        return fin(g)
    gate = keep(ttnn.sigmoid(g, memory_config=dram))
    if upto == 10:
        return fin(gate)
    gated = keep(ttnn.multiply(nws, gate, memory_config=dram))
    if upto == 11:
        return fin(gated)
    block = keep(
        ttnn.experimental.fast_reduce_nc(gated, dims=[1], output=None, compute_kernel_config=hc.ckc, memory_config=dram)
    )
    return fin(block)


for M in [int(x) for x in args.M.split(",")]:
    R = ttnn.from_torch(
        make_residual(3, rows=M).reshape(1, 4, M, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram
    )  # fmt: skip
    rec = dict(M=M, wdtype=args.wdtype, stages=[])
    prev = 0.0
    for k in range(1, 13):
        t = trace_time(dev, lambda: chain(R, k), reps=3, secs=args.secs, min_windows=6, replays=3)["median_us"]
        rec["stages"].append(dict(op=NAMES[k - 1], cum_us=t, delta_us=round(t - prev, 1)))
        prev = t
    blk, inj = hc.read(R)
    rec["write_us"] = trace_time(dev, lambda: hc.write(blk, inj, R), reps=3, secs=args.secs, min_windows=6, replays=3)[
        "median_us"
    ]
    rec["read_total_us"] = prev
    line = json.dumps(rec)
    print(line, flush=True)
    open(args.out, "a").write(line + "\n")
ttnn.close_mesh_device(dev)
