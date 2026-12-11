# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qxg exchanges (tt/mk/qxg.py: integer all-reduces on the fabric lanes) in one builder program per chip: B producer
cores, E exchanges back to back, every row checked on device against the exact sum over the 4 chips; repeated
launches and trace replays (monotonic counters); per-exchange latency (put -> result) per core.

  tools/devjob.sh qxg 900 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_qxg --bs 1,4,8
"""

from __future__ import annotations

import argparse
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qxg import XchgProbe


def free_cores(b, n):
    used = set(b.rect_cores) | {c for cs in b.roles.values() for c in cs}
    gx, gy = b.grid
    return [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in used][:n]


def status(pr, B, nt, e):
    out = []
    for t in ttnn.get_device_tensors(pr.buf):
        w = ttnn.to_torch(t).reshape(-1).to(torch.int64) & 0xFFFFFFFF
        per = w.numel() // B
        out.append([w[k * per + 32 * nt : k * per + 32 * nt + 49].tolist() for k in range(B)])
    return out  # [chip][core] = [mismatches, cycles per exchange...]


def run(mesh, B, args):
    b = MkBuilder(mesh, batch=B)
    cores = free_cores(b, B)
    nt = args.nt if args.nt else (72 if B >= 8 else 66)
    pr = b.add(XchgProbe("xp", cores, nt=nt, e=args.e))
    prog = b.build()
    ok = True
    for it in range(args.launches):
        prog.run()
        ttnn.synchronize_device(mesh)
        st = status(pr, B, nt, args.e)
        bad = sum(r[0] for ch in st for r in ch)
        cyc = sorted(c for ch in st for r in ch for c in r[1 : 1 + args.e])
        if bad:
            print(
                f"  per chip / core mismatches by exchange: {[[r[1 + args.e : 1 + 2 * args.e] for r in ch] for ch in st]}"
            )
            print("  e0 at result: lane GEN_N/GEN_T/RES_DONE (lane0, lane1) + CSEM: "
                  + str([[[r[24 + 4 * k] for k in range(6)] + [r[48]] for r in ch] for ch in st]))  # fmt: skip
            print(
                "  first wrong (exchange, word, got - want for 6 words): "
                + str(
                    [
                        [
                            [(v if v < 1 << 31 else v - (1 << 32)) for v in r[1 + 2 * args.e : 1 + 2 * args.e + 8]]
                            for r in ch
                        ]
                        for ch in st
                    ]
                )
            )
        print(f"B={B} nt={nt} launch {it}: mismatches {bad}; put->result cycles median {cyc[len(cyc) // 2]} "
              f"max {cyc[-1]} (us at 1.35 GHz: {cyc[len(cyc) // 2] / 1350:.2f} / {cyc[-1] / 1350:.2f})", flush=True)  # fmt: skip
        ok &= bad == 0
    if args.replays:
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        prog.run()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        for it in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        st = status(pr, B, nt, args.e)
        bad = sum(r[0] for ch in st for r in ch)
        cyc = sorted(c for ch in st for r in ch for c in r[1 : 1 + args.e])
        print(f"B={B} after {args.replays} trace replays: mismatches {bad}; cycles median {cyc[len(cyc) // 2]} "
              f"max {cyc[-1]}", flush=True)  # fmt: skip
        ttnn.release_trace(mesh, tid)
        ok &= bad == 0
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", default="1,4,8")
    ap.add_argument("--e", type=int, default=5)
    ap.add_argument("--nt", type=int, default=0)
    ap.add_argument("--launches", type=int, default=3)
    ap.add_argument("--replays", type=int, default=20)
    args = ap.parse_args()
    mesh = open_mesh(trace_region_size=8 << 20)
    ok = True
    try:
        for B in [int(x) for x in args.bs.split(",")]:
            ok &= run(mesh, B, args)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
