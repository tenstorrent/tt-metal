#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Usage: python tools/llk2_regen/ttsim_smoke.py [--repeats N] [--json OUT]

Single-chip ttnn smoke test for ttsim or the board: ttnn.add (bf16, 64x128) and ttnn.matmul (bf16, 64x128 @ 128x96)
on device 0, checked against torch by PCC. Prints per-op wall times (the first call includes the JIT compile; the
others are warm) and the total. Run it under tools/llk2_regen/ttsim_env.sh for ttsim, or through `regen board run`
for the board. Exit 0 only if every check passes.
"""
import argparse
import json
import os
import sys
import time

T_START = time.perf_counter()

import torch  # noqa: E402
import ttnn  # noqa: E402

T_IMPORT = time.perf_counter()


def pcc(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def timed(fn, repeats):
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(DEVICE)
        times.append(time.perf_counter() - t0)
    return out, times


def main():
    global DEVICE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    t0 = time.perf_counter()
    DEVICE = ttnn.open_device(device_id=0)
    t_open = time.perf_counter() - t0
    results = {
        "target": "ttsim:" + os.environ["TT_METAL_SIMULATOR"] if os.environ.get("TT_METAL_SIMULATOR") else "board",
        "slow_dispatch": os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1",
        "import_s": T_IMPORT - T_START,
        "open_device_s": t_open,
        "checks": {},
    }
    ok = True
    try:
        a = torch.randn(64, 128, dtype=torch.bfloat16)
        b = torch.randn(64, 128, dtype=torch.bfloat16)
        w = torch.randn(128, 96, dtype=torch.bfloat16)
        ta = ttnn.from_torch(a, layout=ttnn.TILE_LAYOUT, device=DEVICE)
        tb = ttnn.from_torch(b, layout=ttnn.TILE_LAYOUT, device=DEVICE)
        tw = ttnn.from_torch(w, layout=ttnn.TILE_LAYOUT, device=DEVICE)

        out, times = timed(lambda: ttnn.add(ta, tb), args.repeats)
        p = pcc(ttnn.to_torch(out).float(), (a.float() + b.float()))
        results["checks"]["add"] = {"pcc": p, "pass": p > 0.9999, "times_s": times}

        out, times = timed(lambda: ttnn.matmul(ta, tw), args.repeats)
        p = pcc(ttnn.to_torch(out).float(), a.float() @ w.float())
        results["checks"]["matmul"] = {"pcc": p, "pass": p > 0.999, "times_s": times}
        ok = all(c["pass"] for c in results["checks"].values())
    finally:
        t0 = time.perf_counter()
        ttnn.close_device(DEVICE)
        results["close_device_s"] = time.perf_counter() - t0
    results["total_s"] = time.perf_counter() - T_START
    results["pass"] = ok
    for name, c in results["checks"].items():
        print(
            f"SMOKE {name}: pcc={c['pcc']:.6f} pass={c['pass']} "
            f"first={c['times_s'][0]:.3f}s warm={min(c['times_s'][1:] or c['times_s']):.4f}s"
        )
    print(
        f"SMOKE target={results['target']} open={t_open:.2f}s close={results['close_device_s']:.2f}s "
        f"total={results['total_s']:.2f}s pass={ok}"
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
