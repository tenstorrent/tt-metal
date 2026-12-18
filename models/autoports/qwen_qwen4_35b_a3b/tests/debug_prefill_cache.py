#!/usr/bin/env python3
"""Which prefill programs compile per request: runs a list of prefill cases and, for every case after the first,
lists the call sites (file:line op) that added program-cache entries. A shape-stable prefill adds none once warmed.
Run through tools/devjob.sh:
    python -u tests/debug_prefill_cache.py [--cases slot:p0:T:off,...] [--warmup]
--warmup calls Qwen4Prefill.warmup_shapes() first (then every listed case must add 0 entries: FAIL otherwise).
--trace-check (with --warmup; run with TT_METAL_TRACE_ALLOC_TRACKING=1): after warm-up, capture a dummy trace as the
server captures decode; after each case, replay it: the allocation tracker refuses the replay if the case left a
device buffer alive that was allocated after the capture (an allocation outliving a request: FAIL).
Each case runs prefill(tokens[off + p0 : off + p0 + T], slot, p0); a case with p0 > 0 continues its slot."""
import argparse
import functools
import inspect
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"
NEW = defaultdict(int)
STATE = {"on": False, "mesh": None, "depth": 0}


def site():
    fr = inspect.currentframe().f_back.f_back
    chain = []
    while fr is not None and len(chain) < 3:
        fn = os.path.basename(fr.f_code.co_filename)
        if fn.startswith("prefill"):
            chain.append(f"{fn}:{fr.f_lineno}")
        elif chain:
            break
        fr = fr.f_back
    return ">".join(reversed(chain)) or "?"


def wrap(mod, name):
    f = getattr(mod, name)
    if not callable(f) or getattr(f, "_q4c", False):
        return

    @functools.wraps(f)
    def g(*a, **k):
        if not STATE["on"] or STATE["depth"]:
            return f(*a, **k)
        n0 = STATE["mesh"].num_program_cache_entries()
        STATE["depth"] += 1
        try:
            r = f(*a, **k)
        finally:
            STATE["depth"] -= 1
        d = STATE["mesh"].num_program_cache_entries() - n0
        if d:
            NEW[f"{site()} {name}"] += d
        return r

    g._q4c = True
    setattr(mod, name, g)


def install():
    for m in (ttnn, ttnn.experimental, ttnn.transformer):
        for n in dir(m):
            if n.startswith("_") or n[0].isupper():
                continue
            try:
                obj = getattr(m, n)
            except Exception:
                continue
            if inspect.ismodule(obj) or isinstance(obj, type):
                continue
            if n in ("synchronize_device", "get_device_tensors", "MathFidelity"):
                continue
            if callable(obj):
                try:
                    wrap(m, n)
                except Exception:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cases",
        default="0:0:300:0,0:0:310:700,1:0:384:1400,1:384:300:1400,2:0:448:100,2:448:310:100,3:0:1024:0,3:1024:600:0,0:0:5:9",
    )
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--trace-check", action="store_true")
    a = ap.parse_args()
    if a.trace_check:
        assert a.warmup, "--trace-check needs --warmup"
        assert (
            os.environ.get("TT_METAL_TRACE_ALLOC_TRACKING") == "1"
        ), "--trace-check needs TT_METAL_TRACE_ALLOC_TRACKING=1"
    toks = torch.load(GOLD)["tokens"].tolist()
    toks = toks * 20
    cases = [tuple(int(x) for x in c.split(":")) for c in a.cases.split(",")]
    mesh = open_q4_mesh(trace_region_size=(16 << 20) if a.trace_check else 0)
    fails = 0
    try:
        W = Qwen4Weights(mesh)
        W.load_all(verbose=False)
        mb = -(-a.max_ctx // 64)
        st = Qwen4State(mesh, W.cfg, num_blocks=4 * mb + 8, max_blocks_per_user=mb)
        for s in range(4):
            st.page_table[s] = np.arange(s * mb, (s + 1) * mb)
        P = Qwen4Prefill(mesh, W, st, max_chunk=4096)
        STATE["mesh"] = mesh
        install()
        if a.warmup:
            t = time.perf_counter()
            P.warmup_shapes(max_ctx=a.max_ctx)
            ttnn.synchronize_device(mesh)
            print(f"[warmup] {time.perf_counter() - t:.1f} s, {mesh.num_program_cache_entries()} programs", flush=True)
        dummy = None

        def capture_dummy():
            from ttnn.tools import trace_allocation_tracker  # noqa: PLC0415

            x = P.up(torch.zeros(1, 1, 32, 32), ttnn.bfloat16)
            ttnn.add(x, x)  # compile before capture
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                y = ttnn.add(x, x)
            finally:
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            trace_allocation_tracker.acknowledge_corruptible(y)
            return tid, x, y

        if a.trace_check:
            dummy = capture_dummy()
        for i, (slot, p0, T, off) in enumerate(cases):
            NEW.clear()
            n0 = mesh.num_program_cache_entries()
            STATE["on"] = True
            t = time.perf_counter()
            P.prefill(toks[off + p0 : off + p0 + T], slot, p0)
            ttnn.synchronize_device(mesh)
            dt = time.perf_counter() - t
            STATE["on"] = False
            d = mesh.num_program_cache_entries() - n0
            print(f"[case {i}] slot {slot} p0 {p0} T {T} off {off}: {dt:.2f} s, {d} new programs", flush=True)
            if dummy is not None:
                try:
                    ttnn.execute_trace(mesh, dummy[0], cq_id=0, blocking=True)
                    print(f"[case {i}] trace replay after the case: OK (no allocation outlived it)", flush=True)
                except RuntimeError as e:
                    fails += 1
                    print(f"[case {i}] trace replay REFUSED: {str(e)[:3000]}", flush=True)
                    ttnn.release_trace(mesh, dummy[0])
                    import gc  # noqa: PLC0415

                    gc.collect()
                    dummy = capture_dummy()  # judge the next case afresh
            if (i > 0 or a.warmup) and d:
                for k, n in sorted(NEW.items(), key=lambda kv: -kv[1]):
                    print(f"    {n:4d}  {k}", flush=True)
                if a.warmup:
                    fails += 1
        print(f"[stats] {dict(P.stats)}", flush=True)
        if a.warmup:
            print("PASS" if not fails else f"FAIL: {fails} cases compiled or allocated after warmup", flush=True)
        if dummy is not None:
            ttnn.release_trace(mesh, dummy[0])
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
