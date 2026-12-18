#!/usr/bin/env python3
"""Per-op prefill profile: every ttnn call made from tt/prefill*.py is bracketed by device synchronizations and its
wall time is accumulated per call site (file:line, op) and per part (the Timers key active at that moment).
Run through tools/devjob.sh:   python -u tests/profile_prefill.py [--length 4096] [--top 60] [--out x.json]
The per-op times include each op's host dispatch (tens of us); the total is above the unprofiled time."""
import argparse
import functools
import inspect
import json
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

STATS = defaultdict(lambda: [0.0, 0])
PART = defaultdict(lambda: [0.0, 0])
STATE = {"on": False, "mesh": None, "P": None, "depth": 0}


def wrap(mod, name):
    f = getattr(mod, name)
    if not callable(f) or getattr(f, "_q4wrapped", False):
        return

    @functools.wraps(f)
    def g(*a, **k):
        if not STATE["on"] or STATE["depth"]:
            return f(*a, **k)
        fr = inspect.currentframe().f_back
        fn = os.path.basename(fr.f_code.co_filename)
        if not fn.startswith("prefill"):
            fr = fr.f_back
            fn = os.path.basename(fr.f_code.co_filename) if fr else ""
        if not fn.startswith("prefill"):
            return f(*a, **k)
        key = f"{fn}:{fr.f_lineno} {name}"
        if fr.f_code.co_name in ("mm", "cols", "norm", "rows_rm", "allreduce", "up", "_run") and fr.f_back:
            key = f"{os.path.basename(fr.f_back.f_code.co_filename)}:{fr.f_back.f_lineno}>{key}"
        if name in ("matmul", "linear", "sparse_matmul") and len(a) >= 2:
            try:
                key += f" {list(a[0].shape)}x{list(a[1].shape)}"
            except Exception:
                pass
        STATE["depth"] += 1
        try:
            ttnn.synchronize_device(STATE["mesh"])
            t = time.perf_counter()
            r = f(*a, **k)
            ttnn.synchronize_device(STATE["mesh"])
            dt = time.perf_counter() - t
        finally:
            STATE["depth"] -= 1
        s = STATS[key]
        s[0] += dt
        s[1] += 1
        part = STATE["P"].T._k if STATE["P"] is not None else None
        p = PART[str(part)]
        p[0] += dt
        p[1] += 1
        return r

    g._q4wrapped = True
    setattr(mod, name, g)


def install():
    mods = [ttnn, ttnn.experimental, ttnn.transformer]
    for m in mods:
        for n in dir(m):
            if n.startswith("_") or n[0].isupper():
                continue
            try:
                obj = getattr(m, n)
            except Exception:
                continue
            if inspect.ismodule(obj) or isinstance(obj, type):
                continue
            if n in ("synchronize_device", "get_device_tensors", "to_torch", "from_torch", "MathFidelity"):
                continue
            if callable(obj):
                try:
                    wrap(m, n)
                except Exception:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--top", type=int, default=70)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    L = a.length
    base = torch.load(GOLD)["tokens"].tolist()
    toks = (base * (L // len(base) + 1))[:L]
    mesh = open_q4_mesh()
    try:
        W = Qwen4Weights(mesh)
        W.load_all(verbose=False)
        mb = -(-L // 64)
        st = Qwen4State(mesh, W.cfg, num_blocks=mb + 8, max_blocks_per_user=mb)
        st.page_table[0] = np.arange(mb)
        P = Qwen4Prefill(mesh, W, st, max_chunk=4096)
        ttnn.synchronize_device(mesh)
        t = time.perf_counter()
        P.prefill(toks, 0, 0)  # compile
        ttnn.synchronize_device(mesh)
        t1 = time.perf_counter()
        P.prefill(toks, 0, 0)
        ttnn.synchronize_device(mesh)
        t2 = time.perf_counter()
        print(f"[time] L={L} first {t1 - t:.3f} s, warm {t2 - t1:.3f} s", flush=True)
        install()
        STATE.update(on=True, mesh=mesh, P=P)
        P.T.enabled = True
        P.T.t.clear()
        t = time.perf_counter()
        P.prefill(toks, 0, 0)
        P.T.stop()
        tot = time.perf_counter() - t
        STATE["on"] = False
        busy = sum(v[0] for v in STATS.values())
        print(f"[profile] L={L} total {tot:.3f} s, in ops {busy:.3f} s", flush=True)
        print("[parts]", flush=True)
        for k, (s, n) in sorted(PART.items(), key=lambda kv: -kv[1][0]):
            print(f"    {k:24s} {s * 1e3:9.1f} ms  {n:6d} ops", flush=True)
        print("[ops]", flush=True)
        for k, (s, n) in sorted(STATS.items(), key=lambda kv: -kv[1][0])[: a.top]:
            print(f"    {k:52s} {s * 1e3:9.1f} ms  {n:5d} calls  {s / n * 1e3:8.3f} ms/call", flush=True)
        if a.out:
            json.dump(
                dict(L=L, warm_s=t2 - t1, total=tot, parts=dict(PART), ops=dict(STATS)), open(a.out, "w"), indent=1
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
