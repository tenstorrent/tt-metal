"""Experts stage of prefill on real routes: time of three ways to give the experts to cores, simulated per chip.

  python tools/prefill_routes.py
A task is one expert (this chip's quarter, 8 slices of 124,416 B, one per bank) and at most `cap` of its tokens, run by one
core that takes the next task from a list sorted by size; a core reads up to 4 slices ahead. The readers share --bw GB/s, one
core takes at most --core GB/s. Compute: 1728 tile matmuls per 32 tokens (or part of 32) at --cyc cycles."""
import argparse
import numpy as np
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden

SLICE = 124416


def simulate(tasks, cores, bw, core_bw, slice_us, ahead=4, dt=0.5):
    """tasks: tile rows per task, largest first; -> us"""
    tasks = np.asarray(tasks); n = len(tasks) * 8
    dur = np.repeat(tasks, 8) * slice_us
    own = np.full((cores, n + 1), -1, dtype=np.int32)   # slice numbers in the order a core reads them
    got = np.zeros(cores, int); done = np.zeros(cores, int)
    left = np.zeros(cores); busy = np.zeros(cores); nxt = 0; t = 0.0
    c = np.arange(cores)
    while True:
        want = (left <= 0) & (got - done < ahead)
        for k in np.flatnonzero(want):
            if got[k] % 8 == 0:
                if nxt == len(tasks): continue
                own[k, got[k]:got[k] + 8] = np.arange(8) + 8 * nxt; nxt += 1
            left[k] = SLICE
        act = left > 0
        if act.any():
            left[act] -= min(core_bw, bw / act.sum()) * 1e3 * dt
            fin = act & (left <= 0); got[fin] += 1; left[fin] = 0
        idle = (busy <= 0) & (done < got)
        busy[idle] += dur[own[c[idle], done[idle]]]
        run = busy > 0
        busy[run] -= dt
        done[run & (busy <= 0)] += 1
        t += dt
        if nxt == len(tasks) and (done == got).all() and not (left > 0).any() and (got % 8 == 0).all(): return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--bw", type=float, default=375); a.add_argument("--core", type=float, default=40)
    a.add_argument("--cyc", type=float, default=36.6); a.add_argument("--cores", type=int, default=104)
    a = a.parse_args()
    us = 1728 / 8 * a.cyc / 1350
    print(f"{a.cores} cores, {a.bw:.0f} GB/s; per chunk: experts used, then per cap: tasks, simulated us; ideal = max(FPU, one read of each expert)")
    for T in (128, 512, 1024, 2048, 4096):
        rows = {}
        for text, l in (("mixed4k", 2), ("mixed4k", 11), ("code", 5)):
            ids = Golden(text).stage(l, "top_ids").numpy()
            if len(ids) < min(T, 1800): continue
            c = np.bincount(ids[:T].reshape(-1), minlength=512); c = c[c > 0]; n = min(T, len(ids))
            fpu = n / 2 * us * 8 / a.cores; dram = len(c) * SLICE * 8 / a.bw / 1e3
            out = [f"ideal {max(fpu, dram):5.0f} (FPU {fpu:4.0f} DRAM {dram:4.0f})"]
            for cap in (32, 64, 128, 256):
                k = np.concatenate([[cap] * (x // cap) + ([x % cap] if x % cap else []) for x in c]).astype(int)
                r = np.sort(-(-k // 32))[::-1]
                out.append(f"cap {cap}: {len(r):4d} {simulate(r, a.cores, a.bw, a.core, us):5.0f}")
            print(f"T={n:4d} {text:8s} layer {l:2d} experts {len(c):3d}  " + "   ".join(out), flush=True)
