"""common.all_reduce with caller-owned semaphores (NEMOCHONK_AR_SEMS, common.AR_SEMS) vs the current path (stock
ttnn.reduce_scatter + ttnn.all_gather, semaphores created per program build in L1_SMALL), and vs fixed-row pieces
(1024 rows + binary remainders, current path per piece; the lead's first scheme), on every prefill T bucket that takes
the ring program: [T, 3072] bf16 and [T, 768] fp32 per chip partials.
Per variant: L1_SMALL per bank grown over the whole sweep (variants that share programs with the current path run
before it), ms per call (median of 10 warm, synchronized), and the output's digest on all 4 chips vs the current path
(bit-identical expected for SEMS: the same ring reduce_scatter program and a gather). Then SEMS again: a mixed-shape
stress (every case back to back, 20 rounds, no synchronize between calls) whose digests must equal the first SEMS run
(semaphore reuse across shapes), and L1_SMALL + 0.
FAIL if SEMS differs from the current path on any case or chip, the stress differs, or SEMS grows L1_SMALL by more than
its fixed semaphores (1024 B) over the sweep.
Run (snapjob, lane all): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.ar_sems
"""
import hashlib
import statistics
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.model import PREFILL_BUCKETS

PIECE = 1024


def l1s(mesh):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
    return int(v.total_bytes_allocated_per_bank)


def digest(t):
    h = []
    for x in ttnn.get_device_tensors(t):
        a = ttnn.to_torch(x)
        h.append(hashlib.sha1(a.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16])
    return tuple(h)


def pieces(rows):
    out, r = [], 0
    while rows - r >= PIECE:
        out.append((r, r + PIECE))
        r += PIECE
    b = PIECE // 2
    while r < rows:
        if rows - r >= b:
            out.append((r, r + b))
            r += b
        b //= 2
    return out


def ar_pieces(t):
    rows, d = t.padded_shape[2], t.padded_shape[3]
    ps = pieces(rows)
    if len(ps) == 1:
        return common.all_reduce(t)
    ys = []
    for r0, r1 in ps:
        x = ttnn.slice(t, [0, 0, r0, 0], [1, 1, r1, d])
        ys.append(common.all_reduce(x))
        ttnn.deallocate(x)
    y = ttnn.concat(ys, dim=2)
    for v in ys:
        ttnn.deallocate(v)
    return y


def timed(mesh, fn, t, n=10):
    for _ in range(3):
        ttnn.deallocate(fn(t))
    ttnn.synchronize_device(mesh)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        y = fn(t)
        ttnn.synchronize_device(mesh)
        ts.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(y)
    return statistics.median(ts)


def main():
    mesh = open_mesh()
    fails = []
    try:
        cases = []
        g = torch.Generator().manual_seed(0)
        for T in PREFILL_BUCKETS:
            for D, dt in ((3072, ttnn.bfloat16), (768, ttnn.float32)):
                x = torch.randn(4, 1, T, D, generator=g)
                t = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if common._ROWINV or common._ring_rs(t):
                    cases.append((T, D, dt, t))
                else:
                    ttnn.deallocate(t)
        print(f"cases (ring program): {[(T, D) for T, D, _, _ in cases]}", flush=True)

        res = {}
        for name, sems, fn in (("sems", True, common.all_reduce), ("pieces", False, ar_pieces),
                               ("current", False, common.all_reduce)):
            common.AR_SEMS = sems
            a0 = l1s(mesh)
            for T, D, dt, t in cases:
                y = fn(t)
                dg = digest(y)
                ttnn.deallocate(y)
                ms = timed(mesh, fn, t)
                res[(name, T, D)] = (dg, ms)
            a1 = l1s(mesh)
            res[(name, "l1s")] = a1 - a0
            print(f"VARIANT {name}: L1_SMALL +{a1 - a0} B per bank over {len(cases)} cases (now {a1})", flush=True)

        tot = {"sems": 0.0, "pieces": 0.0, "current": 0.0}
        for T, D, dt, _ in cases:
            dc, mc = res[("current", T, D)]
            row = []
            for name in ("sems", "pieces"):
                dv, mv = res[(name, T, D)]
                same = dv == dc
                row.append(f"{name} {mv:.3f} ms ({(mv / mc - 1) * 100:+.1f} %) {'bit-equal' if same else 'DIFFERS'}")
                if name == "sems" and not same:
                    fails.append(f"sems differs at T={T} D={D}")
                tot[name] += mv
            tot["current"] += mc
            print(f"RES T={T} [{T},{D}] {dt}: current {mc:.3f} ms; " + "; ".join(row), flush=True)
        print(f"RES sum over cases: current {tot['current']:.2f} ms, sems {tot['sems']:.2f} "
              f"({(tot['sems'] / tot['current'] - 1) * 100:+.2f} %), pieces {tot['pieces']:.2f} "
              f"({(tot['pieces'] / tot['current'] - 1) * 100:+.2f} %)", flush=True)
        if res[("sems", "l1s")] > 1024:
            fails.append(f"sems L1_SMALL +{res[('sems', 'l1s')]} > 1024")

        # stress: mixed shapes back to back on the cycled semaphores, no synchronize between calls
        common.AR_SEMS = True
        a0 = l1s(mesh)
        bad = 0
        for rnd in range(20):
            ys = [(T, D, common.all_reduce(t)) for T, D, _, t in cases]
            for T, D, y in ys:
                if rnd % 5 == 4 and digest(y) != res[("sems", T, D)][0]:
                    bad += 1
                ttnn.deallocate(y)
        ttnn.synchronize_device(mesh)
        a1 = l1s(mesh)
        print(f"RES stress: 20 rounds x {len(cases)} mixed shapes, {bad} digest mismatches (checked every 5th round); "
              f"L1_SMALL +{a1 - a0}", flush=True)
        if bad:
            fails.append(f"stress: {bad} mismatches")
        if a1 != a0:
            fails.append(f"stress grew L1_SMALL by {a1 - a0}")
    finally:
        close_mesh(mesh)
    print("FAILS", fails, flush=True)
    print("PASS" if not fails else "FAIL", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
