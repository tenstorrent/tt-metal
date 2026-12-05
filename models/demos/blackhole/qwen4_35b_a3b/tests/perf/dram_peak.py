# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B1-PEAKS (a): raw DRAM bandwidth of ONE Blackhole chip with custom bank-local streaming kernels (ttnn.generic_op,
kernels/dram_stream.cpp). Sweeps readers per bank, page size, blocks in flight, bytes per bank and reps (the slope of time
over reps is the clean streaming rate, the intercept the launch cost); modes r (read), w (write), rw (both on one bank).
Cores per bank: row placement of gpt_oss fused_decode/stream.py (nearest to the bank's optimal NOC0 worker on its row).
Trace replay timing like stock_sweep.py. One JSON line per config. Run via chips.sh (one chip)."""
import argparse
import json
import os
import signal
import time
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--secs", type=float, default=1.0)
ap.add_argument("--mode", default="r")  # comma list of r,w,rw
ap.add_argument("--readers", default="1,2,3,4")
ap.add_argument("--page", default="16384")  # bytes per NOC packet (<= 16384)
ap.add_argument("--blockpages", default="4")
ap.add_argument("--nbuf", default="4")
ap.add_argument("--mbbank", default="4.456")  # MB per bank of the source/dest shard (tile count rounds it)
ap.add_argument("--reps", default="1,4")
ap.add_argument("--wnoc", type=int, default=1)  # NOC of the writer kernel (BRISC): 0 or 1
ap.add_argument("--place", type=int, default=0)  # row placement from the optimal DRAM->worker assignment of NOC 0 or 1
ap.add_argument(
    "--rwsplit", type=int, default=0
)  # rw mode: readers on NOC0-optimal cores, writers on other (NOC1-optimal) cores
ap.add_argument("--banks", default="8")  # comma list: number of banks streaming (first N)
ap.add_argument("--prof", action="store_true")  # also device-profiler kernel durations (untraced)
ap.add_argument("--vcmode", default="rot")  # rot: (bank + r) & 3 like gpt_oss; fix0: all vc 0
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
BANKS = mesh.dram_grid_size().x
grid = mesh.compute_with_storage_grid_size()
_o = [
    mesh.get_optimal_dram_bank_to_logical_worker_assignment(n, ttnn.MeshCoordinate(0, 0))
    for n in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
]
OPT0, OPT1 = [[o[b] for b in sorted(o)] for o in _o]
OPT = OPT1 if a.place else OPT0
rec(
    ev="open",
    visible=os.environ.get("TT_VISIBLE_DEVICES"),
    banks=BANKS,
    grid=str(grid),
    optimal_noc0_workers=[(c.x, c.y) for c in OPT0],
    optimal_noc1_workers=[(c.x, c.y) for c in OPT1],
)
TILEB = 1088


def row_placement(per_bank, OPT=OPT, used=()):
    """gpt_oss row_placement, non-robust branch: per bank the cores of its worker's row nearest the worker (inside the
    row segment up to the next bank worker), then the rest of the row, the row above, the row below."""
    used, out, cand = set(used), {}, {}
    for b, w in enumerate(OPT):
        mates = sorted(c.x for c in OPT if c.y == w.y)
        k, n = mates.index(w.x), len(mates)
        lo = w.x if k else 0
        hi = mates[k + 1] if k + 1 < n else grid.x
        cand[b] = [(w.y, range(lo, hi)), (w.y, range(grid.x)), (w.y - 1, range(grid.x)), (w.y + 1, range(grid.x))]
        out[b] = []
    for phase in range(4):
        for b, w in enumerate(OPT):
            y, xs = cand[b][phase]
            if not 0 <= y < grid.y:
                continue
            for x in sorted(xs, key=lambda x: (abs(x - w.x), x)):
                if len(out[b]) < per_bank and (x, y) not in used:
                    used.add((x, y))
                    out[b].append(ttnn.CoreCoord(x, y))
    for b in out:
        assert len(out[b]) == per_bank
    return out


def shard_tensor(mb_bank):
    """bfp8 tile tensor WIDTH_SHARDED over the 8 banks, ~mb_bank MB per bank (K=2048 rows of tiles)."""
    K = 2048
    bank_tiles = max(1, round(mb_bank * 1e6 / (K // 32 * TILEB)))
    N = bank_tiles * 32 * BANKS
    grid_b = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))})
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid_b, (K, bank_tiles * 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = ttnn.empty([1, 1, K, N], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc)
    return t, (K // 32) * bank_tiles * TILEB


def assign(place, nb=8):
    """[(core, bank, reader index, vc)]; vc distinct among the cores of one row while the 4 vcs last (gpt_oss), else repeats."""
    fixed = []
    for b in range(nb):
        for r, c in enumerate(place[b]):
            vc = 0 if a.vcmode == "fix0" else (b + r) & 3
            for _ in range(4):
                if a.vcmode == "fix0" or not any(c2.y == c.y and v2 == vc for c2, _, _, v2 in fixed):
                    break
                vc = (vc + 1) & 3
            fixed.append((c, b, r, vc))
    return fixed


def build(src, dst, bank_bytes, readers, page, bp, nbuf, reps, mode, nb=8):
    block = page * bp
    nblocks = (bank_bytes // readers) // block
    assert nblocks >= 1, "bank shard smaller than one block per reader"
    if a.rwsplit and mode == "rw":
        rplace = row_placement(readers, OPT0)
        wplace = row_placement(readers, OPT1, used={(c.x, c.y) for cs in rplace.values() for c in cs})
        rfix, wfix = assign(rplace, nb), assign(wplace, nb)
    else:
        rfix = wfix = assign(row_placement(readers), nb)
    rng = lambda fx: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in fx])
    rrng, wrng = rng(rfix), rng(wfix)
    rts = []
    for fx in (rfix, wfix):
        rt = ttnn.RuntimeArgs()
        for c, b, r, vc in fx:
            rt[c.x][c.y] = [src.buffer_address(), dst.buffer_address(), b, vc, r * nblocks * block, reps]
        rts.append(rt)
    ct = [0, page, bp, nblocks, nbuf]
    dmc = ttnn.DataMovementConfigDescriptor
    allr = rrng.merge(wrng) if (a.rwsplit and mode == "rw") else rrng
    cbs = [
        ttnn.CBDescriptor(
            total_size=nbuf * block,
            core_ranges=allr,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat8_b, page_size=page)],
        )
    ]
    kernels = []
    if "r" in mode:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "dram_stream.cpp"),
                core_ranges=rrng,
                compile_time_args=ct,
                runtime_args=rts[0],
                config=dmc(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            )
        )
    if "w" in mode:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "dram_stream.cpp"),
                core_ranges=wrng,
                compile_time_args=ct,
                runtime_args=rts[1],
                defines=[("DS_WRITE", "1")],
                config=dmc(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0 if a.wnoc == 0 else ttnn.NOC.NOC_1
                ),
            )
        )
    moved = nblocks * block * readers * nb * reps  # bytes per direction per launch
    return (
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        moved,
        nblocks,
        len(rfix) + (len(wfix) if wfix is not rfix else 0),
    )


def kernel_ns(fn, mesh, n=3):
    """DEVICE KERNEL / FW duration (ns) of the op via the device profiler (needs TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
    TT_METAL_PROFILER_CPP_POST_PROCESS=1): n untraced calls, each followed by ReadDeviceProfiler; the last program of each read.
    """
    out = {"KERNEL": [], "FW": []}
    for _ in range(n):
        o = fn()
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
        if o is not None:
            try:
                ttnn.deallocate(o)
            except Exception:
                pass
        for dev, ps in (ttnn.get_latest_programs_perf_data() or {}).items():
            if ps:
                for k in out:
                    r = ps[-1].program_analyses_results.get(f"DEVICE {k} DURATION [ns]")
                    if r is not None and r.duration is not None:
                        out[k].append(r.duration)
    return {f"{k.lower()}_ns_median": sorted(v)[len(v) // 2] for k, v in out.items() if v} | {
        f"{k.lower()}_ns_min": min(v) for k, v in out.items() if v
    }


def trace_time(fn, secs):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(10):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    t_end = time.time() + secs
    while (time.time() < t_end or len(wins) < 8) and not stop:
        t0 = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / 50 * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return wins[len(wins) // 2], wins[0], len(wins)


L = lambda s, f=str: [f(v) for v in s.split(",")]
for mb in L(a.mbbank, float):
    src, bank_bytes = shard_tensor(mb)
    dst, _ = shard_tensor(mb)
    for mode in L(a.mode):
        for readers in L(a.readers, int):
            for page in L(a.page, int):
                for bp in L(a.blockpages, int):
                    for nbuf in L(a.nbuf, int):
                        for reps, nb in [(r_, n_) for n_ in L(a.banks, int) for r_ in L(a.reps, int)]:
                            if stop:
                                break
                            base = dict(
                                ev="cfg",
                                mode=mode,
                                mb_bank=round(bank_bytes / 1e6, 3),
                                readers=readers,
                                page=page,
                                blockpages=bp,
                                nbuf=nbuf,
                                reps=reps,
                                vcmode=a.vcmode,
                                wnoc=a.wnoc,
                                place=a.place,
                                rwsplit=a.rwsplit,
                                banks=nb,
                            )
                            try:
                                prog, moved, nblocks, ncores = build(
                                    src, dst, bank_bytes, readers, page, bp, nbuf, reps, mode, nb
                                )
                                med, mn, nw = trace_time(lambda: ttnn.generic_op([src, dst], prog), a.secs)
                                dirs = 2 if mode == "rw" else 1
                                kn = (
                                    kernel_ns(lambda: (ttnn.generic_op([src, dst], prog), None)[1], mesh)
                                    if a.prof
                                    else {}
                                )
                                if kn:
                                    kn["GBps_per_dir_kernel_median"] = round(moved / kn["kernel_ns_median"], 1)
                                rec(
                                    **base,
                                    cores=ncores,
                                    nblocks=nblocks,
                                    bytes_per_dir=moved,
                                    median_us=round(med, 2),
                                    min_us=round(mn, 2),
                                    windows=nw,
                                    GBps_per_dir_median=round(moved / med / 1e3, 1),
                                    GBps_per_dir_min=round(moved / mn / 1e3, 1),
                                    GBps_total_median=round(dirs * moved / med / 1e3, 1),
                                    **kn,
                                )
                            except Exception as e:
                                rec(
                                    **base,
                                    error=" | ".join(
                                        l.strip()
                                        for l in str(e).splitlines()
                                        if l.strip() and not l.lstrip().startswith("---")
                                    )[:500],
                                )
rec(ev="done", terminated=stop)
ttnn.close_mesh_device(mesh)
