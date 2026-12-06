# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-MOE direct-op smoke of the pack kernel (``moe_pack.LocalRoutedGather``), audit s6 items 1, 2, 6, 7.  NO PrefillMoe, no expert weights, DRAM tensors only.

Run ONLY as  K1_PACK_AUDITED=1 int.sh <label> 120 [TT_METAL_*=..] -- <this file> --T 512 [--routing all|random|skew90|nonlocal|one_expert|sentinel] [--poison] [--trace]
on ONE claimed chip (lone process; SIGTERM timeout; a hang = stop, SIGTERM, release, report).  ``k1/run_pack_smoke.sh`` runs the whole ladder.

Per routing case, the op runs TWICE on the same inputs (program-cache miss, then hit): counts / offsets (all 256 entries), row_index, weights and the real buffer
rows must be BIT-EXACT vs ``LocalRoutedGather.golden``.  First failure: stop (exit 3).  ``--poison``: a NaN [M, H] bf16 tensor is allocated and freed right before the
first call so ``buffer`` reuses NaN-filled DRAM (rows never written by the kernel must not matter to the checks).  ``--trace`` (after the eager checks of the FIRST case):
capture the op + a DRAM-only consumer, replay x20 blocking then x20 non-blocking, outputs bit-equal to the eager ones every replay (full buffer rows at the first
and last replay of each batch); no L1 tensor is alive (the scratch CB, 90 KB at T=8192, sits in L1 on cores 0..n-1: audit T3).
"""

import argparse
import json
import os
import sys
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.prefill.k1_routing import (
    CASES,
    E_LOC,
    E,
    K,
    check_pack,
    make_routing,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_pack

H = 2048

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, required=True)
ap.add_argument("--routing", default="random", help="a case name or 'all'")
ap.add_argument(
    "--chip", type=int, default=2, help="EP4 chip whose 64 experts are local (first global expert = 64 * chip)"
)
ap.add_argument("--poison", action="store_true")
ap.add_argument("--trace", action="store_true")
ap.add_argument(
    "--time",
    action="store_true",
    help="DEVICE time of the pack program: trace of 20 launches, replayed in windows (us per launch)",
)
ap.add_argument("--out", default=None)
a = ap.parse_args()
if os.environ.get("K1_PACK_AUDITED") != "1":
    sys.exit("the pack kernel (cross-core sync) runs only after the independent audit: K1_PACK_AUDITED=1")
T, LO = a.T, E_LOC * a.chip
fo = open(a.out, "a") if a.out else None


def rec(**k):
    s = json.dumps({"T": T, "chip": a.chip, "watcher": os.environ.get("TT_METAL_WATCHER"), **k})
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=512 << 20)
rc = 0
try:
    dram, rm = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT
    pk = moe_pack.LocalRoutedGather(T, E, E_LOC, K, H)
    M = pk.M
    g = torch.Generator().manual_seed(7)
    x_host = torch.randn(T, H, generator=g).to(torch.bfloat16)
    hidden = ttnn.from_torch(
        x_host.reshape(1, 1, T, H), dtype=ttnn.bfloat16, layout=rm, device=mesh, memory_config=dram
    )
    idx_t = ttnn.from_torch(torch.arange(LO, LO + E_LOC, dtype=torch.int32), dtype=ttnn.uint32, layout=rm, device=mesh)
    n_cores, _, unit_counts = pk.plan_units(T, 130)
    rec(
        ev="start",
        cores=n_cores,
        units_per_core=max(unit_counts),
        M=M,
        scratch_note="scratch CB ~ see wrapper; no L1 tensors allocated here",
    )

    def readback(outs):
        buf, counts, offsets, ri, w = outs
        return dict(
            h_counts=ttnn.to_torch(counts).reshape(1, E),
            h_offsets=ttnn.to_torch(offsets).reshape(1, E),
            h_ri=ttnn.to_torch(ri).reshape(T, K).to(torch.int64),
            h_w=ttnn.to_torch(w).reshape(T, K),
            h_buf=ttnn.to_torch(buf).reshape(M, H),
        )

    def poison():
        p = ttnn.from_torch(
            torch.full((M, H), float("nan"), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=rm,
            device=mesh,
            memory_config=dram,
        )
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(p)

    cases = list(CASES) if a.routing == "all" else [a.routing]
    first_inputs = None
    for ci, case in enumerate(cases):
        ids, scores = make_routing(case, T, LO)
        ids_t = ttnn.from_torch(
            ids.reshape(1, 1, T, K).to(torch.int32),
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=dram,
        )
        vals_t = ttnn.from_torch(
            scores.reshape(1, 1, T, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram
        )
        gold = pk.golden(ids, scores, list(range(LO, LO + E_LOC)), E)
        for rep, label in enumerate(("miss", "hit")):
            if a.poison and rep == 0:
                poison()
            t0 = time.perf_counter()
            outs = pk.op(hidden, ids_t, vals_t, idx_t)
            ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t0) * 1e6
            res = check_pack(**readback(outs), gold=gold, x_host=x_host)
            rec(ev="eager", routing=case, call=label, wall_us=round(dt, 1), poison=a.poison, **res)
            for t_ in outs:
                ttnn.deallocate(t_)
            if not res["ok"]:
                rc = 3
                break
        if rc:
            break
        if first_inputs is None:
            first_inputs = (case, ids_t, vals_t, gold)
        else:
            ttnn.deallocate(ids_t)
            ttnn.deallocate(vals_t)

    if (
        a.time and not rc
    ):  # device time per launch: 20 launches in one trace (inputs of the first case), 8 windows of 5 replays
        case, ids_t, vals_t, gold = first_inputs
        for _ in range(2):  # miss, hit (cached already by the eager loop; kept for safety)
            for t_ in pk.op(hidden, ids_t, vals_t, idx_t):
                ttnn.deallocate(t_)
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        touts = [pk.op(hidden, ids_t, vals_t, idx_t) for _ in range(20)]
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        wins = []
        for _ in range(8):
            t0 = time.perf_counter()
            for _ in range(5):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            wins.append((time.perf_counter() - t0) / (5 * 20) * 1e6)
        wins.sort()
        res = check_pack(**readback(touts[-1]), gold=gold, x_host=x_host)
        ttnn.release_trace(mesh, tid)
        rec(
            ev="pack_device_time",
            routing=case,
            launches_per_trace=20,
            median_us=round(wins[len(wins) // 2], 1),
            min_us=round(wins[0], 1),
            max_us=round(wins[-1], 1),
            us_per_token=round(wins[len(wins) // 2] / T, 4),
            last_launch_bit_exact=res["ok"],
        )
        if not res["ok"]:
            rc = 3

    if a.trace and not rc:
        case, ids_t, vals_t, gold = first_inputs
        small = lambda o: [ttnn.to_torch(t) for t in o[1:]]  # noqa: E731  counts, offsets, row_index, weights
        # the DRAM-only consumer (an eager dry run first: a failure must not happen inside the capture)
        try:
            warm = pk.op(hidden, ids_t, vals_t, idx_t)
            cons = [ttnn.clone(t, memory_config=dram) for t in warm[3:5]]
            ttnn.synchronize_device(mesh)
            for t_ in list(warm) + cons:
                ttnn.deallocate(t_)
            consumer = True
        except Exception as e:  # noqa: BLE001
            consumer = False
            rec(ev="trace_consumer_unavailable", error=str(e).strip().splitlines()[0][:200])
        eager = pk.op(hidden, ids_t, vals_t, idx_t)  # the reference outputs (the program is cached)
        ttnn.synchronize_device(mesh)
        ref_small = small(eager)
        ttnn.deallocate(eager[0])
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        touts = pk.op(hidden, ids_t, vals_t, idx_t)
        tcons = [ttnn.clone(t, memory_config=dram) for t in touts[3:5]] if consumer else []
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        bad_replays = []

        def check_replay(tag, i, full):
            now = small(touts)
            ok = all(torch.equal(p.contiguous(), q.contiguous()) for p, q in zip(now, ref_small))
            if full:
                res = check_pack(**readback(touts), gold=gold, x_host=x_host)
                ok = ok and res["ok"]
            if not ok:
                bad_replays.append((tag, i))
            return ok

        for mode in ("blocking", "nonblocking"):
            for i in range(20):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=(mode == "blocking"))
                if mode == "blocking":
                    check_replay(mode, i, full=i in (0, 19))
            if mode == "nonblocking":
                ttnn.synchronize_device(mesh)  # 20 replays back to back, then one check of everything
                check_replay(mode, 19, full=True)
        ttnn.release_trace(mesh, tid)
        rec(
            ev="trace",
            routing=case,
            replays=40,
            consumer=consumer,
            bad=len(bad_replays),
            first_bad=bad_replays[:3],
            ok=not bad_replays,
        )
        if bad_replays:
            rc = 3
finally:
    ttnn.close_mesh_device(mesh)
sys.exit(rc)
