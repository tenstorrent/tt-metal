# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-G1a (K-G, D-715), ONE chip, ~10 min, no checkpoint: what the five tap copies cost and whether they are exact.

Per source memory config (``act`` = the GDN in-projection's L1 width-shard of 32 cores, where the block of a GDN tap layer lives; ``dram`` = interleaved DRAM, the QSA / non-direct case):
  * ``Taps`` slots allocated once; a trace of ``n`` x ``ttnn.copy(block, slot_i)`` (n = 1, 5, 10, 20) captured and replayed ``--reps`` times (blocking), 5 windows, median;
    cost per copy = slope of (n) (the trace launch floor cancels), cost of the round's 5 copies = 5 x slope.  Gate: 5 copies <= 50 us (stop 100 us).
  * exactness: random bf16 block, slot == block bit for bit after a replay; slot ``buffer_address`` unchanged by capture and replay (stable address: the draft's consumer is traced too).
Prints one json line per cell and a verdict line.  exit 0 = gate met, 1 = over the gate (>= 50 us: take the gr_read second output), 2 = stop (>= 100 us or inexact).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface


def block_in(mesh, kind: str, k: int = 2048, nc: int = 32):
    t = torch.randn(1, 1, iface.TILE_ROWS, k).to(torch.bfloat16)
    if kind == "dram":
        mc = ttnn.DRAM_MEMORY_CONFIG
    else:  # the in-projection activation shard: width-sharded over nc cores, shard [32, k / nc]
        grid = ttnn.CoreGrid(x=8, y=nc // 8)
        mc = ttnn.create_sharded_memory_config(
            shape=(1, 1, iface.TILE_ROWS, k),
            core_grid=grid,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
        )
    return t, ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def replay_us(mesh, n: int, block, slots, reps: int, windows: int = 5) -> float:
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for i in range(n):
        ttnn.copy(block, slots[i % len(slots)])
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(windows):
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ts.append((time.perf_counter() - t0) / reps * 1e6)
    ttnn.release_trace(mesh, tid)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--gate-us", type=float, default=50.0)
    ap.add_argument("--stop-us", type=float, default=100.0)
    a = ap.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    worst, exact = 0.0, True
    try:
        taps = hc_taps.install(mesh)
        addr0 = [s.buffer_address() for s in taps.slots]
        for kind in ("act", "dram"):
            host, block = block_in(mesh, kind)
            ns = (1, 5, 10, 20)
            us = {n: replay_us(mesh, n, block, taps.slots, a.reps) for n in ns}
            slope = (us[20] - us[1]) / 19
            five = 5 * slope
            ttnn.copy(block, taps.slots[0])
            got = ttnn.to_torch(ttnn.get_device_tensors(taps.slots[0])[0]).reshape(iface.TILE_ROWS, -1)
            ok = bool(torch.equal(got, host.reshape(iface.TILE_ROWS, -1)))
            stable = [s.buffer_address() for s in taps.slots] == addr0
            exact &= ok and stable
            worst = max(worst, five)
            print(
                json.dumps(
                    dict(
                        cell=kind,
                        replay_us={str(n): round(v, 2) for n, v in us.items()},
                        copy_us=round(slope, 2),
                        five_copies_us=round(five, 2),
                        exact=ok,
                        stable_addr=stable,
                    )
                ),
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(mesh)
    verdict = "STOP" if (worst >= a.stop_us or not exact) else ("OVER" if worst >= a.gate_us else "PASS")
    print(f"G-G1a {verdict}: five copies {worst:.1f} us (gate {a.gate_us}, stop {a.stop_us}), exact+stable {exact}")
    return {"PASS": 0, "OVER": 1, "STOP": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
