# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""skew_placement step 1 — is the per-core kernel-start skew REAL, or a per-core wall-clock OFFSET?

Every core of the full compute grid runs kernels/probe_responder.cpp (BRISC / NoC1): it stamps its kernel start
with its own wall clock. One hub core runs kernels/probe_hub.cpp (NCRISC / NoC0) and ping-pongs each responder in
turn (ping on NoC0, reply on NoC1 = the same physical route reversed), so each responder's clock offset against the
hub's clock is measured as theta = tB - (tA0 + tA3) / 2 (NTP; error <= RTT / 2, the min-RTT round of R is used).

  apparent start (what the profiler shows)   = start_c - min_c start_c          (each core on its own clock)
  real start (one clock: the hub's)          = (start_c - theta_c) - min_c (...)

If the apparent column ladder survives in the real starts, the skew is real; if it collapses (theta_c tracks the
apparent start), the profiler skew is a timer-base artifact.

Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend -k probe
Results: results/probe_<hub>.json + a column table in the log. Nothing is asserted about timing.
"""

import json
import os
import socket
import statistics
from collections import defaultdict
from pathlib import Path

import pytest
import ttnn
from loguru import logger

HERE = Path(__file__).parent
KDIR = HERE / "kernels"
RESULTS = HERE / "results"
ROUNDS = int(os.environ.get("SKEW_PROBE_ROUNDS", "8"))
SLOT_BYTES = 64
SEM_PING, SEM_REPLY = 0, 1
CB_REC, CB_TABLE = 0, 1


def _s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def run_probe(device, hub):
    import torch

    grid = device.compute_with_storage_grid_size()
    cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    n = len(cores)
    resp = [c for c in cores if c != hub]
    table_words = 4 + len(resp) * ROUNDS * 4
    table_bytes = -(-table_words * 4 // SLOT_BYTES) * SLOT_BYTES
    total_bytes = n * SLOT_BYTES + table_bytes
    out = ttnn.from_torch(
        torch.zeros((1, total_bytes // 4), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    page_bytes = out.buffer_page_size()
    all_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    hub_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*hub), ttnn.CoreCoord(*hub))])
    virt = {c: device.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in cores}

    def cb(idx, size, ranges):
        return ttnn.CBDescriptor(
            total_size=size,
            core_ranges=ranges,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=size)],
        )

    resp_rt = ttnn.RuntimeArgs()
    addr = out.buffer_address()
    hv = virt[hub]
    for i, c in enumerate(cores):
        rounds = 0 if c == hub else ROUNDS
        resp_rt[c[0]][c[1]] = [addr, i * SLOT_BYTES, rounds, hv.x, hv.y, (c[0] << 8) | c[1]]
    hub_rt = ttnn.RuntimeArgs()
    hub_rt[hub[0]][hub[1]] = [addr, n * SLOT_BYTES, len(resp)] + [w for c in resp for w in (virt[c].x, virt[c].y)]
    acc = ttnn.TensorAccessorArgs(out).get_compile_time_args()
    responder = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "probe_responder.cpp"),
        core_ranges=all_set,
        compile_time_args=[SEM_PING, SEM_REPLY, CB_REC, page_bytes, *acc],
        runtime_args=resp_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    hubk = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "probe_hub.cpp"),
        core_ranges=hub_set,
        compile_time_args=[SEM_PING, SEM_REPLY, CB_TABLE, ROUNDS, page_bytes, *acc],
        runtime_args=hub_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    desc = ttnn.ProgramDescriptor(
        kernels=[responder, hubk],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=SEM_PING, core_ranges=all_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_REPLY, core_ranges=all_set, initial_value=0),
        ],
        cbs=[cb(CB_REC, SLOT_BYTES, all_set), cb(CB_TABLE, table_bytes, hub_set)],
    )
    res = ttnn.generic_op([out], desc)
    w = [v & 0xFFFFFFFF for v in ttnn.to_torch(res).flatten().tolist()]

    rec = {}
    for i, c in enumerate(cores):
        s = w[i * 16 : (i + 1) * 16]
        assert s[5] == 0xC0FFEE, f"core {c}: record missing"
        assert s[1] == ((c[0] << 8) | c[1])
        rec[c] = {"start": s[0], "vx": s[2], "vy": s[3]}
    t = w[n * 16 :]
    hub_start = t[0]
    assert t[1] == len(resp) and t[2] == ROUNDS
    best = {}
    for k in range(len(resp) * ROUNDS):
        ta0, tb, ta3, i = t[4 + 4 * k : 8 + 4 * k]
        rtt = _s32(ta3 - ta0)
        theta = _s32(tb - ta0) - rtt / 2
        c = resp[i]
        best.setdefault(c, []).append((rtt, theta))
    out_rows = []
    ref = rec[hub]["start"]
    for c in cores:
        if c == hub:
            rtt, theta, thetas = 0, 0.0, [0.0]
        else:
            rtt, theta = min(best[c])
            thetas = [th for _, th in best[c][1:]]  # round 0 may hit a not-yet-started responder
        app = _s32(rec[c]["start"] - ref)
        out_rows.append(
            {
                "core": c,
                "virt": (rec[c]["vx"], rec[c]["vy"]),  # the core's own NOC_NODE_ID (my_x[0], my_y[0])
                "api_virt": (virt[c].x, virt[c].y),  # device.worker_core_from_logical_core
                "apparent": app,
                "theta": theta,
                "theta_spread": max(thetas) - min(thetas),
                "rtt": rtt,
                "real": app - theta,
            }
        )
    return {
        "hub": hub,
        "hub_virt": (hv.x, hv.y),
        "hub_ncrisc_start_minus_brisc": _s32(hub_start - ref),
        "rows": out_rows,
    }


def _report(res, freq_mhz):
    rows = res["rows"]
    a0 = min(r["apparent"] for r in rows)
    r0 = min(r["real"] for r in rows)
    by_col = defaultdict(list)
    for r in rows:
        by_col[r["virt"][0]].append(r)
    ns = lambda cyc: cyc * 1000.0 / freq_mhz
    lx = {r["virt"][0]: r["core"][0] for r in rows}
    lines = [
        "logical x per noc x: " + ", ".join(f"{x}<-L{lx[x]}" for x in sorted(lx)),
        f"hub logical {res['hub']} virt {res['hub_virt']}  (cycles -> ns at {freq_mhz} MHz)",
        f"{'virt x':>6s} {'n':>3s} {'apparent start ns':>18s} {'clock offset ns':>16s} {'REAL start ns':>14s} "
        f"{'rtt ns':>7s} {'theta spread':>12s}",
    ]
    for x in sorted(by_col, key=lambda x: statistics.median(ns(r["apparent"] - a0) for r in by_col[x])):
        rs = by_col[x]
        med = lambda k, off=0: statistics.median(ns(r[k] - off) for r in rs)
        lines.append(
            f"{x:6d} {len(rs):3d} {med('apparent', a0):18.0f} {statistics.median(ns(r['theta']) for r in rs):16.0f} "
            f"{med('real', r0):14.0f} {statistics.median(ns(r['rtt']) for r in rs):7.0f} "
            f"{max(ns(r['theta_spread']) for r in rs):12.0f}"
        )
    app = [ns(r["apparent"] - a0) for r in rows]
    real = [ns(r["real"] - r0) for r in rows]
    lines.append(f"apparent first->last {max(app):.0f} ns; real first->last {max(real):.0f} ns")
    by_row = defaultdict(list)
    for r in rows:
        by_row[r["virt"][1]].append(r)
    lines.append(
        "real start by virt y (median ns): "
        + ", ".join(f"y{y}={statistics.median(ns(r['real'] - r0) for r in by_row[y]):.0f}" for y in sorted(by_row))
    )
    return "\n".join(lines)


@pytest.mark.parametrize("hub", [(7, 0), (0, 0), (5, 5)], ids=["hub_7_0", "hub_0_0", "hub_5_5"])
def test_probe(device, hub):
    freq = float(os.environ.get("SKEW_PROBE_MHZ", "1350"))
    res = run_probe(device, hub)
    res2 = run_probe(device, hub)  # repeat: the offsets of a fixed clock pair must reproduce
    RESULTS.mkdir(exist_ok=True)
    name = f"probe_hub{hub[0]}_{hub[1]}"
    (RESULTS / f"{name}.json").write_text(
        json.dumps(
            {"box": socket.gethostname(), "arch": str(device.arch()), "runs": [res, res2]}, indent=1, default=list
        )
    )
    logger.info("\n" + _report(res, freq) + "\n--- repeat ---\n" + _report(res2, freq))
