# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP5: the HOST part of the per-round feeds of the V2 round (no device): what the host computes and converts before every ``copy_host_to_device_tensor``.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python tests/perf/mtp/host_feed_bench.py [--users 8] [--reps 200]

Measures (median microseconds per round, one process, host only; WP7a before / after): the per-lane QSA step inputs (reference ``StepInputs.host_lanes`` + ``from_torch`` of its 21 tables vs the
vectorised 8-table ``host_feed.LaneTables``), the one-hot masks (6 PLE taps, 2 PLE writes, 2 accept masks), the PLE staging rows; ``--ple`` adds the real table gather.  The device side (``copy_host_to_device_tensor`` x devices, the stage-trace launches, the 4 token reads) is NOT measured here:
it needs the ring (the wall - replay-only gap of WP4 is 1.1-1.5 ms per round in total).
"""

import argparse
import statistics
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import host_feed as HF
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import PleLaneRing, lane_positions

CTX = 8320


def med(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e6


def old_onehot(slots, SLOTS=9, ROWS=32):
    m = torch.zeros(SLOTS, 1, ROWS, 1)
    for lane, sl in enumerate(slots):
        if sl is not None:
            m[sl % SLOTS, 0, lane, 0] = 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument(
        "--ple",
        action="store_true",
        help="also time the real PLE table gather (mmap vs pread; needs the checkpoint, ~40 GB page cache)",
    )
    a = ap.parse_args()
    B, h = a.users, a.users // 2
    n = 2 * h
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, h, CTX)
    si = qs.StepInputs(s, 0, cos, sin, h, 2)
    pos = np.random.default_rng(0).integers(100, 3000, size=B)
    lp = lane_positions(pos, B, h)
    pairs = (0, 1)
    ref_hosts = [si.host_lanes(lp[16 * p : 16 * p + n]) for p in pairs]
    used = HF.SUPPORTED & {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row"}
    fast = HF.LaneTables(si, used)
    fast_hosts = [fast(lp[16 * p : 16 * p + n]) for p in pairs]
    nbytes = lambda hs: sum(t.numel() * t.element_size() for t, _, _ in hs.values())  # noqa: E731
    conv = lambda hosts: [
        ttnn.from_torch(t, dtype=dt, layout=lay) for hh in hosts for t, dt, lay in hh.values()
    ]  # noqa: E731
    big = sorted(((t.numel() * t.element_size(), k) for k, (t, _, _) in ref_hosts[0].items()), reverse=True)[:4]
    print(
        f"QSA step inputs per owner layer (B = {B}, {h} users x 2 rows per pair, 2 pairs); largest: {[(k, f'{b / 1e3:.0f} KB') for b, k in big]}"
    )
    r = a.reps
    t_ref = med(lambda: [si.host_lanes(lp[16 * p : 16 * p + n]) for p in pairs], r)
    t_fast = med(lambda: [fast(lp[16 * p : 16 * p + n]) for p in pairs], r)
    t_cref = med(lambda: conv(ref_hosts), max(r // 4, 10))
    t_cfast = med(lambda: conv(fast_hosts), max(r // 4, 10))
    print(
        f"  BEFORE: {len(ref_hosts[0])} tensors / pair, {nbytes(ref_hosts[0]) / 1e3:.0f} KB / pair: host_lanes x 2 pairs {t_ref:.0f} us + from_torch {t_cref:.0f} us = {t_ref + t_cref:.0f} us"
    )
    print(
        f"  AFTER : {len(fast_hosts[0])} tensors / pair, {nbytes(fast_hosts[0]) / 1e3:.0f} KB / pair: LaneTables x 2 pairs {t_fast:.0f} us + from_torch {t_cfast:.0f} us = {t_fast + t_cfast:.0f} us"
    )

    ring = PleLaneRing.__new__(PleLaneRing)
    rpos = np.asarray(pos)
    t_old = med(lambda: [old_onehot([int(p) + k for p in pos]) for k in range(10)], r)
    t_new = med(lambda: [ring._onehot(rpos + k) for k in range(10)], r)
    masks = [ring._onehot(rpos + k) for k in range(10)]
    t_mconv = med(
        lambda: [
            ttnn.from_torch(m.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for m in masks
        ],
        r,
    )
    print(
        f"one-hot masks (6 PLE taps + 2 PLE writes + 2 accept): build BEFORE {t_old:.0f} us, AFTER {t_new:.0f} us; from_torch (tile bf16 [9,1,32,1]) x10 {t_mconv:.0f} us"
    )
    st = torch.zeros(32, 2048, dtype=torch.int16)
    t_ple = med(lambda: ttnn.from_torch(st.view(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), r)
    print(f"PLE staging rows x2 per round: from_torch [32, 2048] bf16 {t_ple:.0f} us each")
    before = t_ref + t_cref + t_old + t_mconv + 2 * t_ple
    after = t_fast + t_cfast + t_new + t_mconv + 2 * t_ple
    print(
        f"HOST COMPUTE PER ROUND (tables + conversions + masks + PLE staging; excludes the n-gram gather and the enqueue / transfer): BEFORE {before:.0f} us, AFTER {after:.0f} us"
    )
    if a.ple:
        ple_gather(B)


def ple_gather(B):
    import statistics as st

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable

    snap = "/home/ttuser/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
    tm, tp = PleTable.open(snap, mode="mmap", advise=False), PleTable.open(snap, mode="pread", advise=True)
    t0 = time.perf_counter()
    frac = tp.resident_fraction()
    print(f"PLE table resident in the page cache: {100 * frac:.2f} % (scan {time.perf_counter() - t0:.2f} s)")
    rng = np.random.default_rng(5)
    total = tm.rows_per_shard * len(tm._file_of)
    rows = B * 2 * 16  # B users x 2 tokens x 16 heads per round
    out = np.empty((rows, tm.width), dtype=np.int16)
    res = {"mmap": [], "pread+advise": []}
    for _ in range(30):
        ids = rng.integers(0, total - 1, size=rows)
        t0 = time.perf_counter()
        tm.gather(ids, out)
        res["mmap"].append((time.perf_counter() - t0) * 1e3)  # noqa: E702
        ids = rng.integers(0, total - 1, size=rows)
        t0 = time.perf_counter()
        tp.gather(ids, out)
        res["pread+advise"].append((time.perf_counter() - t0) * 1e3)  # noqa: E702
    for k, v in res.items():
        print(
            f"  PLE gather of {rows} random rows, {k}: median {st.median(v):.3f} ms, p90 {sorted(v)[int(0.9 * len(v))]:.3f} ms, max {max(v):.3f} ms"
        )


if __name__ == "__main__":
    main()
