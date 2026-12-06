# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP5: the HOST part of the per-round feeds of the V2 round (no device): what the host computes and converts before every ``copy_host_to_device_tensor``.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python tests/perf/mtp/host_feed_bench.py [--users 8] [--reps 200]

Measures (median microseconds per round, one process, host only): the per-lane QSA step inputs (``StepInputs.host_lanes`` for the 2 pairs of the ring + the ``from_torch`` of every table), the one-hot
masks (6 PLE taps, 2 PLE writes, 2 accept masks), the PLE staging rows.  The device side (``copy_host_to_device_tensor`` x devices, the stage-trace launches, the 4 token reads) is NOT measured here:
it needs the ring (the wall - replay-only gap of WP4 is 1.1-1.5 ms per round in total).
"""

import argparse
import statistics
import time

import numpy as np
import torch

import ttnn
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    B, h = a.users, a.users // 2
    n = 2 * h
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, h, CTX)
    si = qs.StepInputs(s, 0, cos, sin, h, 2)
    pos = np.random.default_rng(0).integers(100, 3000, size=B)
    lp = lane_positions(pos, B, h)
    hosts = [si.host_lanes(lp[16 * p : 16 * p + n]) for p in (0, 1)]
    names = list(hosts[0])
    nbytes = sum(t.numel() * t.element_size() for t, _, _ in hosts[0].values())
    t_tables = med(lambda: [si.host_lanes(lp[16 * p : 16 * p + n]) for p in (0, 1)], a.reps)
    t_conv = med(
        lambda: [ttnn.from_torch(t, dtype=dt, layout=lay) for hh in hosts for t, dt, lay in hh.values()],
        max(a.reps // 4, 10),
    )
    print(
        f"QSA step inputs per owner layer (B = {B}, {h} users x 2 rows per pair, 2 pairs): {len(names)} tensors, {nbytes / 1e3:.0f} KB per pair"
    )
    print(
        f"  host_lanes x 2 pairs {t_tables:.0f} us, from_torch of {2 * len(names)} tensors {t_conv:.0f} us; x 2 owners (main layers share one set, the MTP layer owns one): x2"
    )
    big = sorted(((t.numel() * t.element_size(), k) for k, (t, _, _) in hosts[0].items()), reverse=True)[:4]
    print("  largest tensors:", [(k, f"{b / 1e3:.0f} KB") for b, k in big])

    ring = PleLaneRing.__new__(PleLaneRing)
    oh = lambda: [ring._onehot([int(p) + k for p in pos]) for k in range(10)]  # noqa: E731
    ring.SLOTS = 9
    t_oh = med(oh, a.reps)
    masks = oh()
    t_mconv = med(
        lambda: [
            ttnn.from_torch(m.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for m in masks
        ],
        a.reps,
    )
    print(
        f"one-hot masks: 6 PLE taps + 2 PLE writes + 2 accept: build {t_oh:.0f} us, from_torch (tile bf16 [9,1,32,1]) x10 {t_mconv:.0f} us"
    )
    st = torch.zeros(32, 2048, dtype=torch.int16)
    t_ple = med(lambda: ttnn.from_torch(st.view(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), a.reps)
    print(
        f"PLE staging rows x2 per round: from_torch [32, 2048] bf16 {t_ple:.0f} us each (the n-gram table lookup + gather is ptable-bound: ple_mode mmap)"
    )


if __name__ == "__main__":
    main()
