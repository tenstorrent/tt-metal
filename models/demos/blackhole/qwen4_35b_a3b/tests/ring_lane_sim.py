# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: the ``ring_lane`` op (snapshot / restore of one lane of the draft rings to / from a record tensor) on the ttsim simulator (or a chip), bit-exact against the host model. NOT a pytest:

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_lane -t 1200 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/ring_lane_sim.py [--rs 2080]

L = 5 layers (10 rings), B = 4 lanes: snapshot lane 2 -> record == the lane's pages; restore into lane 0 of a DIFFERENT set of rings leaves lanes 1..3 untouched; one core per unit and several units per core
(``cores`` below the unit count); round trip equal. One SUMMARY line."""

import argparse
import sys
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.ring_lane import RingLaneCopy, alloc_record, reference_snapshot

ap = argparse.ArgumentParser()
ap.add_argument("--rs", type=int, default=160)
a = ap.parse_args()
B, RS, HD, L = 4, a.rs, 128, 5
t0 = time.time()
dev = open_dev()
rng = np.random.default_rng(9)
up = lambda x: ttnn.from_torch(
    torch.from_numpy(x).to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
rd = lambda t: ttnn.to_torch(t).float().numpy().reshape(B, RS, HD)
mk = lambda: [
    torch.from_numpy(rng.standard_normal((B, 1, RS, HD)).astype(np.float32)).to(torch.bfloat16).float().numpy()
    for _ in range(2 * L)
]
bad, n = [], 0
for cores in (None, 7):
    src_np, dst_np = mk(), mk()
    src, dst = [up(x) for x in src_np], [up(x) for x in dst_np]
    rec = alloc_record(dev, 2 * L, RS, HD)
    RingLaneCopy(dev, src, 2, 0, cores=cores).run(rec)
    got = ttnn.to_torch(rec).float().numpy().reshape(2 * L, RS, HD)
    n += 1
    if not np.array_equal(got, reference_snapshot([x.reshape(B, RS, HD) for x in src_np], 2)):
        bad.append(("snapshot", cores))
    RingLaneCopy(dev, dst, 0, 1, cores=cores).run(rec)  # restore into lane 0 of the other rings
    n += 1
    for i in range(2 * L):
        want = dst_np[i].reshape(B, RS, HD).copy()
        want[0] = src_np[i].reshape(B, RS, HD)[2]
        if not np.array_equal(rd(dst[i]), want):
            bad.append(("restore", cores, i))
            break
close_dev(dev)
print(
    f"SUMMARY sim=1 ring_lane RS={RS} cases={n} mismatches={len(bad)} {bad[:3]} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(1 if bad else 0)
