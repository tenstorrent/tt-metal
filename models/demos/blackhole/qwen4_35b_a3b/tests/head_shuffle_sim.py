# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: the ``head_shuffle`` op (split / merge) on the ttsim simulator (or a chip) against its host models, bit-exact. NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_shuf -t 1200 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/head_shuffle_sim.py

Cases: (B, nh) = (4, 4) [tp 4], (4, 16) [tp 1], (2, 4); split from a wider tensor at a tile-column offset (q | k | v of one matmul); merge; merge(split(x)) == x on the used rows. One SUMMARY line."""

import argparse
import sys
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.head_shuffle import HeadShuffle, reference_merge, reference_split

ap = argparse.ArgumentParser()
ap.add_argument(
    "--rows", type=int, default=8, help="D-759: block rows per lane R (8 = B 4, 4 = B 8, 2 = B 16: B = 32 / R lanes)"
)
ap.add_argument("--tiles", type=int, default=1, help="D-796: 32-row tiles of the projections (2 = 64 rows: B 8 x R 8)")
ap.add_argument(
    "--mutant", default="", help="'rows8' = the op built with rows 8 whatever --rows says (must FAIL for --rows < 8)"
)
a = ap.parse_args()
R, BF = a.rows, 32 * a.tiles // a.rows
t0 = time.time()
dev = open_dev()
rng = np.random.default_rng(11)
up = lambda x: ttnn.from_torch(
    torch.from_numpy(x).to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
bad, n = [], 0
for B, nh, hd, off_tiles, W, cores in (
    (BF, 4, 128, 0, 768, None),
    (BF, 4, 128, 4, 1024, None),
    (BF, 16, 128, 0, 2304, None),
    (BF // 2, 4, 128, 0, 768, None),
    (BF, 4, 128, 4, 1024, 3),
    (BF, 16, 128, 0, 2304, 5),
    (BF, 6, 128, 0, 1024, None),  # a head count that fills no whole attention tile row
):
    op = HeadShuffle(dev, B, nh, hd, cores=cores, rows=R)
    if a.mutant == "rows8":
        op.kernel_rows = 8  # the kernel built for 8-row lanes: must fail for R < 8
    NR = 32 * op.NT
    x = torch.from_numpy(rng.standard_normal((NR, W)).astype(np.float32)).to(torch.bfloat16).float().numpy()
    if B < BF:
        x[B * R :] = 0
    got = ttnn.to_torch(op.split(up(x.reshape(1, 1, NR, W)), off_tiles)).float().numpy().reshape(B, nh * R, hd)
    ref = reference_split(x, B, nh, hd, off_tiles * 32, rows=R)
    n += 1
    if not np.array_equal(got, ref):
        bad.append(("split", B, nh, off_tiles))
    am = torch.from_numpy(rng.standard_normal((B, nh * R, hd)).astype(np.float32)).to(torch.bfloat16).float().numpy()
    got = ttnn.to_torch(op.merge(up(am.reshape(B, 1, nh * R, hd)))).float().numpy().reshape(NR, nh * hd)
    n += 1
    if not np.array_equal(got, reference_merge(am, B, nh, hd, rows=R)):
        bad.append(("merge", B, nh))
    rt = ttnn.to_torch(op.merge(op.split(up(x.reshape(1, 1, NR, W)), off_tiles))).float().numpy().reshape(NR, nh * hd)
    n += 1
    if not np.array_equal(rt, x[:, off_tiles * 32 : off_tiles * 32 + nh * hd]):
        bad.append(("roundtrip", B, nh))
close_dev(dev)
print(
    f"SUMMARY sim=1 head_shuffle rows={R} mutant={a.mutant or '-'} cases={n} mismatches={len(bad)} {bad[:4]} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(1 if bad else 0)
