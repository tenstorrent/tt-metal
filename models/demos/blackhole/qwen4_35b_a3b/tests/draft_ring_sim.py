# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: the ``draft_ring`` op on the ttsim simulator (or a chip) against ``reference_ring_write`` (== ``ring.HostRing.write``). NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_ring -t 1200 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/draft_ring_sim.py

Cases: layout 2 = a prefill chunk (32 consecutive rows of one lane, 8 start positions incl. tile crossings / wraparound / p >> RS); L = 3 layers in one program with V read in place from a wider tile row (offset 2); both row layouts; positions all over the ring incl. tile-boundary crossings (s0 % 32 in 25..31) and the wraparound (s0 + 7 >= RS), p far beyond RS (the 1M-context case), lanes at different
positions; two consecutive writes into the same ring (the second must keep the first's untouched slots). The mutant (every row at slot p) must differ. One SUMMARY line."""

import argparse
import sys
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import DraftRingWrite, reference_ring_write

ap = argparse.ArgumentParser()
ap.add_argument(
    "--rows", type=int, default=8, help="D-759: block rows per lane R (8 = B 4, 4 = B 8, 2 = B 16: B = 32 / R lanes)"
)
ap.add_argument(
    "--mutant",
    default="",
    help="'rows8' = the kernel built for 8-row lanes whatever --rows says (must FAIL for --rows < 8)",
)
ap.add_argument("--tiles", type=int, default=1, help="D-796: 32-row tiles of the rows tensors (2 = 64 rows, B 8 x R 8)")
A = ap.parse_args()
R = A.rows
if A.mutant == "rows8":
    DraftRingWrite.kernel_rows = 8
NT = A.tiles
RN = 32 * NT
B, RS, HD = RN // R, 160, 128
t0 = time.time()
dev = open_dev()
rng = np.random.default_rng(3)


def up(x, dt=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(x, dtype=dt, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def bf(a):
    return torch.from_numpy(a).to(torch.bfloat16)


cases = [
    [0, 8, 16, 24],  # aligned, no crossing
    [25, 30, 31, 3],  # crossings inside a tile pair
    [RS - 4, RS - 8, RS - 1, RS - 9],  # wraparound (slot RS - 4 + j wraps at j = 4); RS - 9 + 7 = RS - 2 stays
    [1_000_003, 524_287, 4 * RS + 29, 7 * RS - 5],  # p >> RS
    [RS, 2 * RS + 31, 31, 32],
]
cases = [[c[i % 4] + 11 * (i // 4) for i in range(B)] for c in cases]  # B lanes (B = 4: unchanged)
bad, total, mut_differs = [], 0, 0
for layout in (0, 1):
    ring_k_t = up(torch.zeros(B, 1, RS, HD))
    ring_v_t = up(torch.zeros(B, 1, RS, HD))
    pos_t = ttnn.from_torch(
        torch.zeros(1, 1, 1, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    op = DraftRingWrite(dev, B, RS, HD, ring_k_t, ring_v_t, pos_t, row_layout=layout, lane_rows=R, rows_tiles=NT)
    ref_k = np.zeros((B, RS, HD), np.float32)
    ref_v = np.zeros((B, RS, HD), np.float32)
    for ci, p in enumerate(cases):
        rk, rv = rng.standard_normal((RN, HD)).astype(np.float32), rng.standard_normal((RN, HD)).astype(np.float32)
        rk, rv = bf(rk).float().numpy(), bf(rv).float().numpy()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.tensor(p + [0] * (16 - B), dtype=torch.int32).reshape(1, 1, 1, 16),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            pos_t,
        )
        op.write(up(bf(rk).reshape(1, 1, RN, HD)), up(bf(rv).reshape(1, 1, RN, HD)))
        ref_k, ref_v = reference_ring_write(ref_k, rk, p, layout, R), reference_ring_write(ref_v, rv, p, layout, R)
        got_k = ttnn.to_torch(ring_k_t).float().numpy().reshape(B, RS, HD)
        got_v = ttnn.to_torch(ring_v_t).float().numpy().reshape(B, RS, HD)
        total += 1
        if not (np.array_equal(got_k, ref_k) and np.array_equal(got_v, ref_v)):
            bad.append((layout, ci, p))
# L layers in ONE program, K from one tensor and V from a wider one (the matmul output layout [L, 1, 32, 2 hd] = k | v per layer, and a tile-column offset inside a row of 6 tiles)
L = 3
for layout, cores in (
    (0, None),
    (1, None),
    (0, 7),
    (1, 5),
):  # cores < units: several units per core (the real D5 has 160 units on a 130-core grid)
    rk_t = [up(torch.zeros(B, 1, RS, HD)) for _ in range(L)]
    rv_t = [up(torch.zeros(B, 1, RS, HD)) for _ in range(L)]
    pos_t = ttnn.from_torch(
        torch.zeros(1, 1, 1, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    op = DraftRingWrite(dev, B, RS, HD, rk_t, rv_t, pos_t, row_layout=layout, cores=cores, lane_rows=R, rows_tiles=NT)
    ref_k = [np.zeros((B, RS, HD), np.float32) for _ in range(L)]
    ref_v = [np.zeros((B, RS, HD), np.float32) for _ in range(L)]
    for ci, p in enumerate(cases[:4]):
        kk = bf(rng.standard_normal((L, RN, HD)).astype(np.float32)).float().numpy()
        vv = bf(rng.standard_normal((L, RN, HD)).astype(np.float32)).float().numpy()
        junk = (
            bf(rng.standard_normal((L, RN, 2 * HD)).astype(np.float32)).float().numpy()
        )  # 2 tiles of other data on each side of V
        wide = np.concatenate(
            [junk[..., :64], vv, junk[..., 64:]], -1
        )  # [L, 32, 64 + 128 + 64 + ... ] -> V at tile column 2
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.tensor(p + [0] * (16 - B), dtype=torch.int32).reshape(1, 1, 1, 16),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            pos_t,
        )
        op.write(up(bf(kk).reshape(L, 1, RN, HD)), up(bf(wide).reshape(L, 1, RN, wide.shape[-1])), 0, 2)
        total += L
        for l in range(L):
            ref_k[l], ref_v[l] = reference_ring_write(ref_k[l], kk[l], p, layout, R), reference_ring_write(
                ref_v[l], vv[l], p, layout, R
            )
            got_k = ttnn.to_torch(rk_t[l]).float().numpy().reshape(B, RS, HD)
            got_v = ttnn.to_torch(rv_t[l]).float().numpy().reshape(B, RS, HD)
            if not (np.array_equal(got_k, ref_k[l]) and np.array_equal(got_v, ref_v[l])):
                bad.append(("multi", layout, cores, ci, l))
# layout 2 (a prefill chunk): 32 consecutive rows of ONE lane, L = 2 layers, several units per core too
L = 2
for lane, cores in ((1, None), (3, 5)):
    rk_t = [up(torch.zeros(B, 1, RS, HD)) for _ in range(L)]
    rv_t = [up(torch.zeros(B, 1, RS, HD)) for _ in range(L)]
    pos_t = ttnn.from_torch(
        torch.zeros(1, 1, 1, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    op = DraftRingWrite(dev, B, RS, HD, rk_t, rv_t, pos_t, row_layout=2, cores=cores, lane=lane, lane_rows=R)
    ref_k = [np.zeros((B, RS, HD), np.float32) for _ in range(L)]
    ref_v = [np.zeros((B, RS, HD), np.float32) for _ in range(L)]
    for ci, p0 in enumerate([0, 17, 32, 47, RS - 5, RS + 3, 2 * RS - 32, 1_000_003]):
        kk = bf(rng.standard_normal((L, 32, HD)).astype(np.float32)).float().numpy()
        vv = bf(rng.standard_normal((L, 32, HD)).astype(np.float32)).float().numpy()
        words = [0] * 16
        words[lane] = p0
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 16),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            pos_t,
        )
        op.write(up(bf(kk).reshape(L, 1, 32, HD)), up(bf(vv).reshape(L, 1, 32, HD)))
        total += L
        for l in range(L):
            ref_k[l], ref_v[l] = reference_ring_write(ref_k[l], kk[l], (lane, p0), 2), reference_ring_write(
                ref_v[l], vv[l], (lane, p0), 2
            )
            if not (
                np.array_equal(ttnn.to_torch(rk_t[l]).float().numpy().reshape(B, RS, HD), ref_k[l])
                and np.array_equal(ttnn.to_torch(rv_t[l]).float().numpy().reshape(B, RS, HD), ref_v[l])
            ):
                bad.append(("chunk", lane, ci, p0, l))
# layout 2 SLAB (D-797): 32 * NG consecutive rows of ONE lane in ONE program (straddling tile pairs, the ring wrap and
# p >> RS; NG = 2 and NG = RS / 32 = the whole ring in one slab)
L = 2
for NG in (2, RS // 32):
    for lane, cores in ((2, None), (0, 7)):  # cores < units: several units per core
        rk_t = [up(torch.zeros(B, 1, RS, HD)) for _ in range(L)]
        rv_t = [up(torch.zeros(B, 1, RS, HD)) for _ in range(L)]
        pos_t = ttnn.from_torch(
            torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        op = DraftRingWrite(
            dev, B, RS, HD, rk_t, rv_t, pos_t, row_layout=2, cores=cores, lane=lane, lane_rows=R, rows_tiles=NG
        )
        ref_k = [np.zeros((B, RS, HD), np.float32) for _ in range(L)]
        ref_v = [np.zeros((B, RS, HD), np.float32) for _ in range(L)]
        for ci, p0 in enumerate([0, 17, RS - 33, 2 * RS + 7, 1_000_001, RS - 32 * NG + 1]):
            kk = bf(rng.standard_normal((L, 32 * NG, HD)).astype(np.float32)).float().numpy()
            vv = bf(rng.standard_normal((L, 32 * NG, HD)).astype(np.float32)).float().numpy()
            words = [0] * 16
            words[lane] = p0
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 16),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                ),
                pos_t,
            )
            op.write(up(bf(kk).reshape(L, 1, 32 * NG, HD)), up(bf(vv).reshape(L, 1, 32 * NG, HD)))
            total += L
            for l in range(L):
                ref_k[l], ref_v[l] = reference_ring_write(ref_k[l], kk[l], (lane, p0), 2), reference_ring_write(
                    ref_v[l], vv[l], (lane, p0), 2
                )
                if not (
                    np.array_equal(ttnn.to_torch(rk_t[l]).float().numpy().reshape(B, RS, HD), ref_k[l])
                    and np.array_equal(ttnn.to_torch(rv_t[l]).float().numpy().reshape(B, RS, HD), ref_v[l])
                ):
                    bad.append(("slab", NG, lane, ci, p0, l))
# the mutant must differ from the reference on the same data
ring_k_t, ring_v_t = up(torch.zeros(B, 1, RS, HD)), up(torch.zeros(B, 1, RS, HD))
op = DraftRingWrite(dev, B, RS, HD, ring_k_t, ring_v_t, pos_t, row_layout=0, mutant=1, lane_rows=R, rows_tiles=NT)
p = cases[1]
ttnn.copy_host_to_device_tensor(
    ttnn.from_torch(
        torch.tensor(p + [0] * (16 - B), dtype=torch.int32).reshape(1, 1, 1, 16),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    ),
    pos_t,
)
rk = bf(rng.standard_normal((RN, HD)).astype(np.float32))
op.write(up(rk.reshape(1, 1, RN, HD)), up(rk.reshape(1, 1, RN, HD)))
ref = reference_ring_write(np.zeros((B, RS, HD), np.float32), rk.float().numpy(), p, 0, R)
mut_differs = int(not np.array_equal(ttnn.to_torch(ring_k_t).float().numpy().reshape(B, RS, HD), ref))
close_dev(dev)
ok = not bad and mut_differs == 1
print(
    f"SUMMARY sim=1 draft_ring rows={R} cases={total} mismatches={len(bad)} {bad[:3]} mutant_differs={mut_differs} {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(0 if ok else 1)
