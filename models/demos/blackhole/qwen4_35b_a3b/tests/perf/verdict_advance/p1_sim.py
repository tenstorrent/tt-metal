# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``verdict_advance`` P1 on the ttsim SIMULATOR (ONE chip, functional, no timing): byte-exact against the golden model, then the audit mutants must be CAUGHT.

  nice -n 19 taskset -c 4-7,12-15 /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run va_p1 -t 1200 -- python models/demos/blackhole/qwen4_35b_a3b/tests/perf/verdict_advance/p1_sim.py [--trials N] [--mutants 1,2,3,4,8,11]

For B = 4 / 8 / 16 and random + directed cases (all accept / none / alternating, positions covering every (pos + 1) % 9, pos = 0, y0 == d_in == 0, ids up to 248319, the overflow word at pos' > context - 2):
fill every output buffer with garbage first (ids4 4 rows, the commit table words 0..271, the PLE mask twin [9,1,32,32] incl. its padding columns), seed pos_dev, run P1, read everything back and compare
BIT-EXACT with ``verdict_advance.p1_golden`` (the host's formulas): ids4, pos_dev, table words 0..15 (and 16.. untouched), the mask twin.  The rows the program only reads (token_row, draft_row) must be unchanged.
One JSON line per check; the last line is ``SUMMARY``.  Exit 0 = every shipped-kernel check exact and every requested mutant caught.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import verdict_advance as va  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=12)
ap.add_argument("--mutants", default="1,2,3,4,8,11")
ap.add_argument("--rows", type=int, nargs="+", default=[4, 8, 16])
ap.add_argument("--context", type=int, default=8192)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--layers", type=int, default=30)
args = ap.parse_args()
MUTANTS = [int(m) for m in args.mutants.split(",") if m]
VOCAB = 248320
TABLE_WORDS = 32 + 8 * args.layers


def rec(**k):
    print(json.dumps(k), flush=True)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rep = ttnn.ReplicateTensorToMesh(mesh)
DRAM = ttnn.DRAM_MEMORY_CONFIG
rng = np.random.default_rng(args.seed)


def up(t, dtype, layout):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=DRAM, mesh_mapper=rep)


def put(host_t, dev):
    ttnn.copy_host_to_device_tensor(host_t, dev)


def read(t, shape=None):
    a = ttnn.to_torch(t)
    return a if shape is None else a.reshape(shape)


token_row = up(torch.zeros(1, 1, 1, 32), ttnn.float32, ttnn.TILE_LAYOUT)
draft_row = up(torch.zeros(1, 1, 1, 32), ttnn.float32, ttnn.TILE_LAYOUT)
ids4 = up(torch.zeros(4, 32, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
table = up(torch.zeros(1, 1, 1, TABLE_WORDS, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
mask_twin = up(
    torch.zeros(9, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT
)  # the physical tiles of a [9,1,32,1] mask, padding columns visible


def u32(a):
    """int64 values -> the int32 bit pattern of the same uint32 (what ``ttnn.from_torch(.., dtype=uint32)`` takes)."""
    return torch.from_numpy((np.asarray(a, dtype=np.int64) & 0xFFFFFFFF).astype(np.uint32).view(np.int32))


def cases(B, n):
    """(tok [32] f32, drf [32] f32, ids_row [32] u32, pos [B], tag) -- random + directed."""
    out = []

    def mk(accmask, pos, tag, y_hi=VOCAB, junk=True):
        d_in = rng.integers(0, y_hi, B)
        y0 = np.where(accmask, d_in, (d_in + 1 + rng.integers(0, y_hi - 1, B)) % y_hi)
        y1 = rng.integers(0, y_hi, B)
        d0, d1 = rng.integers(0, y_hi, B), rng.integers(0, y_hi, B)
        x = rng.integers(0, y_hi, B)
        tok = np.zeros(32, dtype=np.float32)
        tok[:B], tok[B : 2 * B] = y0, y1
        drf = np.zeros(32, dtype=np.float32)
        drf[:B], drf[B : 2 * B] = d0, d1
        if junk:  # lanes >= 2B hold finite junk (the real rows do too)
            tok[2 * B :], drf[2 * B :] = rng.integers(0, 1000, 32 - 2 * B), rng.integers(0, 1000, 32 - 2 * B)
        ids = va.host_ids_row(x, d_in, B)
        out.append((tok, drf, ids, np.asarray(pos, dtype=np.int64), tag))

    for i in range(n):
        mk(rng.random(B) < 0.5, rng.integers(0, args.context - 2, B), f"rand{i}")
    mk(np.ones(B, bool), np.arange(B) * 9 + 8, "all_accept_slot8")
    mk(np.zeros(B, bool), np.arange(B) * 5, "none")
    mk(np.arange(B) % 2 == 0, np.arange(B) + 9 * 7, "alternating")
    mk(np.ones(B, bool), np.zeros(B, dtype=np.int64), "pos0_all_accept")
    mk(
        np.ones(B, bool), np.full(B, args.context - 3), "last_legal_accept"
    )  # pos' = context - 2 + ... = context - 1 > max_pos for an accept -> overflow word
    mk(
        np.zeros(B, bool), np.full(B, args.context - 3), "last_legal_reject"
    )  # pos' = context - 2 = max_pos: no overflow
    # ids at the vocabulary edge and the zero id (y0 == d_in == 0)
    tok = np.zeros(32, dtype=np.float32)
    drf = np.zeros(32, dtype=np.float32)
    tok[B : 2 * B] = VOCAB - 1
    drf[:B], drf[B : 2 * B] = VOCAB - 1, 0
    out.append((tok, drf, va.host_ids_row(np.full(B, VOCAB - 1), np.zeros(B), B), np.arange(B) + 100, "ids_edge_zero"))
    return out


def run_case(p1, B, case):
    tok, drf, ids_row, pos, tag = case
    put(
        ttnn.from_torch(torch.from_numpy(tok).reshape(1, 1, 1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
        token_row,
    )
    put(
        ttnn.from_torch(torch.from_numpy(drf).reshape(1, 1, 1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
        draft_row,
    )
    garbage_ids = rng.integers(0, 2**31, (4, 32))
    # the ids this round was fed: lanes B..2B-1 of row 0 are what P1 reads; put them in row 0 (all 4 rows hold them in the model; garbage in rows 1..3 shows they are not read)
    cur = u32(garbage_ids).reshape(4, 32).clone()
    cur[0] = u32(ids_row)
    put(ttnn.from_torch(cur, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), ids4)
    garbage_tab = rng.integers(0, 2**31, TABLE_WORDS)
    put(
        ttnn.from_torch(
            u32(garbage_tab).reshape(1, 1, 1, TABLE_WORDS), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        ),
        table,
    )
    garbage_mask = (torch.rand(9, 1, 32, 32) + 0.5).bfloat16()
    put(ttnn.from_torch(garbage_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), mask_twin)
    host_pos = np.zeros(32, dtype=np.int64)
    host_pos[:B] = pos
    put(
        ttnn.from_torch(u32(host_pos).reshape(1, 1, 1, 32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), p1.pos_dev
    )
    p1.run()
    g = va.p1_golden(tok, drf, ids_row, host_pos, B, B, p1.max_pos)
    bad = []
    got_ids = (read(ids4).reshape(4, 32).to(torch.int64) & 0xFFFFFFFF).numpy()
    # row 0 holds the NEW ids4 (it replaced the fed ids)
    if not np.array_equal(got_ids, g["ids4"].astype(np.int64)):
        bad.append("ids4")
    got_pos = (read(p1.pos_dev).reshape(32).to(torch.int64) & 0xFFFFFFFF).numpy()
    if not np.array_equal(got_pos, g["pos"].astype(np.int64)):
        bad.append("pos_dev")
    got_tab = (read(table).reshape(TABLE_WORDS).to(torch.int64) & 0xFFFFFFFF).numpy()
    if not np.array_equal(got_tab[:16], g["flags"].astype(np.int64)):
        bad.append("flags")
    if not np.array_equal(got_tab[16:], (garbage_tab & 0xFFFFFFFF)[16:]):
        bad.append("table_tail_touched")
    want_mask = va.mask_tiles(g["slot1"])
    got_mask = read(mask_twin).reshape(9, 32, 32)
    if not torch.equal(got_mask.view(torch.int16), want_mask.view(torch.int16)):
        bad.append("mask1")
    if not np.array_equal(read(token_row).reshape(32).numpy(), tok) or not np.array_equal(
        read(draft_row).reshape(32).numpy(), drf
    ):
        bad.append("inputs_modified")
    return bad, g


t0 = time.time()
rec(ev="open", args=vars(args), l1_bytes=va.l1_bytes())
exact_fail = 0
total = 0
for B in args.rows:
    p1 = va.AdvanceP1(mesh, B, B, args.context, token_row, draft_row, ids4, table, mask_twin)
    for case in cases(B, args.trials):
        bad, g = run_case(p1, B, case)
        total += 1
        exact_fail += bool(bad)
        rec(ev="check", B=B, tag=case[4], accepted=int(g["acc"].sum()), overflow=int(g["pos"][31]), bad=bad)
    if MUTANTS and B == args.rows[0]:
        pass
for m in MUTANTS:
    caught, n = 0, 0
    for B in args.rows[:1] + args.rows[-1:]:
        pm = va.AdvanceP1(mesh, B, B, args.context, token_row, draft_row, ids4, table, mask_twin, mutant=m)
        for case in cases(B, 4):
            bad, _ = run_case(pm, B, case)
            n += 1
            caught += bool(bad)
    rec(ev="mutant", m=m, caught=bool(caught), mismatching_cases=caught, cases=n)
    if not caught:
        exact_fail += 1000
rec(
    ev="SUMMARY",
    sim=1,
    checks=total,
    exact_fail=exact_fail % 1000,
    mutants_surviving=exact_fail // 1000,
    secs=round(time.time() - t0, 1),
)
ttnn.close_mesh_device(mesh)
sys.exit(0 if exact_fail == 0 else 1)
