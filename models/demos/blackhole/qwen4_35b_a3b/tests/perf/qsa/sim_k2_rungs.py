# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-D (D-713) K2 rungs (ttsim simulator or ONE chip: ``bin/sim.sh run kd-k2 -t 3000 -- python tests/perf/qsa/sim_k2_rungs.py [--cases u2r8_p0,...]``; kernels EXECUTE; NOT RUN yet).

K2 = ``index_tail4(ring_pos=True)``: ONE program for every lane of every user (one core pair per lane), the ring keeps 16 position-keyed snapshot groups per user (group = P & 15), a lane reads
the committed ring from group (P_first - 1) & 15, patches its user's earlier lanes' raw keys in order and then its own, writes group P & 15 and writes the compressed row only when P & 3 == 3.
Reference = the SEQUENTIAL single-row programs of the shipped chain (row program r = one ``index_tail4`` over the lanes of row r of every user, the ring updated in place: the ring after row program r
is the ring after sequential step r, valid for ANY number of rows because every row program is a plain rpu = 1 launch), BIT FOR BIT:
  1. the index query of every lane (a plain 1-row program with every lane as its own user),
  2. the snapshot group P & 15 of every lane == the reference ring after row program r (all users),
  3. every other group (also the committed one) bit-unchanged (the garbage the groups were filled with),
  4. the compressed rows of the block-completing lanes (P & 3 == 3) == the reference cache rows; every other cache row bit-unchanged (K2 writes no partial row; K0 does).
Cases: users x rows per user = 2x8, 4x4, 8x2, 3x5, 1x8, 2x6, 2x7 (<= 16 lanes) x phase 0 .. 3 (user u row r at position 100 + 8 u + (phase + u) % 4 + r: every residue mod 4 and every
completion lane position runs).  ``--mutant``: ``nocommit`` = the committed group is zeroed before the launch (the reader must then differ: DETECTED expected)."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import (  # noqa: E402  (host_inputs, up, u32t, bits, summary)
    sim_k1_rungs as r1,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

G = qsa_q4.RING_GROUPS
SHAPES = {
    "u2r8": (2, 8),
    "u4r4": (4, 4),
    "u8r2": (8, 2),
    "u3r5": (3, 5),
    "u1r8": (1, 8),
    "u2r6": (2, 6),
    "u2r7": (2, 7),
}
# case = (users, rows, phase, base position): ``_p<phase>`` base 100 (p0 mod 8 in 4 .. 7: the first block completion of a W = 8 round is at an ODD block b, the pair of completions rows
# (b, b + 1) = (odd, even) lie in different 64 B DRAM lines of the compressed-cache tile); ``_e<phase>`` base 96 (p0 mod 8 in 0 .. 3: b EVEN, rows (b, b + 1) are two adjacent 32 B chunks of the
# SAME 64 B line, written concurrently by two cores: the K-D F2 case; ttsim cannot show a DRAM write race, silicon can: run with ``--repeat 200``)
CASES = {f"{k}_p{p}": (u, r, p, 100) for k, (u, r) in SHAPES.items() for p in range(4)}
CASES.update({f"{k}_e{p}": (u, r, p, 96) for k, (u, r) in SHAPES.items() for p in range(4)})


def lane_positions(users, rpu, phase, base):
    """Position of every tile row: user u row r = tile row rpu * u + r at base + 8 u + (phase + u) % 4 + r; the other rows 7."""
    pos = torch.full((32,), 7, dtype=torch.int64)
    for u in range(users):
        for r in range(rpu):
            pos[rpu * u + r] = base + 8 * u + (phase + u) % 4 + r
    return pos


def build(mesh, h, ring, cache, nl):
    t = lambda x, lay=r1.TILE, dt=r1.BF: r1.up(mesh, x, dt, lay)  # noqa: E731
    pos = SimpleNamespace(
        kv_block_start=t(r1.u32t(h["pos"]).reshape(1, 1, 1, 32), r1.RM, r1.U32),
        kv_row_hit=t(torch.zeros(1, 32, 32, 1).bfloat16()),
    )
    args = (
        t(h["y"]),
        pos,
        t(h["g128"]),
        t(h["g128"]),
        t(h["cos"]),
        t(h["sin"]),
        t(h["bcos"]),
        t(h["bsin"]),
        t(ring),
        t(cache),
    )
    return args, args[8], args[9]


def reference(mesh, h, users, rpu):
    """(index query of every lane, [ring after row program r], final cache) of the sequential single-row programs."""
    kw = dict(heads=4, index_q_first=0, index_k_first=16)
    nl = users * rpu
    args, ring, cache = build(mesh, h, h["ring"], h["cache"], nl)
    snaps = []
    for row in range(rpu):
        qsa_q4.index_tail4(
            *args,
            lanes=[rpu * u + row for u in range(users)],
            user_of=list(range(users)),
            query=row == 0,
            rows_per_user=1,
            **kw,
        )
        snaps.append(ttnn.to_torch(ring).float())
    cache_f = ttnn.to_torch(cache).float()
    argsn, _, _ = build(mesh, h, torch.zeros(1, nl, 32, 128).bfloat16(), torch.zeros(nl, 1, 64, 128).bfloat16(), nl)
    iq = qsa_q4.index_tail4(*argsn, lanes=list(range(nl)), user_of=list(range(nl)), query=True, **kw)
    return ttnn.to_torch(iq).float(), snaps, cache_f


def run_case(mesh, name, mutant=None, seed=7, repeat=1):
    users, rpu, phase, base = CASES[name]
    nl = users * rpu
    h = r1.host_inputs(users, rpu, phase, seed)
    h["pos"] = P = lane_positions(users, rpu, phase, base)
    g = torch.Generator().manual_seed(seed + 1)
    garbage = torch.randn(1, users * G, 32, 128, generator=g).bfloat16()
    ring2 = garbage.clone()
    for u in range(users):  # the committed ring of user u sits in group (P_first - 1) & 15
        ring2[0, (((int(P[rpu * u]) - 1) % G) * users) + u] = h["ring"][0, u]
        if mutant == "nocommit":
            ring2[0, (((int(P[rpu * u]) - 1) % G) * users) + u] = 0
    iq_ref, snaps, cache_ref = reference(mesh, h, users, rpu)
    committed = {(((int(P[rpu * u]) - 1) % G) * users) + u for u in range(users)} if mutant != "nocommit" else set()
    written = {(int(P[rpu * u + r]) % G) * users + u: (u, r) for u in range(users) for r in range(rpu)}
    done = {(u, int(P[rpu * u + r]) // 4) for u in range(users) for r in range(rpu) if int(P[rpu * u + r]) % 4 == 3}
    bad = dict(iq=0, snapshot=0, untouched=0, cache_done=0, cache_untouched=0)
    for _ in range(repeat):  # every launch on FRESH buffers, each compared with the one sequential reference (a DRAM write race needs hundreds of launches on silicon)
        args, ring, cache = build(mesh, h, ring2, h["cache"], nl)
        iq = qsa_q4.index_tail4(
            *args,
            lanes=list(range(nl)),
            user_of=[k // rpu for k in range(nl)],
            query=True,
            ring_pos=True,
            heads=4,
            index_q_first=0,
            index_k_first=16,
        )
        iq_k2, ring_k2, cache_k2 = (ttnn.to_torch(x).float() for x in (iq, ring, cache))
        bad["iq"] += int((r1.bits(iq_k2) != r1.bits(iq_ref)).sum())
        for idx in range(users * G):
            if idx in written:
                u, r = written[idx]
                bad["snapshot"] += int((r1.bits(ring_k2[0, idx]) != r1.bits(snaps[r][0, u])).sum())
            else:  # untouched: the garbage, except the committed group of every user (the seeded ring, itself never written by K2)
                exp = h["ring"][0, idx % users].float() if idx in committed else garbage[0, idx].float()
                bad["untouched"] += int((r1.bits(ring_k2[0, idx]) != r1.bits(exp)).sum())
        for u in range(users):
            for row in range(64):
                ref = cache_ref[u, 0, row] if (u, row) in done else h["cache"][u, 0, row].float()
                bad["cache_done" if (u, row) in done else "cache_untouched"] += int(
                    (r1.bits(cache_k2[u, 0, row]) != r1.bits(ref)).sum()
                )
    equal = not any(bad.values())
    if mutant:
        return r1.summary(f"{name}_{mutant}", not equal, detected=int(not equal), mismatching=bad)
    edge = sorted({b for _, b in done})
    return r1.summary(f"{name}_k2", equal, bit_equal=int(equal), repeat=repeat, completion_blocks=edge, even_pair=int(any(b % 2 == 0 and (u, b + 1) in done for u, b in done)), mismatching=bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--mutant", default=None, choices=("nocommit",))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--repeat", type=int, default=1, help="K2 launches per case on fresh buffers (silicon: >= 200 for the even-block write race)")
    a = ap.parse_args()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        for name in a.cases.split(","):
            ok &= run_case(mesh, name, a.mutant, a.seed, a.repeat)
    finally:
        ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
