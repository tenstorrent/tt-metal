# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP1 plumbing smoke (b2-gdn): the Python-only / stock-op parts of the serial 2-row design on ONE chip, NO new kernel:
double-slot state allocation + readback, ``sel`` xor / and (uint32 row-major, in place), the ring fix-up ``where`` chain with a per-lane
column mask, and the same ops inside a trace (replayed twice: in-place ops must flip twice).  Writes one JSON line per check.

  chips.sh run b2-gdn -- python models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/wp1_plumbing_smoke.py --label wp1_plumb
"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step2 as g2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=32)
args = ap.parse_args()
ROWS = args.rows
OUT = f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def check(name, fn):
    try:
        rec(ev="check", name=name, ok=bool(fn()))
    except Exception as e:  # a failing stock op is a finding, not a crash
        rec(ev="check", name=name, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
DRAM = ttnn.DRAM_MEMORY_CONFIG
torch.manual_seed(0)


def to_dev(x, dtype, layout):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, memory_config=DRAM, mesh_mapper=rep)


# 1. double-slot state: slot 0 = input, slot 1 = zeros; slots are lane-major pages (head, slot, lane)
state_host = torch.randn(ROWS, g2.HEADS, g2.HEAD_DIM, g2.HEAD_DIM)
state = g2.alloc_state2(mesh, ROWS, state_host)
both = g2.read_state2(state, ROWS)
check("state2_slot0_roundtrip", lambda: torch.equal(both[0], state_host))
check("state2_slot1_zero", lambda: not both[1].any())
g2.write_state2(state, ROWS, state_host.flip(0))
check("state2_write_in_place", lambda: torch.equal(g2.read_state2(state, ROWS)[0], state_host.flip(0)))

# 2. sel: xor with the accept flags, and with the keep mask (lane reassignment), in place
sel_host = torch.randint(0, 2, (ROWS,))
accept = torch.randint(0, 2, (ROWS,))
sel = g2.alloc_sel(mesh, values=sel_host)
acc = g2.alloc_sel(mesh, values=accept)
check(
    "sel_xor",
    lambda: (
        g2.commit_sel(sel, acc),
        torch.equal(ttnn.to_torch(sel).reshape(-1)[:ROWS].int(), (sel_host ^ accept).int()),
    )[1],
)
keep = torch.ones(ROWS, dtype=torch.int32)
keep[3] = 0
keep_dev = g2.alloc_sel(mesh, values=keep)
want = (sel_host ^ accept) & keep
check(
    "sel_and",
    lambda: (g2.reset_sel(sel, keep_dev), torch.equal(ttnn.to_torch(sel).reshape(-1)[:ROWS].int(), want.int()))[1],
)

# 3. ring fix-up: canonical [R0, R1, R2], staged A / B, per-lane column mask (bf16, 1.0 = accepted)
ring_host = [torch.randn(1, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(3)]
sa_host, sb_host = (torch.randn(1, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(2))
mask_host = accept.reshape(1, 1, ROWS, 1).bfloat16()
ring = [to_dev(r, ttnn.bfloat16, ttnn.TILE_LAYOUT) for r in ring_host]
sa, sb = (to_dev(x, ttnn.bfloat16, ttnn.TILE_LAYOUT) for x in (sa_host, sb_host))
mask = to_dev(mask_host, ttnn.bfloat16, ttnn.TILE_LAYOUT)
w = mask_host.bool()
want_ring = [
    torch.where(w, ring_host[2], ring_host[1]),
    torch.where(w, sa_host, ring_host[2]),
    torch.where(w, sb_host, sa_host),
]
check(
    "ring_commit_where_exact",
    lambda: (
        g2.ring_commit(ring, sa, sb, mask),
        all(torch.equal(ttnn.to_torch(r), x) for r, x in zip(ring, want_ring)),
    )[1],
)

# 3b. ONE accept tensor feeds both the ring mask (device-built column) and sel: accept_mask / commit_step
for rws in sorted({ROWS, 4}):
    acc3 = g2.alloc_sel(mesh, values=accept)
    check(
        f"accept_mask_{rws}",
        lambda: torch.equal(ttnn.to_torch(g2.accept_mask(acc3, rws)).reshape(-1)[:rws].float(), accept[:rws].float()),
    )
sel3 = g2.alloc_sel(mesh, values=sel_host)
ring3 = [to_dev(r, ttnn.bfloat16, ttnn.TILE_LAYOUT) for r in ring_host]
acc3 = g2.alloc_sel(mesh, values=accept)


def commit_exact():
    g2.commit_step(sel3, ring3, sa, sb, acc3, ROWS)
    sel_ok = torch.equal(ttnn.to_torch(sel3).reshape(-1)[:ROWS].int(), (sel_host ^ accept).int())
    return sel_ok and all(torch.equal(ttnn.to_torch(r), x) for r, x in zip(ring3, want_ring))


check("commit_step_exact", commit_exact)


def commit_normalises():
    """audit 2 C-B: an accept word of 2 (non-zero, low bit clear) must act as 1 in BOTH the sel flip and the ring mask (never run before)."""
    sel4 = g2.alloc_sel(mesh, values=sel_host)
    ring4 = [to_dev(r, ttnn.bfloat16, ttnn.TILE_LAYOUT) for r in ring_host]
    g2.commit_step(sel4, ring4, sa, sb, g2.alloc_sel(mesh, values=accept * 2), ROWS)
    sel_ok = torch.equal(ttnn.to_torch(sel4).reshape(-1)[:ROWS].int(), (sel_host ^ accept).int())
    return sel_ok and all(torch.equal(ttnn.to_torch(r), x) for r, x in zip(ring4, want_ring))


check("commit_step_normalises_accept", commit_normalises)

# 4. the same ops in a trace, replayed twice (xor twice = identity on sel; the ring advances twice)
sel2 = g2.alloc_sel(mesh, values=sel_host)
acc2 = g2.alloc_sel(mesh, values=accept)
ring2 = [to_dev(r, ttnn.bfloat16, ttnn.TILE_LAYOUT) for r in ring_host]


def traced():
    g2.commit_sel(sel2, acc2)
    g2.ring_commit(ring2, sa, sb, mask)


traced()  # compile
ttnn.synchronize_device(mesh)
sel2_after_compile = ttnn.to_torch(sel2).reshape(-1)[:ROWS].int()
tid = ttnn.begin_trace_capture(mesh, cq_id=0)
traced()
ttnn.end_trace_capture(mesh, tid, cq_id=0)
ttnn.synchronize_device(mesh)  # capture does not execute
check(
    "trace_capture_does_not_run", lambda: torch.equal(ttnn.to_torch(sel2).reshape(-1)[:ROWS].int(), sel2_after_compile)
)
ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
check(
    "trace_replay_1_flips_sel",
    lambda: torch.equal(ttnn.to_torch(sel2).reshape(-1)[:ROWS].int(), (sel2_after_compile ^ accept).int()),
)
ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
check(
    "trace_replay_2_flips_back", lambda: torch.equal(ttnn.to_torch(sel2).reshape(-1)[:ROWS].int(), sel2_after_compile)
)
ttnn.release_trace(mesh, tid)
ttnn.close_mesh_device(mesh)
rec(ev="done")
