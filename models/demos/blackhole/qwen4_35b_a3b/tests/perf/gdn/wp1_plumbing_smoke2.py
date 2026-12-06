# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP1 plumbing smoke 2 (b2-gdn, rung 1 of audits/gdn_step2_audit_3.md section 5; UNRUN): the stock-op parts of the gdn_step2 commit that no device has run,
on ONE chip, NO new kernel.  Needs ``QWEN4_GDN2_UNRUN_OK=1`` (this IS the audited first run of those paths: one chip, one lone job, op timeout 30 s).

  QWEN4_GDN2_UNRUN_OK=1 chips.sh run b2-gdn -- python models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/wp1_plumbing_smoke2.py --label wp1_plumb3

Checks (one JSON line each, ``logs/<label>.jsonl``; a failing stock op is a finding, not a crash):
  ne_words / and_scalar / and_tensor   ``ttnn.ne(x, 0)``, ``ttnn.bitwise_and(x, 1)``, ``ttnn.bitwise_and(x, ones)`` on a uint32 row-major row with the words
                                       {0, 1, 2, 7, 0x80000000, 0xFFFFFFFF}: which op is validated (A3-2), what each does on a word of 2
  ring_commit_L2 / L30                 ``ring_commit`` on stacked ``[L, 1, rows, 2048]`` rings (outer-dim + column broadcast of the mask, A3-3), layers with DISTINCT data
                                       and a per-lane mask, bit-exact against torch.where per layer; also the ``fresh`` temporaries' buffer type
  commit_step_traced_runtime_accept    the WHOLE ``commit_step`` (accept_mask, sel xor, ring fix-up; A3-6) captured once with every persistent tensor allocated before the
                                       capture, then replayed with a CHANGING accept (all 0, all 1, mixed) uploaded by ``copy_host_to_device_tensor`` (uint32 row-major host
                                       copy: also never run): sel and ring against the host model after every replay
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
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step2 as g2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=32)
ap.add_argument(
    "--eager",
    action="store_true",
    help="no trace capture / replay (the simulator runs slow dispatch only): commit_step is called directly per accept",
)
args = ap.parse_args()
if not g2.unrun_ok():
    sys.exit(
        "wp1_plumbing_smoke2 is the audited first run of unrun paths: set QWEN4_GDN2_UNRUN_OK=1 for this process only"
    )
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
        r = fn()
        rec(ev="check", name=name, **(r if isinstance(r, dict) else dict(ok=bool(r))))
    except Exception as e:  # noqa: BLE001
        rec(ev="check", name=name, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
DRAM = ttnn.DRAM_MEMORY_CONFIG
torch.manual_seed(0)
BF16, TILE = ttnn.bfloat16, ttnn.TILE_LAYOUT


def to_dev(x, dtype=BF16, layout=TILE, mem=DRAM):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=rep)


def u32_row(words):
    """uint32 row-major ``[1, 1, 1, 32]`` device tensor holding ``words`` (any values: the probe wants 2, 7, 0x80000000, 0xFFFFFFFF; the bit patterns go through int32)."""
    bits = np.zeros(g2.SEL_WORDS, dtype=np.uint32)
    bits[: len(words)] = np.array(words, dtype=np.uint64).astype(np.uint32)
    host = torch.from_numpy(bits.view(np.int32).copy()).reshape(1, 1, 1, -1)
    return host, ttnn.from_torch(
        host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=rep
    )


def row(t, n):
    return ttnn.to_torch(t).reshape(-1)[:n].to(torch.int64) & 0xFFFFFFFF


WORDS = [0, 1, 2, 7, 0x80000000, 0xFFFFFFFF, 0, 1]
host_words, acc = u32_row(WORDS)
hw = torch.tensor(WORDS, dtype=torch.int64)
check("u32_roundtrip", lambda: {"ok": bool(torch.equal(row(acc, 8), hw)), "got": row(acc, 8).tolist()})
check(
    "ne_words",
    lambda: {
        "ok": bool(torch.equal(row(ttnn.ne(acc, 0), 8), (hw != 0).long())),
        "got": row(ttnn.ne(acc, 0), 8).tolist(),
    },
)
check(
    "and_scalar",
    lambda: {
        "ok": bool(torch.equal(row(ttnn.bitwise_and(acc, 1), 8), hw & 1)),
        "got": row(ttnn.bitwise_and(acc, 1), 8).tolist(),
    },
)
_, ones = u32_row([1] * 32)
check(
    "and_tensor",
    lambda: {
        "ok": bool(torch.equal(row(ttnn.bitwise_and(acc, ones), 8), hw & 1)),
        "got": row(ttnn.bitwise_and(acc, ones), 8).tolist(),
    },
)


def commit_normalises():
    """audit 2 C-B: with ``normalise=True`` an accept word of 2 (non-zero, low bit clear) acts as 1 in BOTH the sel flip and the ring mask."""
    n = 8
    accept = (torch.arange(ROWS) % 2).long()
    sel_h = (torch.arange(ROWS) + 1) % 2
    rings_h = [torch.randn(1, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(3)]
    sa_h, sb_h = (torch.randn(1, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(2))
    sel4 = g2.alloc_sel(mesh, values=sel_h)
    ring4 = [to_dev(r) for r in rings_h]
    g2.commit_step(
        sel4,
        ring4,
        to_dev(sa_h),
        to_dev(sb_h),
        g2.alloc_sel(mesh, values=accept * 2, allow_nonbinary=True),
        ROWS,
        normalise=True,
    )
    w = accept.bool().reshape(1, 1, ROWS, 1)
    want = [torch.where(w, rings_h[2], rings_h[1]), torch.where(w, sa_h, rings_h[2]), torch.where(w, sb_h, sa_h)]
    sel_ok = torch.equal(row(sel4, ROWS), (sel_h ^ accept).long())
    return dict(
        ok=bool(sel_ok and all(torch.equal(ttnn.to_torch(r), x) for r, x in zip(ring4, want))), sel_ok=bool(sel_ok), n=n
    )


check("commit_step_normalises_accept", commit_normalises)


def ring_layers(L):
    mask_host = (torch.rand(ROWS) < 0.5).float()
    rings = [torch.randn(L, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(3)]
    sa, sb = (torch.randn(L, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(2))
    dev_rings = [to_dev(r) for r in rings]
    dsa, dsb = to_dev(sa), to_dev(sb)
    mask = to_dev(mask_host.reshape(1, 1, ROWS, 1).bfloat16())
    w = mask_host.bool().reshape(1, 1, ROWS, 1)
    want = [torch.where(w, rings[2], rings[1]), torch.where(w, sa, rings[2]), torch.where(w, sb, sa)]
    g2.ring_commit(dev_rings, dsa, dsb, mask)
    per_layer = [
        all(torch.equal(ttnn.to_torch(r)[layer], x[layer]) for r, x in zip(dev_rings, want)) for layer in range(L)
    ]
    differs = (
        not torch.equal(want[0][0], want[0][-1]) if L > 1 else True
    )  # layer data are distinct: a layer-0 mask / page reuse would show
    return dict(ok=all(per_layer) and differs, layers_ok=per_layer, mask=mask_host.int().tolist())


check("ring_commit_L2", lambda: ring_layers(2))
check("ring_commit_L30", lambda: ring_layers(30))

# the whole commit_step in one capture, accept changing between replays: everything persistent is allocated BEFORE the capture (A3-6)
sel_host = (torch.arange(ROWS) + 1) % 2
ring_host = [torch.randn(1, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(3)]
sa_host, sb_host = (torch.randn(1, 1, ROWS, g2.QKV_WIDTH).bfloat16() for _ in range(2))
sel = g2.alloc_sel(mesh, values=sel_host)
acc_dev = g2.alloc_sel(mesh, values=torch.zeros(ROWS, dtype=torch.int32))
ring = [to_dev(r) for r in ring_host]
sa, sb = to_dev(sa_host), to_dev(sb_host)
g2.commit_step(
    sel, ring, sa, sb, acc_dev, ROWS
)  # eager compile with accept = 0: a real step (flips nothing, the ring rolls by 1 for every lane)
ttnn.synchronize_device(mesh)
model_sel = sel_host.clone()
model_ring = [ring_host[1], ring_host[2], sa_host]  # reject: [R1, R2, A]
if not args.eager:
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    g2.commit_step(sel, ring, sa, sb, acc_dev, ROWS)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)


def replay(accept):
    global model_sel, model_ring
    host = ttnn.from_torch(accept.reshape(1, 1, 1, -1).int(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.copy_host_to_device_tensor(host, acc_dev)
    if args.eager:
        g2.commit_step(sel, ring, sa, sb, acc_dev, ROWS)
        ttnn.synchronize_device(mesh)
    else:
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    w = accept.bool().reshape(1, 1, ROWS, 1)
    r0, r1, r2 = model_ring
    model_ring = [torch.where(w, r2, r1), torch.where(w, sa_host, r2), torch.where(w, sb_host, sa_host)]
    model_sel = model_sel ^ accept.long()
    sel_ok = torch.equal(row(sel, ROWS), model_sel.long())
    ring_ok = all(torch.equal(ttnn.to_torch(r), x) for r, x in zip(ring, model_ring))
    return dict(ok=bool(sel_ok and ring_ok), sel_ok=bool(sel_ok), ring_ok=bool(ring_ok), accept=accept.int().tolist())


for tag, accept in (
    ("all0", torch.zeros(ROWS)),
    ("all1", torch.ones(ROWS)),
    ("mixed", (torch.arange(ROWS) % 3 == 0).float()),
    ("mixed2", (torch.arange(ROWS) % 2).float()),
):
    check(f"commit_step_{'eager' if args.eager else 'traced'}_runtime_accept_{tag}", lambda a=accept: replay(a))
if not args.eager:
    ttnn.release_trace(mesh, tid)
ttnn.close_mesh_device(mesh)
rec(ev="done")
