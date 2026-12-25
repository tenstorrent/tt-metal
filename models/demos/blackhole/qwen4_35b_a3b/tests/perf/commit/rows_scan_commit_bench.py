# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Cost of the FALLBACK commit (``GdnShard.commit_vk``, the where-chain) on ONE chip.

``QWEN4_GDN_ROWS_SCAN=1`` makes ``MtpWideModel._make_committer`` return ``None``, so the wide round
commits with ``for layer in self.layers: layer.commit_vk(k=w - 1)``: per GDN layer a ``where`` chain of
``3 + 3 * (k - 1)`` role ops plus ``k`` full fp32 state ops.  This script reproduces that op sequence
EXACTLY on ``--layers`` synthetic layers (the same tensor layouts ``GdnShard.enable_vk`` allocates: bf16
role pages ``[1, 1, B, 2048]`` and P3 head-major fp32 states) and times it in a trace, so the cost of the
regression can be attributed without a 25-minute model build.

  chip:  python .../commit/rows_scan_commit_bench.py --label rscan_commit --B 4 8 --layers 30 --time

For every ``--ablate`` subset (all | ring | state | masks) it reports the traced replay median over
``--windows`` x ``--replays``, and with ``wide`` in the list the same layer count through ONE
``GdnCommitWide`` program (SNAPSHOT mode), so the two commit designs are compared on the same silicon.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "120")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--B", type=int, nargs="+", default=[4, 8])
ap.add_argument("--layers", type=int, default=30)
ap.add_argument("--replays", type=int, default=20)
ap.add_argument("--windows", type=int, default=8)
ap.add_argument("--ablate", nargs="+", default=["all", "ring", "state", "wide"])
args = ap.parse_args()

OUT = f"/home/ttuser/ssinghal/qwen4_program/gdn_commit_bench/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import wide as gw  # noqa: E402

DRAM = ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
K = 3  # QWEN4_DFL_K of the served B4/K7 and B8/K3 geometries: W = 4, so commit_vk(k=3)
W = K + 1
rec(ev="open", label=args.label, args=vars(args), chunk=gw.CHUNK, k=K, W=W)


def dev(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=rep)


class Layer:
    """The shapes ``GdnShard.enable_vk`` gives the wide round: 3 + W role pages and S1 .. SK + the live state."""

    def __init__(self, b):
        self.b, self.rows = b, b
        z = torch.zeros(1, 1, b, D.QKV_WIDTH)
        self.ring = [dev(z) for _ in range(4)]  # A B C W1
        self.wk = [dev(z) for _ in range(K)]  # W2 .. W(K+1)
        self.snaps = [gdn_p3.alloc_state(mesh, b) for _ in range(K)]
        self.state = gdn_p3.alloc_state(mesh, b)
        self.seq = [*self.ring, *self.wk]  # A B C W1 .. W(K+1)

    def commit_vk(self, ge, eq, ablate):
        """``GdnShard.commit_vk`` verbatim (``ttnn/layer.py``), op for op for k = 3."""
        seq = self.seq
        if ablate != "state":
            for dst, base in ((seq[0], 1), (seq[1], 2), (seq[2], 3)):
                ttnn.where(ge[2], seq[base + 1], seq[base], output_tensor=dst)
                for m in range(3, K + 2):
                    ttnn.where(ge[m], seq[base + m - 1], dst, output_tensor=dst)
        if ablate != "ring":
            for m in range(1, K + 1):
                ttnn.where(eq[m], self.snaps[m - 1], self.state, output_tensor=self.state)


class WideLayer:
    """The fields ``GdnCommitWide`` reads (``rows``, ``ring_stack``, ``snaps``, ``state``), as in ``commit/wide_smoke.py``."""

    def __init__(self, b):
        self.rows, self.b = b, b
        self.ring_stack = dev(torch.zeros(1, 1, 32 * (W + 3), gw.QKV_WIDTH))
        self.snaps = dev(torch.zeros(b * (W - 1) * gw.HEADS * gw.HEAD_DIM, gw.HEAD_DIM), ttnn.float32)
        self.state = gdn_p3.alloc_state(mesh, b)


def windows(fn):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, cq_id=0, trace_id=tid)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(args.windows):
        t0 = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ws.append((time.perf_counter() - t0) / args.replays * 1e6)
    ttnn.release_trace(mesh, tid)
    return ws


summary = []
for b in args.B:
    layers = [Layer(b) for _ in range(args.layers)]
    adv = torch.as_tensor(np.tile(np.arange(1, W + 1), args.layers // W + 1)[:b], dtype=torch.float32).bfloat16()
    adv_ring = dev(adv.reshape(1, 1, b, 1))
    adv_state = dev(adv.reshape(1, b, 1, 1))
    ge = {m: dev(torch.zeros(1, 1, b, 1)) for m in range(2, K + 2)}
    eq = {m: dev(torch.zeros(1, b, 1, 1)) for m in range(1, K + 1)}
    rec(
        ev="built",
        B=b,
        layers=args.layers,
        role_bytes=4 * b * D.QKV_WIDTH * 2,
        state_bytes=b * D.HEADS * D.HEAD_DIM * D.HEAD_DIM * 4,
    )

    def masks():
        for m, t in ge.items():
            ttnn.ge(adv_ring, float(m), output_tensor=t)
        for m, t in eq.items():
            ttnn.eq(adv_state, float(m), output_tensor=t)

    masks()  # the commit trace starts from derived masks (``derive_masks`` is inside it too)

    for ablate in [a for a in args.ablate if a != "wide"]:

        def body(ablate=ablate):
            if ablate == "all":
                masks()
            for layer in layers:
                layer.commit_vk(ge, eq, ablate)

        ws = windows(body)
        rec(
            ev="where_chain",
            B=b,
            layers=args.layers,
            ablate=ablate,
            med_us=round(statistics.median(ws), 1),
            min_us=round(min(ws), 1),
            windows=len(ws),
        )
        summary.append((b, ablate, statistics.median(ws)))

    if "wide" in args.ablate:
        wl = [WideLayer(b) for _ in range(args.layers)]
        commit = gw.GdnCommitWide(wl, mesh, W, C.SNAPSHOT)
        commit.set_adv(np.tile(np.arange(1, W + 1), args.layers // W + 1)[:b])
        ttnn.synchronize_device(mesh)
        rec(ev="wide_built", B=b, layers=args.layers, cores=commit.cores, l1_bytes=gw.l1_bytes(W))
        ws = windows(commit.run)
        rec(
            ev="wide_commit",
            B=b,
            layers=args.layers,
            med_us=round(statistics.median(ws), 1),
            min_us=round(min(ws), 1),
            windows=len(ws),
        )
        summary.append((b, "wide", statistics.median(ws)))

rec(ev="summary", results=[(b, a, round(m, 1)) for b, a, m in summary])
rec(ev="end")
ttnn.close_mesh_device(mesh)
