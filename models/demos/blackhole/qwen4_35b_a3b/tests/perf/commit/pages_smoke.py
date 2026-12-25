# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``gdn_commit`` PAGES smoke: ONE chip, ONE job, SIGTERM only.

  chip:  chips.sh run <task> -- python .../commit/pages_smoke.py --label pages_chip --W 4 8 --rows 4 8 --layers 2 --time

For every ``--W`` and a set of ADV patterns (every uniform adv 0 .. W, random, one lane advancing, raw table words
incl. garbage >= W + 1 and padding words): refill ``--layers`` synthetic layers (per-page roles ``A B C W1 .. W_W``
and head-major snapshots ``S1 .. S(W-1)``, exactly the tensors ``GdnShard.enable_vk`` allocates), run the pages
commit, read every buffer back and compare BIT-EXACT with ``pages.reference_commit``: new ``a, b, c`` and ``state``;
the roles ``W1 .. W_W`` and the snapshots untouched.  ``--time``: the program in a trace on ``--layers`` layers
(use 30 for the real number) with typical / all-reject (adv 1: every lane copies state) / all-accept (adv W) words,
plus the same layers through the ``where`` chain of ``GdnShard.commit_vk`` for the A/B.

One JSON line per check in ``qwen4_program/gdn_commit_bench/logs/<label>.jsonl``.
"""

import argparse
import hashlib
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--W", type=int, nargs="+", default=[4, 8])
ap.add_argument("--rows", type=int, nargs="+", default=[4, 8])
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--time", action="store_true")
ap.add_argument("--time-only", action="store_true", help="skip the bit-exact checks (zero layers, just time)")
ap.add_argument("--replays", type=int, default=20)
ap.add_argument("--windows", type=int, default=8)
args = ap.parse_args()
OUT = f"/home/ttuser/ssinghal/qwen4_program/gdn_commit_bench/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
stop = False


def on_term(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_term)


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import pages as gp  # noqa: E402

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", label=args.label, args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"), chunk=gp.CHUNK)


def tile_up(t, dtype=ttnn.bfloat16, mc=None):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM if mc is None else mc, mesh_mapper=rep
    )


class Layer:
    """The fields of a ``GdnShard`` the pages commit touches (``rows``, ``ring`` a b c w1, ``wk`` W2 .. W_W,
    ``snaps`` S1 .. S(W-1), ``state``) on synthetic data, in the layout ``GdnShard.enable_vk`` allocates."""

    def __init__(self, rows, W):
        self.rows, self.W = rows, W
        z = torch.zeros(1, 1, rows, D.QKV_WIDTH)
        self.ring = [tile_up(z, mc=L1) for _ in range(4)]  # A B C W1: ``GdnShard.__init__``'s aux = L1
        self.wk = [tile_up(z) for _ in range(W - 1)]  # W2 .. W_W: ``enable_vk``'s DRAM
        self.snaps = [gdn_p3.alloc_state(mesh, rows) for _ in range(W - 1)]
        self.state = gdn_p3.alloc_state(mesh, rows)

    def seq(self):
        return [*self.ring, *self.wk]

    def fill(self, gen):
        r, W = self.rows, self.W
        seq = [torch.randn(r, D.QKV_WIDTH, generator=gen).bfloat16() for _ in range(W + 3)]
        for t, x in zip(self.seq(), seq):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(x.reshape(1, 1, r, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), t
            )
        snaps = [torch.randn(r, gp.HEADS, D.HEAD_DIM, D.HEAD_DIM, generator=gen) for _ in range(W - 1)]  # lane-major
        for t, x in zip(self.snaps, snaps):
            gdn_p3.write_state(t, r, x)
        state = torch.randn(r, gp.HEADS, D.HEAD_DIM, D.HEAD_DIM, generator=gen)  # lane-major
        gdn_p3.write_state(self.state, r, state)
        return {
            "seq": seq,
            "snaps": [x.permute(1, 0, 2, 3).contiguous() for x in snaps],  # head-major, the where chain's view
            "state": state.permute(1, 0, 2, 3).contiguous(),
        }

    def read(self):
        r = self.rows
        out = {
            "seq": [ttnn.to_torch(t).reshape(r, -1).bfloat16() for t in self.seq()],
            "snaps": [gdn_p3.read_state(t).permute(1, 0, 2, 3).contiguous() for t in self.snaps],
            "state": gdn_p3.read_state(self.state).permute(1, 0, 2, 3).contiguous(),
        }
        return out

    # the where chain of ``GdnShard.commit_vk`` on this layer (the A/B of the timing)
    def commit_vk(self, ge, eq, K):
        seq = self.seq()
        for dst, base in ((seq[0], 1), (seq[1], 2), (seq[2], 3)):
            ttnn.where(ge[2], seq[base + 1], seq[base], output_tensor=dst)
            for m in range(3, K + 2):
                ttnn.where(ge[m], seq[base + m - 1], dst, output_tensor=dst)
        for m in range(1, K + 1):
            ttnn.where(eq[m], self.snaps[m - 1], self.state, output_tensor=self.state)


def patterns(rows, W, rng):
    pats = {f"all_{n}": np.full(rows, n, dtype=np.int64) for n in range(W + 1)}
    pats["random"] = rng.integers(0, W + 1, size=rows)
    pats["alpha_typ"] = np.minimum(rng.geometric(0.3, size=rows), W)
    for lane in sorted({0, rows // 2, min(15, rows - 1), min(16, rows - 1), rows - 1}):
        w = np.zeros(rows, dtype=np.int64)
        w[lane] = W
        pats[f"one_{lane}"] = w
    return pats


def raw_patterns(rows, W, rng):
    vals = np.array([0, 1, 2, W, W + 1, 0x80000000, 0xFFFFFFFF], dtype=np.uint64)
    mixed = vals[rng.integers(0, len(vals), size=32)].astype(np.uint32)
    pad_ff = np.zeros(32, dtype=np.uint32)
    pad_ff[:rows] = rng.integers(0, W + 1, size=rows)
    pad_ff[rows:] = 0xFFFFFFFF
    return {"raw_mixed_words": mixed, "raw_pad_ff": pad_ff}


def checks(rows, W):
    gen = torch.Generator().manual_seed(rows * 100 + W)
    rng = np.random.default_rng(rows * 100 + W)
    layers = [Layer(rows, W) for _ in range(args.layers)]
    commit = gp.GdnCommitPages(layers, mesh, W)
    rec(
        ev="built",
        rows=rows,
        W=W,
        layers=args.layers,
        cores=commit.cores,
        l1_bytes=gp.l1_bytes(W),
        table_words=gp.table_words(W, args.layers),
        max_state_units=gp.max_state_units(args.layers, rows, commit.cores),
    )
    ok_all = True
    cases = [(n, np.asarray(a), None) for n, a in patterns(rows, W, rng).items()]
    cases += [(n, np.minimum(w[:rows].astype(np.int64), W), w) for n, w in raw_patterns(rows, W, rng).items()]
    for name, adv, raw in cases:
        if stop:
            break
        before = [ly.fill(gen) for ly in layers]
        commit._host[:32] = 0
        if raw is None:
            commit.set_adv(adv)
        else:
            commit._host[:32] = raw.view(np.int32)
            commit._upload()
        t0 = time.perf_counter()
        commit.run()
        ttnn.synchronize_device(mesh)
        dt = time.perf_counter() - t0
        want = gp.reference_commit(before, adv, W)
        dig, bad = {}, []
        for i, ly in enumerate(layers):
            got = ly.read()
            outs = {"a": got["seq"][0], "b": got["seq"][1], "c": got["seq"][2], "state": got["state"]}
            for n, v in outs.items():
                raw_bytes = (v.view(torch.int16) if n != "state" else v).numpy().tobytes()
                dig[f"{i}.{n}"] = hashlib.sha256(raw_bytes).hexdigest()
                if not torch.equal(v, want[i][n]):
                    bad.append(f"layer{i}.{n}")
            for j in range(3, W + 3):  # the write roles of the round are read only
                if not torch.equal(got["seq"][j], before[i]["seq"][j]):
                    bad.append(f"layer{i}.W{j - 2}_modified")
            if not all(torch.equal(a, b) for a, b in zip(got["snaps"], before[i]["snaps"])):
                bad.append(f"layer{i}.snaps_modified")
        ok_all &= not bad
        rec(
            ev="check",
            rows=rows,
            W=W,
            pattern=name,
            adv=adv.tolist(),
            ok=not bad,
            bad=bad[:6],
            eager_us=round(dt * 1e6, 1),
            digests=dig,
        )
    rec(ev="checks_done", rows=rows, W=W, all_ok=ok_all)
    return ok_all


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


def timing(rows, W):
    K = W - 1
    layers = [Layer(rows, W) for _ in range(args.layers)]
    commit = gp.GdnCommitPages(layers, mesh, W)
    rec(ev="timed_built", rows=rows, W=W, layers=args.layers, cores=commit.cores, l1_bytes=gp.l1_bytes(W))
    adv_all_reject = np.ones(rows, dtype=np.int64)
    adv_all_accept = np.full(rows, W, dtype=np.int64)
    adv_typ = np.minimum(np.tile(np.arange(1, W + 1), rows // W + 1)[:rows], W).astype(np.int64)
    cases = {"typ": adv_typ, "all_reject": adv_all_reject, "all_accept": adv_all_accept}
    adv_ring = {
        n: tile_up(torch.as_tensor(a, dtype=torch.float32).bfloat16().reshape(1, 1, rows, 1)) for n, a in cases.items()
    }
    adv_state = {
        n: tile_up(torch.as_tensor(a, dtype=torch.float32).bfloat16().reshape(1, rows, 1, 1)) for n, a in cases.items()
    }
    ge = {m: tile_up(torch.zeros(1, 1, rows, 1)) for m in range(2, K + 2)}
    eq = {m: tile_up(torch.zeros(1, rows, 1, 1)) for m in range(1, K + 1)}
    for name, adv in cases.items():
        commit.set_adv(adv)
        ws = windows(commit.run)
        rec(ev="pages_commit", rows=rows, W=W, layers=args.layers, pattern=name, med_us=round(statistics.median(ws), 1),
            min_us=round(min(ws), 1), windows=len(ws))  # fmt: skip

        def masks():
            for m, t in ge.items():
                ttnn.ge(adv_ring[name], float(m), output_tensor=t)
            for m, t in eq.items():
                ttnn.eq(adv_state[name], float(m), output_tensor=t)

        def body():
            masks()
            for layer in layers:
                layer.commit_vk(ge, eq, K)

        ws = windows(body)
        rec(ev="where_chain", rows=rows, W=W, layers=args.layers, pattern=name, med_us=round(statistics.median(ws), 1),
            min_us=round(min(ws), 1), windows=len(ws))  # fmt: skip


for W in args.W:
    for rows in args.rows:
        if args.time:
            timing(rows, W)
        if not args.time_only:
            checks(rows, W)
rec(ev="end")
ttnn.close_mesh_device(mesh)
