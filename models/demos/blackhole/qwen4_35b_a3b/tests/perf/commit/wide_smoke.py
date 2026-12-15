# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``gdn_commit`` WIDE smoke (K-B1, D-718; UNRUN on a chip): ONE chip (or the ttsim simulator), ONE job, SIGTERM only, op timeout 30 s.

  sim:   bin/sim.sh run kb1_sim -t 1500 -- env PYTHONPATH=<tree> python .../commit/wide_smoke.py --label kb1_sim --W 8 --rows 4 --layers 2 --cap-cores 4
  chip:  chips.sh run <task> -- python .../commit/wide_smoke.py --label kb1_chip --W 2 4 8 --rows 4 --layers 2 --cross-k1 --time

For every ``--W`` and a set of ADV patterns (every uniform adv 0 .. W, random, one lane advancing, raw table words incl. garbage >= W + 1 and padding words): refill ``--layers`` synthetic layers (stacked ring, dense snapshot
slab, head-major state), run the wide commit, read every buffer back and compare BIT-EXACT with ``wide.reference_advance``: new a, b, c and state; the roles W1 .. W_W and the snapshots untouched.  ``--cross-k1`` (W = 2
only): the SAME data also goes through the shipped ``GdnCommit`` (the k = 1 commit the production V2 path uses) and its a, b, c, state must equal the wide program's bit for bit at adv in {1, 2} (G-B1).  ``--time``: the
program in a trace on ``--layers`` layers (use 30 for the real number) with typical / all-reject (adv 1: every lane copies state) / all-accept (adv W: ring only) words; ``slope_us_per_row`` between the widths.
One JSON line per check in ``qwen4_program/dfl_kb1/logs/<label>.jsonl``.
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
ap.add_argument("--W", type=int, nargs="+", default=[8])
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--mode", default="snapshot", choices=["snapshot", "pending"])
ap.add_argument(
    "--cross-k1",
    action="store_true",
    help="W = 2: also run the shipped k = 1 GdnCommit on the same data and compare bit for bit",
)
ap.add_argument("--time", action="store_true")
ap.add_argument(
    "--time-only",
    action="store_true",
    help="skip the bit-exact checks (30 synthetic layers cost minutes of host random fill): build zero layers and only time the program",
)
ap.add_argument("--secs", type=float, default=3.0)
ap.add_argument("--replays", type=int, default=20)
ap.add_argument(
    "--digests",
    default=None,
    help="sha256 of every output buffer per (W, pattern, layer): written if absent (a sim run), else compared (the chip's first run vs the sim)",
)
ap.add_argument(
    "--cap-cores",
    type=int,
    default=0,
    help="sim only: cap the work grid (the real chip is harvested: 110 cores on chip 2, the sim has 120)",
)
args = ap.parse_args()
OUT = f"/home/ttuser/ssinghal/qwen4_program/dfl_kb1/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
stop = False
DIGESTS = json.load(open(args.digests)) if args.digests and os.path.exists(args.digests) else {}
DIGESTS_NEW = not DIGESTS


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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit as gc  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import wide as gw  # noqa: E402

if args.cap_cores:
    _split = gw.fp.split_work
    gw.fp.split_work = lambda units, mesh: _split(units, mesh, cores=min(units, args.cap_cores))
    gc.fp.split_work = gw.fp.split_work
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", label=args.label, args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"), chunk=gw.CHUNK)


def tile_up(t, mem, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep)


class Layer:
    """The fields of a ``GdnShard`` the wide commit touches (``rows``, ``ring_stack``, ``snaps``, ``state``) on synthetic data."""

    def __init__(self, rows, W, mode):
        self.rows, self.W, self.mode = rows, W, mode
        self.ring_stack = tile_up(torch.zeros(1, 1, 32 * (W + 3), gw.QKV_WIDTH), DRAM)
        self.snaps = (
            tile_up(torch.zeros(rows * (W - 1) * gw.HEADS * gw.HEAD_DIM, gw.HEAD_DIM), DRAM, ttnn.float32)
            if mode == "snapshot"
            else None
        )
        self.state = gdn_p3.alloc_state(mesh, rows)

    def fill(self, gen):
        """Random contents; returns the host copies: ``seq`` = [A, B, C, W1 .. W_W] ([rows, 2048] bf16), ``snaps`` [rows, W - 1, HEADS, 128, 128] fp32 (dummy zeros in pending mode), ``state`` [HEADS, rows, 128, 128] fp32."""
        r, W = self.rows, self.W
        seq = [torch.randn(r, gw.QKV_WIDTH, generator=gen).bfloat16() for _ in range(W + 3)]
        big = torch.zeros((W + 3) * 32, gw.QKV_WIDTH, dtype=torch.bfloat16)
        for i, x in enumerate(seq):
            big[i * 32 : i * 32 + r] = x
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(big.reshape(1, 1, -1, gw.QKV_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            self.ring_stack,
        )
        host = {"seq": seq}
        if self.snaps is not None:
            snaps = torch.randn(r, W - 1, gw.HEADS, gw.HEAD_DIM, gw.HEAD_DIM, generator=gen)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(snaps.reshape(-1, gw.HEAD_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.snaps
            )
            host["snaps"] = snaps
        else:
            host["snaps"] = torch.zeros(r, W - 1, gw.HEADS, gw.HEAD_DIM, gw.HEAD_DIM)
        lane_major = torch.randn(r, gw.HEADS, gw.HEAD_DIM, gw.HEAD_DIM, generator=gen)
        gdn_p3.write_state(self.state, r, lane_major)
        host["state"] = lane_major.permute(1, 0, 2, 3).contiguous()
        return host

    def read(self):
        r, W = self.rows, self.W
        stack = ttnn.to_torch(self.ring_stack).reshape(W + 3, 32, gw.QKV_WIDTH)[:, :r].bfloat16()
        out = {
            "seq": [stack[i] for i in range(W + 3)],
            "state": ttnn.to_torch(self.state).float().reshape(gw.HEADS, r, gw.HEAD_DIM, gw.HEAD_DIM),
        }
        if self.snaps is not None:
            out["snaps"] = ttnn.to_torch(self.snaps).float().reshape(r, W - 1, gw.HEADS, gw.HEAD_DIM, gw.HEAD_DIM)
        return out


class K1Layer:
    """The shipped k = 1 layer (ring a b c w1 in L1, w2 DRAM, snap / state head-major) fed from the same host data as a W = 2 wide layer."""

    def __init__(self, rows):
        self.rows = rows
        z = torch.zeros(1, 1, rows, gw.QKV_WIDTH)
        self.ring = [tile_up(z, L1) for _ in range(4)]
        self.w2 = tile_up(z, DRAM)
        self.snap, self.state = gdn_p3.alloc_state(mesh, rows), gdn_p3.alloc_state(mesh, rows)

    def fill_from(self, host):
        r = self.rows
        for t, x in zip((*self.ring, self.w2), host["seq"]):  # roles A B C W1 W2
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(x.reshape(1, 1, r, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), t
            )
        gdn_p3.write_state(self.snap, r, host["snaps"][:, 0].contiguous())  # S_1 of the lane-major slab
        gdn_p3.write_state(self.state, r, host["state"].permute(1, 0, 2, 3).contiguous())

    def read(self):
        r = self.rows
        out = {
            n: ttnn.to_torch(t).reshape(r, -1).bfloat16()
            for t, n in zip((*self.ring, self.w2), ("a", "b", "c", "w1", "w2"))
        }
        out["state"] = ttnn.to_torch(self.state).float().reshape(gw.HEADS, r, gw.HEAD_DIM, gw.HEAD_DIM)
        return out


def patterns(rows, W, rng):
    pats = {f"all_{n}": np.full(rows, n, dtype=np.int64) for n in range(W + 1)}
    pats["random"] = rng.integers(0, W + 1, size=rows)
    pats["alpha_typ"] = np.minimum(rng.geometric(0.3, size=rows), W)  # a typical accepted-length mix
    for lane in sorted(
        {0, rows // 2, min(15, rows - 1), min(16, rows - 1), rows - 1}
    ):  # one lane advancing W, the others idle; the face boundary 15 | 16
        w = np.zeros(rows, dtype=np.int64)
        w[lane] = W
        pats[f"one_{lane}"] = w
    return pats


def raw_patterns(rows, W, rng):
    """Table words written as they are: the kernel clamps a word to W and never reads lanes >= rows, so a word above W and garbage in the padding words must not matter."""
    vals = np.array([0, 1, 2, W, W + 1, 0x80000000, 0xFFFFFFFF], dtype=np.uint64)
    mixed = vals[rng.integers(0, len(vals), size=32)].astype(np.uint32)
    pad_ff = np.zeros(32, dtype=np.uint32)
    pad_ff[:rows] = rng.integers(0, W + 1, size=rows)
    pad_ff[rows:] = 0xFFFFFFFF
    return {"raw_mixed_words": mixed, "raw_pad_ff": pad_ff}


def build(rows, W):
    layers = [Layer(rows, W, args.mode) for _ in range(args.layers)]
    return layers, gw.GdnCommitWide(layers, mesh, W, args.mode)


def checks(rows, W):
    gen = torch.Generator().manual_seed(rows * 100 + W)
    rng = np.random.default_rng(rows * 100 + W)
    layers, commit = build(rows, W)
    k1 = None
    if args.cross_k1 and W == 2:
        k1_layers = [K1Layer(rows) for _ in range(args.layers)]
        k1 = (k1_layers, gc.GdnCommit(k1_layers, mesh))
    rec(ev="built", rows=rows, W=W, layers=args.layers, mode=args.mode, cores=commit.cores, l1_bytes=gw.l1_bytes(W),
        max_state_units=gw.max_state_units(args.layers, rows, commit.cores))  # fmt: skip
    ok_all = True
    cases = [(n, np.asarray(a), None) for n, a in patterns(rows, W, rng).items()]
    cases += [(n, np.minimum(w[:rows].astype(np.int64), W), w) for n, w in raw_patterns(rows, W, rng).items()]
    for name, adv, raw in cases:
        if stop:
            break
        before = [ly.fill(gen) for ly in layers]
        commit._host[:32] = 0  # a raw pattern leaves its padding words behind
        if raw is None:
            commit.set_adv(adv, live=adv > 0)
        else:
            commit._host[:32] = raw.view(np.int32)
            commit._upload()
        tbl = commit.table_matches()
        bad = [] if all(tbl) else [f"table_readback:{tbl}"]
        t0 = time.perf_counter()
        commit.run()
        ttnn.synchronize_device(mesh)
        dt = time.perf_counter() - t0
        want = gw.reference_advance(before, adv, W, args.mode)
        dig = {}
        for i, ly in enumerate(layers):
            got = ly.read()
            outs = {"a": got["seq"][0], "b": got["seq"][1], "c": got["seq"][2], "state": got["state"]}
            for n, v in outs.items():
                raw_bytes = (v.view(torch.int16) if n != "state" else v).numpy().tobytes()
                dig[f"{i}.{n}"] = hashlib.sha256(raw_bytes).hexdigest()
                if not torch.equal(v, want[i][n]):
                    bad.append(f"layer{i}.{n}")
            for j in range(3, W + 3):  # the conv rows of the round are read only
                if not torch.equal(got["seq"][j], before[i]["seq"][j]):
                    bad.append(f"layer{i}.W{j - 2}_modified")
            if "snaps" in got and not torch.equal(got["snaps"], before[i]["snaps"]):
                bad.append(f"layer{i}.snaps_modified")
        if k1 is not None and (
            raw is None
        ):  # the shipped k = 1 program on the same data: bit-exact against the wide program (adv in {1, 2} only: word 0 = idle is not a k = 1 notion)
            if set(np.unique(adv)) <= {1, 2}:
                k1_layers, k1_commit = k1
                for ly, b in zip(k1_layers, before):
                    ly.fill_from(b)
                k1_commit.set_accept(adv == 2)
                k1_commit.run()
                ttnn.synchronize_device(mesh)
                for i, ly in enumerate(layers):
                    g1, gw_ = k1_layers[i].read(), ly.read()
                    for n, v in (
                        ("a", gw_["seq"][0]),
                        ("b", gw_["seq"][1]),
                        ("c", gw_["seq"][2]),
                        ("state", gw_["state"]),
                    ):
                        if not torch.equal(g1[n], v):
                            bad.append(f"layer{i}.{n}_differs_from_k1")
        key = f"{W}.{name}"
        if args.digests:
            if key in DIGESTS:
                differ = [k for k in dig if dig[k] != DIGESTS[key].get(k)]
                if differ:
                    bad.append(f"differs_from_sim:{differ[:6]}")
            else:
                DIGESTS[key] = dig
        ok = not bad
        ok_all &= ok
        rec(ev="check", rows=rows, W=W, pattern=name, words=adv.tolist() if raw is None else [hex(int(x)) for x in raw], ok=ok, bad=bad[:12], first_run_s=round(dt, 4), cross_k1=k1 is not None and raw is None and set(np.unique(adv)) <= {1, 2})  # fmt: skip
    return ok_all, commit


TIMES = {}


def timed(fn, W, tag):
    fn()  # warm: the program must be in the program cache before a capture
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins, t_end = [], time.time() + args.secs
    while time.time() < t_end and not stop:
        t0 = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / args.replays * 1e6)
    ttnn.release_trace(mesh, tid)
    med = statistics.median(wins)
    TIMES[(W, tag)] = med
    rec(
        ev="time",
        W=W,
        what=tag,
        layers=args.layers,
        mode=args.mode,
        median_us=round(med, 1),
        min_us=round(min(wins), 1),
        windows=len(wins),
    )


try:
    for W in args.W:
        if args.time_only:
            ok, commit = True, build(args.rows, W)[1]
        else:
            ok, commit = checks(args.rows, W)
        rec(ev="W_done", W=W, ok=ok)
        if not ok or stop or not (args.time or args.time_only):
            continue
        rng = np.random.default_rng(1)
        for tag, adv in (
            ("alpha_typ", np.minimum(rng.geometric(0.3, size=args.rows), W)),
            ("all_reject", np.ones(args.rows, dtype=np.int64)),
            ("all_accept", np.full(args.rows, W)),
        ):
            commit.set_adv(adv)
            ttnn.synchronize_device(mesh)
            timed(commit.run, W, tag)  # the same program: the words are data
    for tag in ("alpha_typ", "all_reject", "all_accept"):
        ws = sorted(w for (w, t) in TIMES if t == tag)
        if len(ws) >= 2:
            lo, hi = ws[0], ws[-1]
            rec(ev="slope", what=tag, W_lo=lo, W_hi=hi, us_lo=round(TIMES[(lo, tag)], 1), us_hi=round(TIMES[(hi, tag)], 1),
                slope_us_per_row=round((TIMES[(hi, tag)] - TIMES[(lo, tag)]) / (hi - lo), 1), gate_slope_us=30.0)  # fmt: skip
    if (8, "alpha_typ") in TIMES:
        rec(ev="gate", what="commit_trace_us_B4_W8_30layers" if args.layers == 30 else "commit_trace_us_not_30_layers", alpha_typ_us=round(TIMES[(8, "alpha_typ")], 1),
            all_reject_us=round(TIMES.get((8, "all_reject"), 0), 1), pass_us=600.0, stop_us=900.0)  # fmt: skip
finally:
    if args.digests and DIGESTS_NEW:
        json.dump(DIGESTS, open(args.digests, "w"))
    rec(ev="end")
    ttnn.close_mesh_device(mesh)
