# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``gdn_commit`` lone smoke (b2-gdn, UNRUN until a chip slot): ONE chip, ONE job, SIGTERM only, op timeout 30 s.

  chips.sh run b2-gdn -- python models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/commit_smoke.py --label commit_s1 --layers 2 --rows 4

For each ``--rows`` and each flag pattern (all accept, all reject, one accept, random alpha 0.75, any nonzero word):
refill ``--layers`` synthetic layers (random ring a, b, c, w1 in L1, w2 in DRAM, state and snap head-major sharded), run the batched commit, read every
buffer back and compare BIT-EXACT with the per-layer ``where`` chain on the host (``gdn_commit.reference_commit``): a, b, c, state new; w1, w2, snap
untouched.  Then the time (``--time``): the program in a trace (replays with typical / all-reject / all-accept flags) against the stock per-layer
where chain (3 ring + 1 state ``where`` per layer) in a trace on the same tensors.  One JSON line per check in
``b2/b2-gdn/logs/<label>.jsonl``.  Gate: every check bit-exact; the time is the number the model gate compares (round commit 1.4 / 1.77 / 2.58 ms at B = 4 / 8 / 16).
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
ap.add_argument("--rows", type=int, nargs="+", default=[4])
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--time", action="store_true", help="after the checks: trace timing against the stock where chain")
ap.add_argument("--secs", type=float, default=3.0)
ap.add_argument("--replays", type=int, default=20)
ap.add_argument(
    "--digests",
    default=None,
    help="sha256 of every output buffer per (rows, pattern, layer): written if the file does not exist (a sim run), else compared (the silicon first run vs the sim)",
)
ap.add_argument(
    "--cap-cores",
    type=int,
    default=0,
    help="sim only: cap the work grid (the real chip is harvested: 110 cores on chip 2, the sim has 120)",
)
args = ap.parse_args()
OUT = f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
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

if args.cap_cores:
    _split = gc.fp.split_work
    gc.fp.split_work = lambda units, mesh: _split(units, mesh, cores=min(units, args.cap_cores))
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(
    ev="open",
    label=args.label,
    args=vars(args),
    visible=os.environ.get("TT_VISIBLE_DEVICES"),
    chunk=gc.CHUNK,
    l1_bytes=gc.l1_bytes(),
)


def tile_up(t, mem):
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep
    )


class Layer:
    """The fields of ``GdnShard`` the commit touches (``rows``, ``ring`` a b c w1, ``w2``, ``snap``, ``state``) on synthetic data."""

    def __init__(self, rows):
        self.rows = rows
        z = torch.zeros(1, 1, rows, gc.QKV_WIDTH)
        self.ring = [tile_up(z, L1) for _ in range(4)]
        self.w2 = tile_up(z, DRAM)
        self.snap = gdn_p3.alloc_state(mesh, rows)
        self.state = gdn_p3.alloc_state(mesh, rows)

    def fill(self, gen):
        """Random contents; returns the host copies (``a b c w1 w2`` [rows, 2048] bf16, ``snap`` / ``state`` [HEADS, rows, 128, 128] fp32)."""
        r = self.rows
        host = {n: torch.randn(r, gc.QKV_WIDTH, generator=gen).bfloat16() for n in ("a", "b", "c", "w1", "w2")}
        for t, n in zip((*self.ring, self.w2), ("a", "b", "c", "w1", "w2")):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(host[n].reshape(1, 1, r, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), t
            )
        for n, dev in (("snap", self.snap), ("state", self.state)):
            lane_major = torch.randn(r, gc.HEADS, gc.HEAD_DIM, gc.HEAD_DIM, generator=gen)
            gdn_p3.write_state(dev, r, lane_major)
            host[n] = lane_major.permute(1, 0, 2, 3).contiguous()
        return host

    def read(self):
        r = self.rows
        out = {
            n: ttnn.to_torch(t).reshape(r, -1).bfloat16()
            for t, n in zip((*self.ring, self.w2), ("a", "b", "c", "w1", "w2"))
        }
        for n, dev in (("snap", self.snap), ("state", self.state)):
            out[n] = ttnn.to_torch(dev).float().reshape(gc.HEADS, r, gc.HEAD_DIM, gc.HEAD_DIM)
        return out


def patterns(rows, rng):
    one = np.zeros(rows, dtype=np.int32)
    one[rows // 2] = 1
    edge = np.zeros(rows, dtype=np.int32)
    edge[[i for i in (0, 15, 16, rows - 1) if i < rows]] = 1  # the face boundary (lane 15 | 16) and both ends
    return {
        "all_accept": np.ones(rows, dtype=np.int32),
        "all_reject": np.zeros(rows, dtype=np.int32),
        "one_accept": one,
        "alpha75": (rng.random(rows) < 0.75).astype(np.int32),
        "word_2": np.full(rows, 2, dtype=np.int32),
        "alt": (np.arange(rows) % 2).astype(np.int32),
        "half": (np.arange(rows) < rows // 2).astype(np.int32),
        "face_edge": edge,
        "rand_b": (rng.random(rows) < 0.5).astype(np.int32),
    }


def raw_patterns(rows, rng):
    """Table words written as they are (audit Q8): the kernel tests ``word != 0`` per lane; lanes >= rows (words rows..31) are never read, so garbage there must not matter."""
    vals = np.array([0, 1, 2, 7, 0x80000000, 0xFFFFFFFF], dtype=np.uint64)
    mixed = vals[rng.integers(0, len(vals), size=32)].astype(np.uint32)
    mixed[0], mixed[min(1, rows - 1)] = 0, 2  # both a zero and a 2 among the live lanes
    pad_ff, pad_1 = np.zeros(32, dtype=np.uint32), np.zeros(32, dtype=np.uint32)
    pad_ff[:rows] = (rng.random(rows) < 0.5).astype(np.uint32)
    pad_1[:rows] = pad_ff[:rows]
    pad_ff[rows:], pad_1[rows:] = 0xFFFFFFFF, 1
    return {"raw_mixed_words": mixed, "raw_pad_ff": pad_ff, "raw_pad_1": pad_1}


def checks(rows):
    gen = torch.Generator().manual_seed(rows)
    rng = np.random.default_rng(rows)
    layers = [Layer(rows) for _ in range(args.layers)]
    commit = gc.GdnCommit(layers, mesh)
    rec(
        ev="built",
        rows=rows,
        layers=args.layers,
        cores=commit.cores,
        max_state_units=gc.max_state_units(args.layers, rows, commit.cores),
    )
    ok_all = True
    cases = [(n, f, None) for n, f in patterns(rows, rng).items()]
    cases += [(n, (w[:rows] != 0).astype(np.int32), w) for n, w in raw_patterns(rows, rng).items()]
    for name, flags, raw in cases:
        if stop:
            break
        before = [ly.fill(gen) for ly in layers]
        commit._host[:32] = 0  # a raw pattern leaves its padding words behind
        if raw is None:
            commit.set_accept(flags)
        else:
            commit._host[:32] = raw.view(np.int32)
            commit._upload()
        tbl = commit.table_matches()  # audit L1 / Q11: the table on EVERY shard equals the host words
        table_bad = [] if all(tbl) else [f"table_readback:{tbl}"]
        t0 = time.perf_counter()
        commit.run()
        ttnn.synchronize_device(mesh)
        dt = time.perf_counter() - t0
        want = gc.reference_commit(before, flags)
        bad = list(table_bad)
        dig = {}
        for i, ly in enumerate(layers):
            got = ly.read()
            for n in ("a", "b", "c", "state"):
                raw_bytes = (got[n].view(torch.int16) if n != "state" else got[n]).numpy().tobytes()
                dig[f"{i}.{n}"] = hashlib.sha256(raw_bytes).hexdigest()
            for n in ("a", "b", "c", "state"):
                if not torch.equal(got[n], want[i][n]):
                    bad.append(f"layer{i}.{n}")
            for n in ("w1", "w2", "snap"):  # only read by the program
                if not torch.equal(got[n], before[i][n]):
                    bad.append(f"layer{i}.{n}_modified")
        key = f"{rows}.{name}"
        if args.digests:
            if key in DIGESTS:
                differ = [k for k in dig if dig[k] != DIGESTS[key].get(k)]
                if differ:
                    bad.append(f"differs_from_sim:{differ[:6]}")
            else:
                DIGESTS[key] = dig
        ok = not bad
        ok_all &= ok
        rec(ev="check", rows=rows, pattern=name, flags=flags.tolist(), words=None if raw is None else [hex(int(x)) for x in raw], ok=ok, bad=bad[:12], first_run_s=round(dt, 4))  # fmt: skip
    return ok_all, layers, commit


def stock_chain(layers, flags_dev):
    """What ``GdnShard.commit`` does per layer (3 ring + 1 state ``where``), on the same tensors."""
    m2, m1s = flags_dev
    for ly in layers:
        a, b, c, w1 = ly.ring
        ttnn.where(m2, c, b, output_tensor=a)
        ttnn.where(m2, w1, c, output_tensor=b)
        ttnn.where(m2, ly.w2, w1, output_tensor=c)
        ttnn.where(m1s, ly.snap, ly.state, output_tensor=ly.state)


TIMES = {}
FLOOR_US = 5.3  # D-81: stock program floor
EXPECTED_US = {
    4: 1300.0,
    8: 1600.0,
    16: 2300.0,
    32: 3300.0,
}  # D-85 expected saved us of the batched commit over the where chain (estimates of RESULT.md)


def timed(fn, rows, tag):
    fn()  # warm: the programs must be in the program cache before a capture (no binary loads during a trace)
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
    TIMES[(rows, tag)] = med
    rec(
        ev="time",
        rows=rows,
        what=tag,
        layers=args.layers,
        median_us=round(med, 1),
        min_us=round(min(wins), 1),
        windows=len(wins),
    )


try:
    for rows in args.rows:
        ok, layers, commit = checks(rows)
        rec(ev="rows_done", rows=rows, ok=ok)
        if not ok or stop or not args.time:
            continue
        rng = np.random.default_rng(1)
        pats = patterns(rows, rng)
        commit.set_accept(pats["alpha75"])
        timed(commit.run, rows, "gdn_commit_alpha75")
        commit.set_accept(pats["all_reject"])  # the same program: the flags are data
        ttnn.synchronize_device(mesh)
        timed(commit.run, rows, "gdn_commit_all_reject")
        commit.set_accept(pats["all_accept"])  # ring only: no state unit at all
        ttnn.synchronize_device(mesh)
        timed(commit.run, rows, "gdn_commit_all_accept")
        acc = pats["alpha75"]
        m2 = tile_up(torch.from_numpy(acc.astype(np.float32)).reshape(1, 1, rows, 1).bfloat16(), DRAM)
        m1s = tile_up(torch.from_numpy(1 - acc.astype(np.float32)).reshape(1, rows, 1, 1).bfloat16(), DRAM)
        timed(lambda: stock_chain(layers, (m2, m1s)), rows, "stock_where_chain")
        # D-81 record: the stock chain is 4 programs per layer (3 ring + 1 state where), the batched commit is 1
        removed = 4 * args.layers - 1
        saved = TIMES[(rows, "stock_where_chain")] - TIMES[(rows, "gdn_commit_alpha75")]
        rec(ev="gain", rows=rows, layers=args.layers, replay_us_off=round(TIMES[(rows, "stock_where_chain")], 1),
            replay_us_on=round(TIMES[(rows, "gdn_commit_alpha75")], 1), saved_us=round(saved, 1), programs_removed=removed,
            product_us=round(removed * FLOOR_US, 1), ratio=round(saved / (removed * FLOOR_US), 2),
            expected_us=EXPECTED_US.get(rows), frac_of_expected=round(saved / EXPECTED_US[rows], 2) if rows in EXPECTED_US else None)  # fmt: skip
        # D-85: expected = kernel us of the removed programs + 1.5 us x removed - kernel us added (chain 1.4 / 1.77 / 2.58 / 4.0 ms - 0.09 / 0.17 / 0.31 / 0.65 ms
        # of the batched program); merge gate = measured >= 50 % of expected
finally:
    if args.digests and DIGESTS_NEW:
        json.dump(DIGESTS, open(args.digests, "w"))
    rec(ev="end")
    ttnn.close_mesh_device(mesh)
