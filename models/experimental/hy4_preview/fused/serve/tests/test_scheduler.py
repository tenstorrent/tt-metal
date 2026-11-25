# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The scheduler against the emulated engine with every latency at zero: CPU only, no ttnn.

    cd <tree> && PYTHONPATH=$PWD python -m pytest -q --noconftest -p no:cacheprovider -c /dev/null \
        models/experimental/hy4_preview/fused/serve/tests/test_scheduler.py
"""

import subprocess
import sys
import threading

import numpy as np
import pytest

from models.experimental.hy4_preview.fused.kv_store.manager import PrefixIndex
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.engine import EmulatedEngine
from models.experimental.hy4_preview.fused.serve.scheduler import Request, Scheduler, block_chain

CHUNK, FRAME = 4096, 8192


class CheckedEngine(EmulatedEngine):
    """The emulated engine with the device's contract asserted on every call, and a record of the calls."""

    def __init__(self, cfg):
        super().__init__(cfg, filler_ids=list(range(1000, 1100)))
        self.ops = []
        self.bench_upto = 0  # rows [0, bench_upto) of the workbench belong to the conversation being prefilled
        self.pos = {}  # row -> next position expected

    def copy_in(self, pairs):
        assert [b for _, b in pairs] == list(range(len(pairs)))
        self.bench_upto = len(pairs) * FRAME
        self.ops.append(("copy_in", len(pairs)))
        super().copy_in(pairs)

    def prefill_pass(self, start, end, ids):
        assert start <= self.bench_upto or start == 0, "the prefix of this pass is not in the workbench"
        self.bench_upto = end
        self.ops.append(("prefill", start, end))
        super().prefill_pass(start, end, ids)

    def copy_out(self, pairs):
        assert pairs, "an empty copy-out"
        self.ops.append(("copy_out", len(pairs)))
        self.bench_upto = 0
        super().copy_out(pairs)

    def write_tables(self, tables):
        self.ops.append(("tables",))
        super().write_tables(tables)

    def decode_pass(self, steps):
        rows = [r for r, _, _ in steps]
        assert len(set(rows)) == len(rows)
        self.ops.append(("decode", len(steps)))
        return super().decode_pass(steps)


class Client:
    def __init__(self, sched):
        self.sched, self.out, self.done = sched, {}, {}
        self.cv = threading.Condition()

    def send(self, ids, max_new, **kw):
        req = None

        def emit(tok, fin):
            with self.cv:
                if tok is not None:
                    self.out.setdefault(req.rid, []).append(tok)
                else:
                    self.done[req.rid] = fin
                    self.cv.notify_all()

        req = Request(np.asarray(ids, dtype=np.int32), max_new, emit, **kw)
        self.sched.submit(req)
        return req

    def wait(self, *reqs, timeout=20):
        with self.cv:
            assert self.cv.wait_for(lambda: all(r.rid in self.done for r in reqs), timeout), "requests did not end"
        return [self.done[r.rid] for r in reqs]


def make(start=True, **kw):
    """``start=False``: the caller submits first and starts the device thread itself, so that what it asserts
    about the order of things does not depend on how fast requests arrive."""
    cfg = ServeConfig.load(time_scale=0.0, **kw)
    eng = CheckedEngine(cfg)
    sched = Scheduler(cfg, eng)
    if start:
        sched.start()
    return cfg, eng, sched, Client(sched)


def test_no_ttnn():
    """The serving loop imports neither ttnn nor torch (a fresh interpreter: other tests may have loaded them)."""
    code = (
        "import sys; import models.experimental.hy4_preview.fused.serve.server, "
        "models.experimental.hy4_preview.fused.serve.sim_policy; "
        "sys.exit(int('ttnn' in sys.modules or 'torch' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_block_chain_is_the_store_chain():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 120000, 3 * CHUNK + 77).astype(np.int32)
    ref = PrefixIndex().chain(ids.tolist())
    assert block_chain(ids) == ref
    longer = np.concatenate([ids, rng.integers(0, 120000, 5000).astype(np.int32)])
    assert block_chain(longer, reuse=ref, reuse_tokens=len(ids)) == PrefixIndex().chain(longer.tolist())
    changed = longer.copy()
    changed[CHUNK + 5] += 1  # shares one whole block only
    assert block_chain(changed, reuse=ref, reuse_tokens=CHUNK + 5) == PrefixIndex().chain(changed.tolist())


@pytest.mark.parametrize("policy", ["prefill_first", "decode_first", "ratio", "fill_rows"])
@pytest.mark.parametrize("queue", ["fifo", "srpt"])
def test_turns_of_several_conversations(policy, queue):
    cfg, eng, sched, client = make(policy=policy, queue=queue, kv_tokens=40 * FRAME, policy_k=3, max_wait_s=0.0)
    rng = np.random.default_rng(1)
    convs = [rng.integers(0, 120000, n).astype(np.int32) for n in (5000, 9000, 20000, 300, 13000)]
    first = [client.send(c, 5 + i) for i, c in enumerate(convs)]
    assert client.wait(*first) == ["length"] * 5
    for i, r in enumerate(first):
        assert len(client.out[r.rid]) == 5 + i and r.kind == "new" and r.restart == 0
        assert r.passes == -(-r.n // CHUNK)
    # the next turn: the previous prompt + new tokens (the generated tokens are not in it)
    convs = [np.concatenate([c, rng.integers(0, 120000, 700).astype(np.int32)]) for c in convs]
    second = [client.send(c, 3) for c in convs]
    assert client.wait(*second) == ["length"] * 5
    for c, r, f in zip(convs, second, first):
        if f.n >= CHUNK:
            assert r.kind == "continue" and r.key == f.key and r.shared == f.n
            assert r.restart == f.n // CHUNK * CHUNK and r.passes == -(-(r.n - r.restart) // CHUNK)
        else:  # nothing on the 4096 grid to find: a new conversation
            assert r.kind == "new"
    # a compaction: the prompt keeps one block and a bit of the conversation -> a fork of the stored one
    short = np.concatenate([convs[2][: CHUNK + 100], rng.integers(0, 120000, 900).astype(np.int32)])
    r = client.send(short, 2)
    client.wait(r)
    assert r.kind == "fork" and r.shared == CHUNK and r.restart == CHUNK and eng.count["copy_pool"] == 1
    # the same prompt again: everything is cached, no pass
    again = client.send(short, 2)
    client.wait(again)
    assert again.kind == "continue" and again.passes == 0 and again.shared == again.n
    sched.store.check()
    s = sched.stats()
    assert s["done"] == 12 and s["rows_bound"] == 0 and s["waiting_prefill"] == 0
    assert all(c.pins == 0 for c in sched.store.conversations.values())
    # trimmed: every conversation holds the frames of its prompt, not of what was generated
    for c in sched.store.conversations.values():
        assert len(c.frames) == -(-c.cached // FRAME)
    sched.stop()
    assert sched.fatal is None


def test_decode_contract_and_rows():
    cfg, eng, sched, client = make(start=False, rows=4, kv_tokens=64 * FRAME)
    seen = []
    orig = eng.decode_pass

    def spy(steps):
        seen.append(list(steps))
        return orig(steps)

    eng.decode_pass = spy
    rng = np.random.default_rng(2)
    reqs = [client.send(rng.integers(0, 120000, 4100 + 10 * i).astype(np.int32), 6) for i in range(7)]
    sched.start()
    client.wait(*reqs)
    assert max(len(s) for s in seen) == 4  # never more rows than the pass has
    per_row = {}
    for steps in seen:
        for row, tok, pos in steps:
            per_row.setdefault(row, []).append((tok, pos))
    first_steps = {(int(r.ids[-1]), r.n - 1) for r in reqs}
    starts = [s for v in per_row.values() for s in v if s in first_steps]
    assert len(starts) == 7  # each request's first step is its last prompt token at position n - 1
    for v in per_row.values():
        for (t0, p0), (t1, p1) in zip(v, v[1:]):
            assert p1 == p0 + 1 or (t1, p1) in first_steps
    assert sum(len(s) for s in seen) == 7 * 6
    sched.stop()
    assert sched.fatal is None


def test_pool_full_waits_and_evicts():
    cfg, eng, sched, client = make(kv_tokens=6 * FRAME)
    rng = np.random.default_rng(3)
    a = rng.integers(0, 120000, 2 * FRAME + 10).astype(np.int32)  # 3 frames each
    b = rng.integers(0, 120000, 2 * FRAME + 20).astype(np.int32)
    c = rng.integers(0, 120000, 2 * FRAME + 30).astype(np.int32)
    ra, rb = client.send(a, 4), client.send(b, 4)
    client.wait(ra, rb)
    rc = client.send(c, 4)  # evicts the least recently used: a
    client.wait(rc)
    assert sched.store.stats.evictions == 1 and not sched.store.conversation(ra.key).frames
    a2 = np.concatenate([a, rng.integers(0, 120000, 50).astype(np.int32)])
    r = client.send(a2, 4)  # a again: prefilled whole, counted as prefilled again
    client.wait(r)
    assert r.kind == "evicted" and r.restart == 0 and r.key == ra.key
    assert sched.store.stats.reprefill_tokens == len(a) // CHUNK * CHUNK
    sched.store.check()
    big = client.send(rng.integers(0, 120000, 7 * FRAME).astype(np.int32), 4)
    (answer,) = client.wait(big)  # larger than the pool: answered with an error, not queued for ever
    assert answer.startswith("error")
    sched.stop()
    assert sched.fatal is None


def test_row_quantum_shares_rows():
    cfg, eng, sched, client = make(start=False, rows=2, row_quantum=4, kv_tokens=64 * FRAME)
    rng = np.random.default_rng(4)
    reqs = [client.send(rng.integers(0, 120000, 4200).astype(np.int32), 40) for _ in range(5)]
    sched.start()
    client.wait(*reqs)
    assert all(len(client.out[r.rid]) == 40 for r in reqs)
    assert sched.stats()["rebinds"] > 0
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_srpt_puts_a_long_prefill_aside():
    cfg, eng, sched, client = make(queue="srpt", kv_tokens=64 * FRAME)
    rng = np.random.default_rng(5)
    long = client.send(rng.integers(0, 120000, 40 * CHUNK).astype(np.int32), 2)
    shorts = [client.send(rng.integers(0, 120000, 4200).astype(np.int32), 2) for _ in range(3)]
    client.wait(long, *shorts)
    assert long.passes == 40 and all(s.passes == 2 for s in shorts)
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_cancel():
    cfg, eng, sched, client = make(rows=1, kv_tokens=64 * FRAME)
    rng = np.random.default_rng(6)
    a = client.send(rng.integers(0, 120000, 4200).astype(np.int32), 200000)
    b = client.send(rng.integers(0, 120000, 4300).astype(np.int32), 3)
    sched.cancel(a)
    assert client.wait(a, b) == ["cancelled", "length"]
    sched.store.check()
    assert all(c.pins == 0 for c in sched.store.conversations.values())
    sched.stop()
    assert sched.fatal is None


def test_first_burst_then_oldest_first():
    cfg, eng, sched, client = make(start=False, rows=2, row_quantum=2, first_burst=3, kv_tokens=64 * FRAME)
    rng = np.random.default_rng(7)
    reqs = [client.send(rng.integers(0, 120000, 4200).astype(np.int32), 30) for _ in range(5)]
    sched.start()  # all five are there when the device thread starts
    client.wait(*reqs)
    assert all(len(client.out[r.rid]) == 30 for r in reqs)
    done = sorted(reqs, key=lambda r: r.t_done)
    # completion is in admission order (rows go to the oldest), yet every request had its first tokens before
    # the first of them ended
    assert [r.admit_seq for r in done] == sorted(r.admit_seq for r in reqs)
    last = max(reqs, key=lambda r: r.admit_seq)
    assert last.t_first < min(r.t_done for r in reqs) and sched.stats()["rebinds"] > 0
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_pool_is_capped_at_what_a_table_addresses():
    from models.experimental.hy4_preview.fused.kv_store.frames import LATENT, Geometry
    from models.experimental.hy4_preview.fused.serve.scheduler import max_pool_frames

    n = max_pool_frames()
    assert Geometry.pool(LATENT).frame_base(n - 1) < 2**32 - 1 <= Geometry.pool(LATENT).frame_base(n)
    cfg, eng, sched, client = make(start=False, kv_tokens=1e9)
    assert sched.store.num_frames == n
    sched.start()
    sched.stop()
