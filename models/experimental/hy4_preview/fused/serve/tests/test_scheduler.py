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


def test_restart_on_a_finer_grid():
    """ServeConfig(grid=) / an engine's ``grid``: a continued conversation restarts on the grid below its last kept
    row, so a turn that adds fewer tokens than a pass holds takes ONE pass wherever the previous prompt ended."""
    cfg, eng, sched, client = make(kv_tokens=40 * FRAME, grid=32)
    assert sched.grid == sched.store.grid == eng.grid == 32
    rng = np.random.default_rng(2)
    convs = [rng.integers(0, 120000, n).astype(np.int32) for n in (5000, 9000, 20000, 12200)]
    first = [client.send(c, 4) for c in convs]
    assert client.wait(*first) == ["length"] * 4
    assert all(r.restart == 0 and r.passes == -(-r.n // CHUNK) for r in first)
    convs = [np.concatenate([c, rng.integers(0, 120000, 700).astype(np.int32)]) for c in convs]
    second = [client.send(c, 3) for c in convs]
    assert client.wait(*second) == ["length"] * 4
    on_period = []
    for r, f in zip(second, first):
        assert r.kind == "continue" and r.key == f.key and r.shared == f.n
        # (the grid below the previous prompt's last row: that row is the first turn's decode pass's, never kept)
        assert r.restart == (f.n - 1) // 32 * 32 and r.passes == 1, (r.restart, r.passes)
        assert ("prefill", r.restart, r.n) in eng.ops
        on_period.append(-(-(r.n - f.n // CHUNK * CHUNK) // CHUNK))
    assert on_period == [1, 1, 2, 2]  # (what the same turns take when a pass starts on the 4,096 grid)
    # a turn longer than a pass: full passes from the restart, the last one shorter
    longer = np.concatenate([convs[0], rng.integers(0, 120000, 9000).astype(np.int32)])
    r = client.send(longer, 2)
    client.wait(r)
    start = (second[0].n - 1) // 32 * 32
    assert r.restart == start and r.passes == 3
    assert [op for op in eng.ops if op[0] == "prefill"][-3:] == [
        ("prefill", start, start + CHUNK),
        ("prefill", start + CHUNK, start + 2 * CHUNK),
        ("prefill", start + 2 * CHUNK, r.n),
    ]
    # a prompt that ends ON the grid, then a turn that keeps all of it: its last row is the one the first turn's
    # decode pass wrote, so the restart is one grid step below (never above a decode-written row)
    on_grid = rng.integers(0, 120000, 13 * 512).astype(np.int32)
    a = client.send(on_grid, 2)
    client.wait(a)
    b = client.send(np.concatenate([on_grid, rng.integers(0, 120000, 300).astype(np.int32)]), 2)
    client.wait(b)
    assert b.kind == "continue" and b.shared == a.n and b.restart == a.n - 32 and b.passes == 1
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_grid_set_while_serving():
    """Scheduler.set_grid (POST /admin/model?prefill_grid=): the store is cleared when nothing is served and the
    grid changes with the clear; before it the period, after it the new grid; a grid that is not a divisor of the
    chunk on the 32-row tile is refused and changes nothing."""
    import time as _time

    cfg, eng, sched, client = make(kv_tokens=40 * FRAME)
    assert sched.grid == sched.store.grid == eng.grid == CHUNK and sched.stats()["prefill_grid"] == CHUNK
    rng = np.random.default_rng(3)
    turns = lambda c: np.concatenate([c, rng.integers(0, 120000, 700).astype(np.int32)])
    a = rng.integers(0, 120000, 12200).astype(np.int32)
    r1 = client.send(a, 2)
    client.wait(r1)
    r2 = client.send(turns(a), 2)
    client.wait(r2)
    assert r2.kind == "continue" and r2.restart == 12200 // CHUNK * CHUNK and r2.passes == 2
    with pytest.raises(ValueError):
        sched.set_grid(1000)
    assert sched.grid == CHUNK and sched.stats().get("store_clears", 0) == 0
    sched.set_grid(512)
    deadline = _time.time() + 10
    while sched.grid != 512 and _time.time() < deadline:
        _time.sleep(0.01)
    assert sched.grid == sched.store.grid == eng.grid == 512 and sched.stats()["prefill_grid"] == 512
    assert sched.stats()["store_clears"] == 1 and not sched.store.conversations
    r3 = client.send(a, 2)  # (the store was cleared: a new conversation, from 0)
    client.wait(r3)
    assert r3.kind == "new" and r3.restart == 0
    r4 = client.send(turns(a), 2)
    client.wait(r4)
    assert r4.kind == "continue" and r4.restart == (12200 - 1) // 512 * 512 and r4.passes == 1
    assert ("prefill", r4.restart, r4.n) in eng.ops
    sched.set_grid(CHUNK)  # (and back)
    deadline = _time.time() + 10
    while sched.grid != CHUNK and _time.time() < deadline:
        _time.sleep(0.01)
    assert sched.grid == sched.store.grid == eng.grid == CHUNK and sched.stats()["store_clears"] == 2
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_work_area_only_when_asked():
    """stats()["work_area"]: the engine's work-area books (BoardEngine.work_area: the host's allocator books). The
    build's answer until somebody asks; ask_work_area has the loop's thread read them once, between two device calls;
    an engine without them has no such field and nothing to ask."""
    import threading
    import time as _time

    cfg, eng, sched, client = make(kv_tokens=40 * FRAME)
    assert "work_area" not in sched.stats()
    sched.ask_work_area()  # (the emulated engine has none: nothing is asked)
    assert not sched._work_area_asked
    sched.stop()

    class WithBooks(CheckedEngine):
        work_area_built = {"when": "build", "stack": {"buffers": 0}, "decode_captures": None}

        def __init__(self, cfg):
            super().__init__(cfg)
            self.asked = []

        def work_area(self, when="asked"):
            self.asked.append((when, threading.current_thread()))
            return {"when": when, "stack": {"buffers": len(self.asked) - 1}, "decode_captures": None}

    cfg = ServeConfig.load(time_scale=0.0, kv_tokens=40 * FRAME)
    eng = WithBooks(cfg)
    sched = Scheduler(cfg, eng)
    sched.start()
    client = Client(sched)
    assert sched.stats()["work_area"] == dict(WithBooks.work_area_built, pending=False)
    rng = np.random.default_rng(5)
    r1 = client.send(rng.integers(0, 120000, 5000).astype(np.int32), 4)
    client.wait(r1)
    assert not eng.asked and sched.stats()["work_area"]["when"] == "build"  # (serving alone reads nothing)
    sched.ask_work_area()
    deadline = _time.time() + 10
    while sched.stats()["work_area"]["pending"] and _time.time() < deadline:
        _time.sleep(0.01)
    got = sched.stats()["work_area"]
    assert got == {"when": "asked", "stack": {"buffers": 0}, "decode_captures": None, "pending": False}
    assert [w for w, _ in eng.asked] == ["asked"] and eng.asked[0][1] is sched.thread  # (in the device's thread)
    r2 = client.send(rng.integers(0, 120000, 3000).astype(np.int32), 4)
    client.wait(r2)
    assert len(eng.asked) == 1
    eng.work_area = lambda when="asked": (_ for _ in ()).throw(RuntimeError("books"))
    sched.ask_work_area()
    deadline = _time.time() + 10
    while sched.stats()["work_area"]["pending"] and _time.time() < deadline:
        _time.sleep(0.01)
    assert "books" in sched.stats()["work_area"]["error"]
    r3 = client.send(rng.integers(0, 120000, 3000).astype(np.int32), 2)  # (the loop goes on)
    client.wait(r3)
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


# ---------------------------------------------------------------------------------------------------------------
# Verify blocks (fused/mtp): several rows of a pass for one conversation, several tokens a pass
# ---------------------------------------------------------------------------------------------------------------
class CheckedBlocks(CheckedEngine):
    """The block contract asserted on every pass: rows disjoint and within the pass, a block's rows = 1 + its drafts
    and at most max_block, every row of a block bound to the block's conversation by the tables written last, a
    conversation's blocks at consecutive positions by what the pass before committed, its first block one row."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks_seen, self.next_at, self.tables = [], {}, None

    def write_tables(self, tables):
        self.tables = tables
        super().write_tables(tables)

    def decode_blocks(self, blocks):
        rows = [r for b in blocks for r in b.rows]
        assert len(set(rows)) == len(rows) <= self.rows
        by_first = {v[0]: (slot, v) for slot, v in self.tables["blocks"].items()}
        for b in blocks:
            assert 1 <= len(b.rows) == 1 + len(b.drafts) <= self.max_block
            slot, dealt = by_first[b.rows[0]]
            assert b.rows == dealt[: len(b.rows)], "a block's rows are the first of what the layout dealt it"
            frames = self.tables["frames"][slot]
            assert frames and all(self.tables["frames_by_row"][r] == frames for r in dealt)
            assert (b.position + len(b.rows)) <= len(frames) * FRAME, "a row above the conversation's frames"
            # (by the conversation's slot AND position: two conversations of a test may pass the same position, and
            # an entry left when blocks were switched off must not meet the other conversation later)
            if (slot, b.position) in self.next_at:  # the conversation goes on where the pass before left it
                assert self.next_at.pop((slot, b.position)) == b.token
            else:
                assert len(b.rows) == 1, "a conversation's first block has no draft"
        out = super().decode_blocks(blocks)
        for b, res in zip(blocks, out):
            self.next_at[(by_first[b.rows[0]][0], b.position + len(res.tokens))] = res.tokens[-1]
        self.blocks_seen.append([(b, res) for b, res in zip(blocks, out)])
        self.ops.append(("blocks", len(rows)))
        return out


def make_blocks(start=True, eos_id=None, **kw):
    cfg = ServeConfig.load(time_scale=0.0, pass_rows=True, **kw)
    eng = CheckedBlocks(cfg)
    sched = Scheduler(cfg, eng, eos_id=eos_id)
    if start:
        sched.start()
    return cfg, eng, sched, Client(sched)


@pytest.mark.parametrize(
    "rows, block_max, rule",
    [(8, 2, "equal"), (8, 4, "equal"), (16, 2, "equal"), (16, 4, "equal"), (8, 4, "short"), (16, 4, "short"), (8, 2, "young"), (16, 4, "young")],
)
def test_blocks_tokens_and_contract(rows, block_max, rule):
    cfg, eng, sched, client = make_blocks(start=False, rows=rows, block_max=block_max, block_rule=rule, kv_tokens=64 * FRAME)
    rng = np.random.default_rng(8)
    wants = [37, 5, 64, 1, 2, 50, 23, 41, 3, 60, 17]
    reqs = [client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), m, ignore_eos=True) for i, m in enumerate(wants)]
    sched.start()
    assert client.wait(*reqs) == ["length"] * len(reqs)
    for r, m in zip(reqs, wants):  # exactly the tokens asked for, whatever a block committed beyond them
        assert r.generated == m == len(client.out[r.rid])
        assert r.passes_decode <= m
    for pass_ in eng.blocks_seen:  # no row above the last position a request may write
        for b, res in pass_:
            owner = [r for r in reqs if r.n - 1 <= b.position < r.n - 1 + r.max_new]
            assert len(owner) == 1 and b.position + len(b.rows) <= owner[0].n + owner[0].max_new
    s = sched.stats()
    assert s["rows_served"] == eng.rows_in_passes == sum(n for op, n in [o for o in eng.ops if o[0] == "blocks"])
    assert s["draft_rows"] > 0 and 0 < s["drafts_accepted"] <= s["draft_rows"]
    assert max(len(b.rows) for p in eng.blocks_seen for b, _ in p) == block_max
    assert s["tokens"] == sum(wants) and s["decode_passes"] < sum(wants)  # several tokens a pass
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_blocks_stop_inside_a_block():
    """The stop token ends a request in the middle of a block: nothing behind it reaches the client."""
    eos = 1005  # one of the emulated engine's filler ids
    cfg, eng, sched, client = make_blocks(start=False, eos_id=eos, rows=8, block_max=4, kv_tokens=64 * FRAME)
    rng = np.random.default_rng(9)
    reqs = [client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), 400) for i in range(3)]
    keep = client.send(rng.integers(0, 120000, 5300).astype(np.int32), 30, ignore_eos=True)
    sched.start()
    answers = client.wait(*reqs, keep)
    assert answers[:3] == ["stop"] * 3 and answers[3] == "length"
    for r in reqs:
        assert eos not in client.out.get(r.rid, []) and r.generated == len(client.out.get(r.rid, [])) + 1 < 400
    assert len(client.out[keep.rid]) == 30
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


@pytest.mark.parametrize(
    "rows, block_max, users, want",
    [(8, 2, 4, [2, 2, 2, 2]), (8, 4, 3, [3, 3, 2]), (8, 4, 2, [4, 4]), (8, 2, 8, [1] * 8), (8, 4, 5, [2, 2, 2, 1, 1])],
)
def test_layout_deals_equal_blocks_first(rows, block_max, users, want):
    """The rows of a pass: every request one, then the further rows one at a time to the smallest block, as long as
    a row raises the pass's tokens a second (on the 8-row program every spare row does, at the measured costs)."""
    cfg, eng, sched, client = make_blocks(start=False, rows=rows, block_max=block_max, kv_tokens=64 * FRAME)
    rng = np.random.default_rng(10)
    reqs = [client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), 200, ignore_eos=True) for i in range(users)]
    sched.start()
    client.wait(*reqs)
    full = [p for p in eng.blocks_seen if len(p) == users and all(len(b.drafts) + 1 >= 1 for b, _ in p)]
    widths = sorted((len(b.rows) for b, _ in max(full, key=lambda p: sum(len(b.rows) for b, _ in p))), reverse=True)
    assert widths == want, widths
    sched.stop()
    assert sched.fatal is None


def test_layout_weighs_a_row_against_the_pass():
    """On the 16-row program a row above 8 costs every row of the pass time: the layout stops where a further row
    would lower the pass's tokens a second; blocks differ by one row at most."""
    from models.experimental.hy4_preview.fused.serve.config import accept_ge

    cfg, eng, sched, client = make_blocks(start=False, rows=16, block_max=4, kv_tokens=64 * FRAME)
    ge = accept_ge(cfg.accept)
    for users in range(1, 13):
        sched.rows = [None] * cfg.rows
        fake = [type("R", (), {"row": i, "max_new": 100, "generated": 0})() for i in range(users)]
        for i, r in enumerate(fake):
            sched.rows[i] = r
        sched._layout()
        widths = [r.width for r in fake]
        live = sum(widths)
        assert live <= 16 and max(widths) - min(widths) <= 1 and max(widths) <= 4
        assert [row for r in fake for row in r.block_rows] == list(range(live))  # consecutive from row 0
        rate = lambda w: (len(w) + sum(sum(ge[: x - 1]) for x in w)) / (
            cfg.decode_cost(sum(w)) + cfg.draft_pass_s  # (the tail is in every pass: draft_always)
        )
        if live < 16 and min(widths) < 4:  # one more row on the smallest block would not have paid
            more = sorted(widths)
            more[0] += 1
            assert rate(more) <= rate(widths) + 1e-12, (users, widths)
        assert rate(widths) >= rate([1] * users) - 1e-12


def test_block_max_changed_while_serving():
    """set_block_max between passes: the requests in decode go on, one row a conversation or in blocks, and every
    request gets exactly its tokens."""
    import time

    cfg, eng, sched, client = make_blocks(start=False, rows=8, block_max=4, kv_tokens=64 * FRAME)
    sched.set_block_max(1)
    rng = np.random.default_rng(13)
    asked = 30000
    reqs = [client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), asked, ignore_eos=True) for i in range(2)]
    sched.start()
    seen = lambda: len(eng.blocks_seen)

    def wait(cond):
        for _ in range(200000):
            if cond():
                return
            time.sleep(0.0005)
        raise AssertionError("the loop did not get there")

    wait(lambda: min(r.generated for r in reqs) >= 50)
    assert seen() == 0 and sched.block_max == 1  # one row a conversation so far
    sched.set_block_max(4)
    wait(lambda: seen() >= 50)
    sched.set_block_max(1)
    wait(lambda: sched.block_max == 1)
    mark, at = seen(), min(r.generated for r in reqs)
    wait(lambda: min(r.generated for r in reqs) >= at + 50)
    assert seen() == mark
    sched.set_block_max(2)
    assert client.wait(*reqs) == ["length"] * 2
    assert all(r.generated == asked == len(client.out[r.rid]) for r in reqs)
    assert max(len(b.rows) for p in eng.blocks_seen[:mark] for b, _ in p) == 4
    assert seen() > mark and max(len(b.rows) for p in eng.blocks_seen[mark:] for b, _ in p) == 2
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


class WatchedPrefill(CheckedEngine):
    """Asserts the two rules every policy runs under (policy.Capped) at each prefill pass, from the scheduler's own
    state: no prefilled request waits beside a free row; at most ``cap`` prefill passes in a row while a request
    is bound or ready."""

    sched = None
    run = run_max = run_max_idle = idle_run = 0

    def prefill_pass(self, start, end, ids):
        s = self.sched
        bound, ready = sum(r is not None for r in s.rows), len(s.ready)
        assert not (ready and bound < s.cfg.rows), f"a prefill pass while {ready} prefilled requests wait beside {s.cfg.rows - bound} free rows"
        if bound or ready:
            self.run += 1
            self.run_max = max(self.run_max, self.run)
            assert self.run <= s.cfg.prefill_cap, f"{self.run} prefill passes in a row while {bound} rows decode"
            self.idle_run = 0
        else:  # (nothing can decode: nothing to put between two prefill passes)
            self.idle_run += 1
            self.run_max_idle = max(self.run_max_idle, self.idle_run)
        super().prefill_pass(start, end, ids)

    def decode_pass(self, steps):
        self.run = self.idle_run = 0
        return super().decode_pass(steps)

    def decode_blocks(self, blocks):
        self.run = self.idle_run = 0
        return super().decode_blocks(blocks)


# The warm-up of the AgentX client as the server saw it in the life that hung in it (g50e_serve_r7, run B, 23:53 UTC):
# seven NEW prompts at once, one output token each (the client warms the server's cache), then their next turns.
R7B_WARMUP = [65766, 49110, 100189, 165396, 190676, 315372, 433792]


@pytest.mark.parametrize(
    "policy, k, wait, cap",
    [("few_rows", 2, 0.0, 8), ("decode_first", 4, 0.0, 8), ("few_rows", 2, 5.0, 4), ("ratio", 4, 2.0, 8), ("prefill_first", 0, 0.0, 6),
     ("guard", 256, 0.0, 8)],
)  # fmt: skip
def test_no_policy_runs_prefill_only(policy, k, wait, cap):
    """r7's run B arrival pattern under every policy (max_wait_s 0: the "or after W seconds" clause true all the time,
    as it was in the warm-up), with two requests decoding beside it: never more than the cap of prefill passes in a
    row while something can decode, never a prefilled request waiting beside a free row; every request served."""
    cfg = ServeConfig.load(time_scale=0.0, policy=policy, policy_k=k, max_wait_s=wait, prefill_cap=cap, kv_tokens=400 * FRAME)
    eng = WatchedPrefill(cfg)
    sched = Scheduler(cfg, eng)
    eng.sched = sched
    client = Client(sched)
    rng = np.random.default_rng(17)
    new = lambda n: rng.integers(0, 120000, n).astype(np.int32)
    long_ = [client.send(new(9000 + 500 * i), 3000, ignore_eos=True) for i in range(2)]  # (decoding all the while)
    warm = [client.send(new(n), 1, ignore_eos=True) for n in R7B_WARMUP]
    sched.start()
    assert client.wait(*warm) == ["length"] * len(warm)
    turns = [client.send(np.concatenate([r.ids, new(700)]), 1, ignore_eos=True) for r in warm[:3]]
    assert client.wait(*turns, *long_) == ["length"] * 5
    assert all(len(client.out[r.rid]) == r.max_new for r in warm + turns + long_)
    assert 1 <= eng.run_max <= cap and sched.stats()["prefill_passes"] >= sum(-(-n // 4096) for n in R7B_WARMUP)
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_few_rows_policy():
    """few_rows: a prefill pass only while at most N conversations decode, or once the oldest request has waited W."""
    from models.experimental.hy4_preview.fused.serve import policy as pol

    p = pol.make("few_rows", 2, 5.0)
    view = lambda **kw: pol.View(**{**dict(prefill_waiting=1, oldest_wait_s=0.0, rows_active=0, rows_free=8, ready=0, decode_since_prefill=0), **kw})
    assert p.choose(view(rows_active=0)) == pol.PREFILL and p.choose(view(rows_active=2)) == pol.PREFILL
    assert p.choose(view(rows_active=3)) == pol.DECODE and p.choose(view(rows_active=3, oldest_wait_s=5.0)) == pol.PREFILL
    assert p.choose(view(prefill_waiting=0, rows_active=3)) == pol.DECODE and p.choose(view(prefill_waiting=0)) == pol.IDLE
    assert pol.make("few_rows", 0, 2.0).choose(view(rows_active=1)) == pol.DECODE  # (0 rows: decode first)
    cfg, eng, sched, client = make(kv_tokens=64 * FRAME, policy="few_rows", policy_k=2, max_wait_s=5.0)
    rng = np.random.default_rng(16)
    reqs = [client.send(rng.integers(0, 120000, 9000 + 100 * i).astype(np.int32), 40, ignore_eos=True) for i in range(10)]
    assert client.wait(*reqs) == ["length"] * 10 and all(len(client.out[r.rid]) == 40 for r in reqs)
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_policy_changed_while_serving():
    """set_policy between passes: the loop goes on with the new rule (decode first: while a row decodes a waiting
    prefill is held back, at most max_wait_s), every request gets its tokens."""
    import time

    cfg, eng, sched, client = make(kv_tokens=64 * FRAME, policy="ratio", policy_k=4)
    assert sched.policy.describe().startswith("ratio")
    rng = np.random.default_rng(15)
    first = [client.send(rng.integers(0, 120000, 9000).astype(np.int32), 30, ignore_eos=True) for _ in range(3)]
    assert client.wait(*first) == ["length"] * 3
    sched.set_policy("decode_first", max_wait_s=0.5)
    for _ in range(4000):
        if sched.policy.describe().startswith("decode_first"):
            break
        time.sleep(0.001)
    assert sched.policy.describe().startswith("decode_first(max_wait 0.5 s)")
    second = [client.send(rng.integers(0, 120000, 9000).astype(np.int32), 30, ignore_eos=True) for _ in range(5)]
    assert client.wait(*second) == ["length"] * 5
    assert all(len(client.out[r.rid]) == 30 for r in first + second)
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_clear_store_between_two_measurements():
    """clear_store: once nothing is served every conversation is forgotten: the same prompt is new again."""
    import time

    cfg, eng, sched, client = make(kv_tokens=16 * FRAME)
    rng = np.random.default_rng(14)
    ids = rng.integers(0, 120000, 9000).astype(np.int32)
    a = client.send(ids, 5)
    client.wait(a)
    b = client.send(ids, 5)
    client.wait(b)
    assert (a.kind, b.kind, b.passes) == ("new", "continue", 0) and sched.stats()["kv_conversations"] == 1
    sched.clear_store()
    for _ in range(4000):
        if sched.stats()["kv_conversations"] == 0:
            break
        time.sleep(0.001)
    assert sched.stats()["kv_conversations"] == 0 and sched.stats()["kv_used_tokens"] == 0
    c = client.send(ids, 5)
    client.wait(c)
    assert (c.kind, c.passes) == ("new", 3)
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_layout_by_length():
    """The rules that weigh a row by the request: "short" (1 / output limit) and "young" (1 / (128 + tokens so far))
    give the rows to the requests with the fewest tokens; a long one keeps one row where a further row would cost
    the short ones more than it gives; with equal lengths both are the equal rule."""
    from models.experimental.hy4_preview.fused.serve import policy as pol
    from models.experimental.hy4_preview.fused.serve.config import accept_ge

    ge = accept_ge("agentx")
    for rows in (8, 16):
        cfg = ServeConfig.load(rows=rows, block_max=4, pass_rows=True)
        deal = lambda users, weights, bm=4: pol.deal_rows(users, rows, bm, ge, cfg.decode_cost, cfg.draft_pass_s, 0, weights)
        short = pol.block_weights("short", [30, 2000, 30], [0, 0, 0])
        assert deal(3, short) == ([4, 1, 3] if rows == 8 else [4, 1, 4])
        young = pol.block_weights("young", [4000] * 3, [5, 3000, 40])
        assert deal(3, young) == ([4, 1, 3] if rows == 8 else [4, 1, 4])
        assert pol.block_weights("equal", [30, 2000], [0, 0]) is None
        for users in range(1, 9):
            assert deal(users, [1 / 300] * users) == deal(users, None)
    # through the scheduler: the short request's block is the deep one while both decode
    cfg, eng, sched, client = make_blocks(start=False, rows=8, block_max=4, block_rule="short", kv_tokens=64 * FRAME)
    rng = np.random.default_rng(12)
    long_ = client.send(rng.integers(0, 120000, 4100).astype(np.int32), 3000, ignore_eos=True)
    short_ = client.send(rng.integers(0, 120000, 4400).astype(np.int32), 60, ignore_eos=True)
    sched.start()
    assert client.wait(long_, short_) == ["length"] * 2
    both = [p for p in eng.blocks_seen if len(p) == 2]
    assert both and all(p[0][0].position < 4399 <= p[1][0].position for p in both)  # the long one first (slot 0)
    assert max(len(p[0][0].rows) for p in both) == 1 and max(len(p[1][0].rows) for p in both) == 4
    assert max(len(b.rows) for p in eng.blocks_seen if len(p) == 1 for b, _ in p) == 4  # alone, the long one has the rows
    sched.stop()
    assert sched.fatal is None


def test_drawn_acceptance_is_the_measured_histogram():
    from models.experimental.hy4_preview.fused.serve.config import ACCEPT_HIST
    from models.experimental.hy4_preview.fused.serve.engine import Block

    cfg = ServeConfig.load(time_scale=0.0, rows=16, block_max=4, pass_rows=True)
    eng = EmulatedEngine(cfg, filler_ids=list(range(1000, 1100)))
    got = [0, 0, 0, 0]
    for _ in range(4000):
        (res,) = eng.decode_blocks([Block((0, 1, 2, 3), 7, 100, (1, 2, 3), 3)])
        got[res.accepted] += 1
        assert len(res.tokens) == res.accepted + 1 and len(res.drafts) == 3
    hist = ACCEPT_HIST[cfg.accept]
    for a in range(4):
        assert abs(got[a] / 4000 - hist[a] / sum(hist)) < 0.03, (got, hist)
    (res,) = eng.decode_blocks([Block((0, 1), 7, 100, (1,))])  # a block of one draft accepts at most one
    assert res.accepted <= 1 and res.drafts == ()  # it wanted no drafts: none come back
    # the draft pass is charged only behind a pass in which a block wants drafts
    spent = []
    eng._spend = lambda kind, seconds: spent.append(seconds)
    eng.decode_blocks([Block((0,), 7, 100), Block((1,), 7, 100)])
    eng.decode_blocks([Block((0,), 7, 100, (), 1), Block((1,), 7, 100)])
    assert cfg.draft_always and spent == [cfg.decode_cost(2) + cfg.draft_pass_s] * 2  # (the tail is in every pass)
    eng2 = EmulatedEngine(ServeConfig.load(time_scale=0.0, rows=16, block_max=4, pass_rows=True, draft_always=False))
    spent.clear()
    eng2._spend = lambda kind, seconds: spent.append(seconds)
    eng2.decode_blocks([Block((0,), 7, 100), Block((1,), 7, 100)])
    eng2.decode_blocks([Block((0,), 7, 100, (), 1), Block((1,), 7, 100)])
    assert spent == [cfg.decode_cost(2), cfg.decode_cost(2) + cfg.draft_pass_s]


def test_rate_rule_takes_a_row_only_while_it_pays():
    """block_rule "rate" (policy.deal_rows_rate): with a pass that costs the same whatever its rows every row that has
    a draft is taken, equal blocks first; with a pass that follows its rows a row is taken only while its expected
    tokens per millisecond beat the block's own ("rate") or the whole pass's ("rate_whole")."""
    from models.experimental.hy4_preview.fused.serve import policy as pol

    ge = (0.825, 0.566, 0.330)
    flat = lambda n: 0.03135
    assert pol.deal_rows_rate(1, 8, 4, ge, flat) == [4]
    assert pol.deal_rows_rate(2, 8, 4, ge, flat) == [4, 4]
    assert pol.deal_rows_rate(3, 8, 4, ge, flat) == [3, 3, 2]
    assert pol.deal_rows_rate(5, 8, 4, ge, flat) == [2, 2, 2, 1, 1]
    assert pol.deal_rows_rate(5, 8, 4, ge, flat, rotate=3) == [2, 1, 1, 2, 2]
    assert pol.deal_rows_rate(8, 8, 4, ge, flat) == [1] * 8 and pol.deal_rows_rate(0, 8, 4, ge, flat) == []
    steep = lambda n: 0.005 + 0.004 * n  # a row costs 4 ms: the third draft (0.33 tokens) does not pay alone
    assert pol.deal_rows_rate(1, 8, 4, ge, steep) == [3]
    assert pol.deal_rows_rate(2, 8, 4, ge, steep, whole=True) == [2, 2]
    for cost in (flat, steep):
        for users in range(1, 9):
            for whole in (False, True):
                w = pol.deal_rows_rate(users, 8, 4, ge, cost, whole=whole)
                assert len(w) == users and sum(w) <= 8 and all(1 <= x <= 4 for x in w)
    cfg = ServeConfig.load(rows=8, pass_a_s=0.0097, pass_b_s=0.0027, pass_host_s=0.002)
    assert abs(cfg.decode_cost(5) - (0.002 + 0.0097 + 5 * 0.0027)) < 1e-12
    # through the scheduler: the rule's layout, and the passes counted by (conversations, rows in use)
    cfg, eng, sched, client = make_blocks(start=False, rows=8, block_max=4, block_rule="rate", kv_tokens=64 * FRAME)
    rng = np.random.default_rng(3)
    reqs = [client.send(rng.integers(0, 120000, 4100 + 200 * i).astype(np.int32), m, ignore_eos=True) for i, m in enumerate((300, 40, 300))]
    sched.start()
    assert client.wait(*reqs) == ["length"] * 3
    s = sched.stats()
    joint = s["passes_by_users_rows"]
    assert sum(v[0] for v in joint.values()) == s["decode_passes"] and sum(v[2] for v in joint.values()) >= s["tokens"]
    assert sum(int(k.split("x")[1]) * v[0] for k, v in joint.items()) == s["rows_served"]
    three = [p for p in eng.blocks_seen if len(p) == 3]
    assert three and max(sum(len(b.rows) for b, _ in p) for p in three) == 8  # 3 + 3 + 2 once every block has drafts
    assert max(len(b.rows) for p in three for b, _ in p) == 3
    sched.stop()
    assert sched.fatal is None


def test_simulator_reports_both_client_figures():
    """sim_blocks.BlockSim: the client's two figures (per user and E2E) and the first-token median of a run; a short
    prefill pass for a small delta (cfg.prefill_short_tokens / prefill_short_s) lowers the first-token time and
    raises E2E; the passes by (conversations, rows in use) add up."""
    import os
    from pathlib import Path

    run = Path("/mnt/data/zni/hy4/serve_runs/g50e_r4_fast")
    if not (run / "agentx" / "profile_export.jsonl").exists():
        pytest.skip("the recorded workload is not on this host")
    from models.experimental.hy4_preview.fused.serve import sim_blocks as SB

    reqs, trees = SB.load(run)
    base = dict(rows=8, block_max=4, pass_a_s=0.0314, pass_host_s=0.0085, prefill_pass_s=0.96, prefill_per_token_s=0.0,
                prefill_per_context_token_s=0.0, kv_tokens=391 * FRAME, policy="ratio", policy_k=4, prefill_cap=8, draft_pass_s=0.0)  # fmt: skip
    out = {}
    for name, over in (("today", {}), ("short", dict(prefill_short_tokens=2048, prefill_short_s=0.25))):
        cfg = ServeConfig.load(**base, **over)
        sim = SB.BlockSim(reqs, trees, cfg, 8, 930.0, hold_truncated=True, stop_arrivals_at=900.0, verify=4)
        r = out[name] = sim.run()
        assert r["per_user_avg"] > r["e2e_avg"] > 0 and r["ttft_p50"] > 0
        assert sum(r["passes_by_users_rows"].values()) == r["decode_passes"]
    assert out["today"]["short_prefills"] == 0 and out["short"]["short_prefills"] > 20
    assert out["short"]["ttft_p50"] < out["today"]["ttft_p50"] and out["short"]["e2e_avg"] > out["today"]["e2e_avg"]


def test_guard_policy():
    """guard: a prefill pass whenever one is wanted unless a SHORT answer is decoding (output limit <= k tokens), and
    then at most max_wait_s later; the scheduler's view carries every bound request's limit and tokens so far."""
    from models.experimental.hy4_preview.fused.serve import policy as pol

    view = lambda **kw: pol.View(**{**dict(prefill_waiting=1, oldest_wait_s=0.0, rows_active=2, rows_free=6, ready=0, decode_since_prefill=0), **kw})
    p = pol.make("guard", 256, 2.0)
    assert p.choose(view(decoding=((4000, 10), (900, 800)))) == pol.PREFILL  # only long answers decode
    assert p.choose(view(decoding=((4000, 10), (120, 3)))) == pol.DECODE  # a short one is decoding
    assert p.choose(view(decoding=((120, 3),), oldest_wait_s=2.5)) == pol.PREFILL  # it has waited long enough
    assert p.choose(view(decoding=(), rows_active=0)) == pol.PREFILL and p.choose(view(prefill_waiting=0, decoding=((120, 3),))) == pol.DECODE
    assert p.choose(view(decoding=((120, 3),), unbound=1)) == pol.DECODE  # (the two rules over every policy)
    assert "256" in p.describe()
    cfg, eng, sched, client = make(start=False, kv_tokens=64 * FRAME, policy="guard", policy_k=256, max_wait_s=30.0)
    seen = []
    inner = sched.policy.choose
    sched.policy.choose = lambda v: (seen.append((v.decoding, v.prefill_waiting)), inner(v))[1]
    rng = np.random.default_rng(21)
    new = lambda n: rng.integers(0, 120000, n).astype(np.int32)
    short_ = client.send(new(4000), 40, ignore_eos=True)
    sched.start()
    late = client.send(new(9000), 5, ignore_eos=True)
    assert client.wait(short_, late) == ["length"] * 2
    assert any(d and d[0][0] == 40 for d, _ in seen)
    sched.stop()
    assert sched.fatal is None


def test_sjf_queue_takes_the_shortest_job():
    """queue "sjf": the request with the least work left to its last token gets the next prefill pass (its passes
    and its answer together); "srpt" looks at the passes alone, "fifo" at the arrival."""
    from types import SimpleNamespace as NS

    from models.experimental.hy4_preview.fused.serve import policy as pol

    q = [NS(passes_left=1, max_new=4000, admit_seq=1), NS(passes_left=2, max_new=20, admit_seq=2), NS(passes_left=1, max_new=40, admit_seq=3)]
    assert pol.pick_prefill(q, "fifo") is q[0] and pol.pick_prefill(q, "srpt") is q[0] and pol.pick_prefill(q, "sjf") is q[2]
    assert pol.pick_prefill(q[:2], "sjf") is q[1]  # two passes and 20 tokens are less work than one pass and 4,000
    cfg, eng, sched, client = make(start=False, kv_tokens=64 * FRAME, policy="prefill_first", queue="sjf")
    rng = np.random.default_rng(31)
    new = lambda n: rng.integers(0, 120000, n).astype(np.int32)
    long_ = client.send(new(4000), 900, ignore_eos=True)
    short_ = client.send(new(4000), 8, ignore_eos=True)
    sched.start()
    assert client.wait(long_, short_) == ["length"] * 2
    assert short_.t_pf_start < long_.t_pf_start
    assert sched.queue == "sjf" and sched.stats()["queue"] == "sjf"
    sched.set_policy("ratio", 4, 2.0, queue="fifo")
    assert sched.queue == "fifo"
    sched.stop()
    assert sched.fatal is None


def test_spin_wait_learns_the_pass_and_probes_again():
    """spin_wait.SpinWait: the first pass with a number of live rows is a probe (no spin); the passes behind it spin
    for a share of the shortest probed wait less a margin; one pass in probe_every sleeps again; a spin that outlasts
    its pass makes the next pass a probe; other row counts have estimates of their own."""
    from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

    s = SpinWait(share=0.9, margin_s=0.001, probe_every=4, keep=3)
    assert s.target(8) == 0.0
    s.note(8, 0.040)
    t = s.target(8)
    assert abs(t - (0.9 * 0.040 - 0.001)) < 1e-9
    s.note(8, 0.0405)
    assert s.target(4) == 0.0  # (another row count: its own probe)
    s.note(4, 0.030)
    for _ in range(3):
        assert s.target(8) > 0
        s.note(8, 0.0401)
    assert s.target(8) == 0.0  # the fifth pass since the probe: a probe
    s.note(8, 0.036)
    assert abs(s.target(8) - (0.9 * 0.036 - 0.001)) < 1e-9  # the shortest of the probes kept
    s.note(8, 0.9 * 0.036 - 0.001 + 0.0002)  # the read came back at once: the pass was over inside the spin
    assert s.over == 1 and s.target(8) == 0.0
    s.note(8, 0.020)
    assert abs(s.target(8) - (0.9 * 0.020 - 0.001)) < 1e-9
    snap = s.snapshot()
    assert snap["spin probes (passes that slept)"][1] == s.probes == 4 and snap["spins longer than their pass"][1] == 1
    assert SpinWait(share=0.5, margin_s=1.0).target(8) == 0.0


def test_spin_wait_tracks_the_pass():
    """SpinWait(track=True): after a probe the spin starts inside the pass and moves towards the pass's end by half
    of what the read still waited beyond the aim; a pass that ended inside its spin takes the back-off off; the
    spin settles about aim_s before the end of a steady pass and follows a pass that gets longer or shorter."""
    from models.experimental.hy4_preview.fused.serve.spin_wait import SpinWait

    s = SpinWait(share=0.9, margin_s=0.001, track=True, aim_s=0.0005, gain=0.5, back_off_s=0.001, at_once_s=0.00025)
    assert s.target(8) == 0.0
    s.note(8, 0.035)
    spin = s.target(8)
    assert abs(spin - (0.9 * 0.035 - 0.001)) < 1e-9
    for _ in range(30):  # a steady pass of 35 ms
        s.note(8, 0.035)
        spin = s.target(8)
    assert 0.0340 < spin < 0.0346 and s.over == 0  # about 0.5 ms left
    for _ in range(30):  # the pass gets shorter: 33 ms (the read then returns at once: back off, then settle)
        s.note(8, max(0.033, spin + 0.0002))
        spin = s.target(8)
    assert 0.0318 < spin < 0.0327 and s.over >= 1
    for _ in range(30):  # and longer again: 36 ms
        s.note(8, 0.036)
        spin = s.target(8)
    assert 0.0350 < spin < 0.0356
    assert s.target(4) == 0.0  # another row count starts with its own probe


def test_pass_log_names_every_device_call_of_a_prefill_pass():
    """``Scheduler.pass_log``: one line BEFORE every device call of a prefill pass (the pass itself and the copies
    around it) with the positions and the pass's ordinals, so a call that never returns is the file's last line."""
    import io

    cfg, eng, sched, client = make(start=False, kv_tokens=64 * FRAME, policy="prefill_first")
    sched.pass_log = log = io.StringIO()
    rng = np.random.default_rng(33)
    r = client.send(rng.integers(0, 120000, 2 * cfg.chunk + 100).astype(np.int32), 4, ignore_eos=True)
    sched.start()
    assert client.wait(r) == ["length"]
    sched.stop()
    assert sched.fatal is None
    lines = log.getvalue().splitlines()
    passes = [l for l in lines if " prefill rid " in l]
    assert len(passes) == 3 == sched.stats()["prefill_passes"]
    assert f"positions 0 .. {cfg.chunk} of {2 * cfg.chunk + 100}" in passes[0] and "prefill pass 1 since the last decode pass, 1 since ready" in passes[0]
    assert f"positions {2 * cfg.chunk} .. {2 * cfg.chunk + 100}" in passes[2] and "prefill pass 3 since the last decode pass, 3 since ready" in passes[2]
    assert any(" copy_out rid " in l for l in lines[lines.index(passes[2]) :])
