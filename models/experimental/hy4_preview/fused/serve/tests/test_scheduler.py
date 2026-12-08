# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The scheduler against the emulated engine with every latency at zero: CPU only, no ttnn.

    cd <tree> && PYTHONPATH=$PWD python -m pytest -q --noconftest -p no:cacheprovider -c /dev/null \
        models/experimental/hy4_preview/fused/serve/tests/test_scheduler.py
"""

import subprocess
import sys
import threading
import time
import types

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

    def host_push(self, pairs):
        self.ops.append(("host_push", len(pairs)))
        super().host_push(pairs)

    def host_pull(self, pairs):
        self.ops.append(("host_pull", len(pairs)))
        super().host_pull(pairs)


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
    with pytest.raises(ValueError):  # allow-pytest.raises: host-side check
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


def test_host_tier_parks_instead_of_evicting():
    """The run of test_pool_full_waits_and_evicts with host memory behind the pool: the least recently used
    conversation is pushed to host frames, its next turn pulls it back and prefills only what is new."""
    # (no write-behind: every push here is an eviction's)
    cfg, eng, sched, client = make(kv_tokens=6 * FRAME, host_tokens=12 * FRAME, pool_clean_tokens=0)
    assert sched.host_frames == 12 and sched.store.host.num_frames == 12
    rng = np.random.default_rng(3)
    a = rng.integers(0, 120000, 2 * FRAME + 10).astype(np.int32)  # 3 frames each
    b = rng.integers(0, 120000, 2 * FRAME + 20).astype(np.int32)
    c = rng.integers(0, 120000, 2 * FRAME + 30).astype(np.int32)
    ra, rb = client.send(a, 4), client.send(b, 4)
    client.wait(ra, rb)
    rc = client.send(c, 4)  # room is made by parking the least recently used: a
    client.wait(rc)
    conv = sched.store.conversation(ra.key)
    assert sched.store.stats.evictions == 0 and sched.store.stats.host_parks == 1
    assert not conv.frames and len(conv.host) == 3 and conv.host_cached == len(a)
    assert (eng.count["host_push"], eng.frames_pushed, eng.count["host_pull"]) == (1, 3, 0)
    passes = eng.count["prefill"]
    a2 = np.concatenate([a, rng.integers(0, 120000, 50).astype(np.int32)])
    r = client.send(a2, 4)  # a again: pulled back (b is parked for the room), one pass for the new tokens
    client.wait(r)
    assert r.kind == "continue" and r.key == ra.key and r.restart == len(a) // CHUNK * CHUNK
    assert eng.count["prefill"] == passes + 1 and sched.store.stats.reprefill_tokens == 0
    assert (eng.count["host_push"], eng.frames_pushed, eng.count["host_pull"], eng.frames_pulled) == (2, 6, 1, 3)
    stats = sched.stats()
    # (b parked: 3 frames; a back in the pool keeps the clean prefix below its restart: 1 frame)
    assert stats["host_conversations"] == 1 and stats["host_used_tokens"] == (3 + 1) * FRAME
    assert stats["host_pushed_frames"] == 6 and stats["host_pulled_frames"] == 3
    sched.store.check()
    sched.stop()
    assert sched.fatal is None


def test_host_tier_texts():
    """BoardEngine over the scripted pool model with a host tier: conversations of several turns through a pool that
    holds a third of them. A request's text is a function of the rows its tables' frames hold, so a frame that was
    reused before its push, a pull into the wrong frame or a turn that continues on rows that are not its own changes
    the text or trips the model's checks; and no turn prefills again what an earlier turn of it stored."""
    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
    from models.experimental.hy4_preview.fused.serve.scripted_pool import ScriptedPoolModel, expected

    cfg = ServeConfig.load(time_scale=0.0, pass_rows=True, rows=8, block_max=4, block_rule="short", trim=True)
    model = ScriptedPoolModel(max_positions=4 * FRAME, pool_frames=10, host_frames=48, draft_steps=2)
    eng = BoardEngine(model, clock=False)
    assert eng.host_frames == 48
    sched = Scheduler(cfg, eng)
    client = Client(sched)
    sched.start()
    rng = np.random.default_rng(11)
    prompts = [rng.integers(1000, 120000, int(n)).astype(np.int32) for n in rng.integers(FRAME // 2, 2 * FRAME, 9)]
    try:
        for turn in range(4):
            order = rng.permutation(len(prompts))
            for group in (order[:3], order[3:6], order[6:]):  # three conversations at a time
                reqs = [client.send(prompts[i], 24, ignore_eos=True) for i in group]
                assert all(reason == "length" for reason in client.wait(*reqs, timeout=60))
                for i, req in zip(group, reqs):
                    assert client.out[req.rid] == expected(prompts[i], 24), (turn, i, req.kind)
                    if turn:
                        assert req.kind == "continue" and req.restart == req.shared // cfg.chunk * cfg.chunk
                        assert req.shared >= len(prompts[i]) - 300 - 1
            for i in range(len(prompts)):  # the next turn continues the prompt
                prompts[i] = np.concatenate(
                    [prompts[i], rng.integers(1000, 120000, int(rng.integers(40, 300))).astype(np.int32)]
                )
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    s = sched.store.stats
    assert s.host_parks > 10 and s.host_restores > 10 and s.evictions == 0 and s.host_drops == 0
    assert s.reprefill_tokens == 0
    assert (
        model.calls["host_push"] == eng.count["host_push"] > 10
        and model.calls["host_pull"] == eng.count["host_pull"] > 10
    )
    sched.store.check()


# ---- the disk tier behind the host tier (store.KvStore(disk_frames=)) --------------------------------------------
def scripted(start=True, cfg_kw=None, **model_kw):
    """BoardEngine over the scripted pool model (texts are functions of the rows), the configuration of
    test_host_tier_texts. ``start=False``: the test steps the loop itself (``turn``)."""
    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
    from models.experimental.hy4_preview.fused.serve.scripted_pool import ScriptedPoolModel

    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, rows=8, block_max=4, block_rule="short", trim=True, **(cfg_kw or {})
    )
    model = ScriptedPoolModel(max_positions=4 * FRAME, draft_steps=2, **model_kw)
    eng = BoardEngine(model, clock=False)
    sched = Scheduler(cfg, eng)
    if start:
        sched.start()
    return cfg, model, eng, sched, Client(sched)


def drive(sched, client, *reqs, turns=20000):
    """Steps a loop that was not started until the requests have ended."""
    for _ in range(turns):
        if all(r.rid in client.done for r in reqs):
            return [client.done[r.rid] for r in reqs]
        sched.turn()
    raise AssertionError(f"requests did not end: {[r.state for r in reqs]}")


def to_disk_only(sched, client, rng, max_new=8):
    """Conversations of two frames through a pool of six and a host tier of six, one after the other, until the
    first is on disk only (spilled behind, then released for a later park). Returns (its prompt, its request)."""
    first = rng.integers(1000, 120000, FRAME + 500).astype(np.int32)
    r0 = client.send(first, max_new, ignore_eos=True)
    drive(sched, client, r0)
    for _ in range(20):
        conv = sched.store.conversation(r0.key)
        if conv.disk_cached and not conv.host and not conv.frames:
            return first, r0
        r = client.send(rng.integers(1000, 120000, FRAME + 500).astype(np.int32), max_new, ignore_eos=True)
        drive(sched, client, r)
    raise AssertionError(f"not on disk: {vars(sched.store.stats)}")


def test_disk_tier_texts():
    """test_host_tier_texts with a host tier too small for the nine conversations and a disk tier behind it: every
    text is right, nothing is evicted, dropped or prefilled again; conversations go to disk and come back."""
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    cfg, model, eng, sched, client = scripted(pool_frames=10, host_frames=12, disk_frames=96, disk_delay=3)
    assert (eng.host_frames, eng.disk_frames, sched.disk_frames) == (12, 96, 96)
    rng = np.random.default_rng(11)
    # 3 frames each (27 in all: more than the pool and the host tier hold), none above a third of the host tier
    prompts = [
        rng.integers(1000, 120000, int(n)).astype(np.int32) for n in rng.integers(2 * FRAME + 500, 3 * FRAME - 1300, 9)
    ]
    try:
        for turn in range(4):
            order = rng.permutation(len(prompts))
            for group in (order[:3], order[3:6], order[6:]):
                reqs = [client.send(prompts[i], 24, ignore_eos=True) for i in group]
                assert all(reason == "length" for reason in client.wait(*reqs, timeout=60))
                for i, req in zip(group, reqs):
                    assert client.out[req.rid] == expected(prompts[i], 24), (turn, i, req.kind)
                    if turn:
                        assert req.kind == "continue" and req.restart == req.shared // cfg.chunk * cfg.chunk
            for i in range(len(prompts)):
                prompts[i] = np.concatenate(
                    [prompts[i], rng.integers(1000, 120000, int(rng.integers(40, 300))).astype(np.int32)]
                )
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    s = sched.store.stats
    assert s.reprefill_tokens == 0 and s.evictions == 0 and s.host_drops == 0 and s.disk_drops == 0, vars(s)
    assert s.host_overflow == 0 and s.disk_spills > 0 and s.disk_loads > 0, vars(s)
    assert model.calls["disk_spill"] == eng.count["disk_spill"] and model.calls["disk_load"] == eng.count["disk_load"]
    stats = sched.stats()
    assert stats["disk_state"] == "on" and stats["disk_capacity_tokens"] == 96 * FRAME
    sched.store.check()


def test_a_load_does_not_hold_the_loop_or_the_line():
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    cfg, model, eng, sched, client = scripted(
        start=False, cfg_kw=dict(max_wait_s=0.05), pool_frames=6, host_frames=6, disk_frames=48
    )
    rng = np.random.default_rng(3)
    prompt, first = to_disk_only(sched, client, rng)
    model.disk_delay = 10**9  # (the load is held)
    again = np.concatenate([prompt, rng.integers(1000, 120000, 100).astype(np.int32)])
    back = client.send(again, 8, ignore_eos=True)
    for _ in range(5):
        sched.turn()
    assert back.state == "kv" and sched.store.pending(first.key) == "load" and sched.c["load_waits"] == 1
    time.sleep(0.1)  # (it has waited longer than max_wait_s)
    other = client.send(rng.integers(1000, 120000, 3000).astype(np.int32), 30, ignore_eos=True)
    passes = sched.c["decode_passes"]
    drive(sched, client, other)
    assert sched.c["decode_passes"] > passes and back.rid not in client.done and back.state == "kv"
    for job in model._disk_jobs.values():
        job[2] = 0  # (the load ends)
    assert drive(sched, client, back) == ["length"]
    assert back.kind == "continue" and client.out[back.rid] == expected(again, 8) and sched.c["load_waits"] == 1
    assert sched.store.stats.reprefill_tokens == 0 and sched.store.stats.disk_loads == 1
    sched.store.check()


def test_disk_failure_is_prefilled_again():
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    cfg, model, eng, sched, client = scripted(start=False, pool_frames=6, host_frames=6, disk_frames=48)
    rng = np.random.default_rng(4)
    prompt, first = to_disk_only(sched, client, rng)
    start = model.disk_start

    def failing_load(kind, pairs):
        if kind == "load":
            model.disk_fail.add(model._disk_tickets + 1)
        return start(kind, pairs)

    model.disk_start = failing_load
    again = np.concatenate([prompt, rng.integers(1000, 120000, 100).astype(np.int32)])
    back = client.send(again, 8, ignore_eos=True)
    assert drive(sched, client, back) == ["length"]
    assert back.kind == "evicted" and client.out[back.rid] == expected(again, 8)
    assert sched.c["after_eviction"] == 1 and sched.store.stats.disk_load_failures == 1
    # (the conversation's prompt was forgotten with its rows: what it shared is found again by whole blocks)
    assert sched.store.stats.reprefill_tokens == len(prompt) // CHUNK * CHUNK and model.calls["disk_failed"] == 1
    sched.store.check()


def three_parked(**kw):
    """Pool 2, host 4, disk 32 (emulated, no wait anywhere), no spill-behind: a and b parked, c in the pool."""
    cfg, eng, sched, client = make(
        start=False, kv_tokens=2 * FRAME, host_tokens=4 * FRAME, disk_tokens=32 * FRAME, **kw
    )
    sched.store.host_low_frames = 0
    rng = np.random.default_rng(6)
    prompts = [rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32) for _ in range(3)]
    reqs = []
    for p in prompts:
        reqs.append(client.send(p, 4))
        drive(sched, client, reqs[-1], turns=200)
    store = sched.store
    assert [len(store.conversation(r.key).host) for r in reqs] == [2, 2, 0] and store.host.free == 0
    sched.thread = threading.Thread(target=sched._run, name="device-owner", daemon=True)  # (turn() took this one's)
    return cfg, eng, sched, client, prompts, reqs, rng


def test_an_idle_server_admits_after_a_spill():
    cfg, eng, sched, client, prompts, reqs, rng = three_parked()
    sched.start()
    idle = sched.c["idle_s"]
    t0 = time.perf_counter()
    d = client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)  # c's rows need a spill (H1)
    assert client.wait(d, timeout=5) == ["length"]
    waited = time.perf_counter() - t0
    sched.stop()
    s = sched.store.stats
    assert s.tier_waits >= 1 and s.disk_spills >= 1 and s.host_releases == 1 and s.evictions == 0, vars(s)
    assert waited < 0.4 and sched.c["idle_s"] - idle < 0.4, (waited, sched.c["idle_s"] - idle)
    assert sched.fatal is None


def test_a_books_error_of_the_disk_ends_the_loop():
    cfg, eng, sched, client, prompts, reqs, rng = three_parked()

    def broken(kind, pairs):
        raise ValueError("disk frame 99 out of range")

    eng.disk_start = broken
    sched.start()
    d = client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)
    (answer,) = client.wait(d, timeout=5)
    sched.stop()
    assert sched.fatal is not None and "disk frame 99" in sched.fatal
    assert answer == "error: the device thread stopped" and sched.c["rejected"] == 0


def test_patience_runs_out_on_an_idle_server():
    cfg, eng, sched, client, prompts, reqs, rng = three_parked(tier_patience_s=1.0)
    eng.disk_poll = lambda: []  # (the spill never ends)
    sched.start()
    t0 = time.perf_counter()
    d = client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)
    assert client.wait(d, timeout=5) == ["length"]
    waited = time.perf_counter() - t0
    sched.stop()
    s = sched.store.stats
    assert 1.0 <= waited < 2.0 and s.tier_waits >= 1 and s.host_overflow == 1 and s.evictions == 1, (waited, vars(s))
    c = sched.store.conversation(reqs[2].key)  # (c's rows had no room: prefilled again when it returns)
    assert c.evicted_cached == len(prompts[2]) and sched.fatal is None


def test_patience_counts_the_tier_wait_not_the_age():
    """H3's clock runs over a request's current uninterrupted wait for a tier (Scheduler._tier_clock), not from its
    submission: a request that has waited far longer than tier_patience_s for pool room (here: its submission moved
    back) still waits for the spill at its first tier wait (H1) and loses nothing."""
    cfg, eng, sched, client, prompts, reqs, rng = three_parked(tier_patience_s=1.0)
    d = client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)  # c's rows need a spill (H1)
    d.t_submit -= 100.0
    assert drive(sched, client, d, turns=200) == ["length"]
    s = sched.store.stats
    assert s.tier_waits >= 1 and s.disk_spills >= 1 and s.host_overflow == 0 and s.evictions == 0, vars(s)
    assert sched.fatal is None
    # the clock: started by a refusal that is not for pool room, kept by the next ones, stopped by one for room
    r = types.SimpleNamespace(t_tier=None, patience_bound=False)
    for why, patient, now, want in (
        ("tier", True, 5.0, (5.0, True)),
        ("host", True, 6.0, (5.0, True)),
        ("load", True, 7.0, (5.0, False)),
        ("tier", False, 8.0, (5.0, False)),
        ("room", True, 9.0, (None, False)),
        ("load", True, 10.0, (10.0, False)),
    ):
        sched.store.refused = why
        sched._tier_clock(r, patient, now)
        assert (r.t_tier, r.patience_bound) == want, (why, vars(r))


def test_wanted_follows_the_line():
    cfg, eng, sched, client = make(start=False, kv_tokens=4 * FRAME, host_tokens=8 * FRAME, disk_tokens=32 * FRAME)
    store = sched.store
    admit = sched._admit
    known = {}

    def checked():
        admit()
        waiting = {r.rid for r in sched.wait_kv}
        assert set(store._wanted) <= waiting, (store._wanted, waiting)
        for r in sched.wait_kv:
            if r.rid in known:
                assert store._wanted.get(r.rid) == known[r.rid], (r.rid, store._wanted)

    sched._admit = checked
    rng = np.random.default_rng(8)
    prompts = [rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32) for _ in range(3)]
    first = []
    for p in prompts:
        first.append(client.send(p, 4))
        drive(sched, client, first[-1])
    x = client.send(rng.integers(0, 120000, 3 * FRAME).astype(np.int32), 400)  # holds the whole pool
    for _ in range(50):
        if x.state == "decode":
            break
        sched.turn()
    assert x.state == "decode" and all(not store.conversation(r.key).frames for r in first)
    a2 = client.send(np.concatenate([prompts[0], rng.integers(0, 120000, 50).astype(np.int32)]), 4)
    b2 = client.send(np.concatenate([prompts[1], rng.integers(0, 120000, 50).astype(np.int32)]), 4)
    known.update({a2.rid: first[0].key, b2.rid: first[1].key})
    sched.turn()
    assert a2.state == b2.state == "kv" and store._wanted == {a2.rid: first[0].key, b2.rid: first[1].key}
    sched.cancel(b2)
    sched.turn()
    assert store._wanted == {a2.rid: first[0].key} and client.done[b2.rid] == "cancelled"
    assert drive(sched, client, x, a2) == ["length", "length"]
    assert store._wanted == {} and a2.kind == "continue"
    store.check()


# ---- sliced moves between passes (Scheduler._tier_budget, _tier_step; store two-phase eviction) ----------------
def returning_while_decoding(slice_s=0.006, cancel_after_pull=None, **kw):
    """Pool 10, host 20 (emulated, every latency zero, the loop stepped here). A (6 frames) is parked for B; D
    decodes 400 tokens; meanwhile A returns: B's 6 frames are pushed and A's 6 pulled while D's row is bound.
    ``cancel_after_pull``: A's request is cancelled once that many pull slices have run. Returns (eng, sched,
    client, the requests A2, D, the prompts)."""
    cfg, eng, sched, client = make(
        start=False, kv_tokens=10 * FRAME, host_tokens=20 * FRAME, host_slice_s=slice_s, **kw
    )
    rng = np.random.default_rng(21)
    pa = rng.integers(0, 120000, 6 * FRAME - 100).astype(np.int32)
    pb = rng.integers(0, 120000, 6 * FRAME - 200).astype(np.int32)
    pd = rng.integers(0, 120000, 1000).astype(np.int32)
    drive(sched, client, client.send(pa, 4))
    drive(sched, client, client.send(pb, 4))  # A parked
    assert sched.store.state(1) == "host"
    d = client.send(pd, 400)
    for _ in range(200):
        sched.turn()
        if d.generated > 5:
            break
    pa2 = np.concatenate([pa, rng.integers(0, 120000, 50).astype(np.int32)])
    a2 = client.send(pa2, 4)
    if cancel_after_pull is None:
        drive(sched, client, a2, d)
    else:
        for _ in range(2000):
            sched.turn()
            if eng.count["host_pull"] >= cancel_after_pull and a2.state == "restore":
                sched.cancel(a2)
                break
        else:
            raise AssertionError("no pull slice ran")
        drive(sched, client, a2, d)
    return eng, sched, client, a2, d, (pa, pb, pd, pa2)


def test_sliced_pull_bounds_the_stall():
    eng, sched, client, a2, d, _ = returning_while_decoding(0.006)
    assert client.done[a2.rid] == client.done[d.rid] == "length"
    moved, last = 0, None
    for op in eng.ops:
        if op[0] in ("host_push", "host_pull"):
            moved += op[1]
        elif op[0] == "decode":
            if last == "decode":
                assert moved <= 1, (moved, eng.ops)
            moved, last = 0, "decode"
        elif op[0] == "prefill":
            assert moved <= 12, (moved, eng.ops)
            moved, last = 0, "prefill"
    assert eng.count["host_pull"] == 6 and eng.frames_pulled == 6  # (one frame a decode pass)
    assert a2.kind == "continue" and sched.store.stats.reprefill_tokens == 0
    whole = returning_while_decoding(0.0)
    assert whole[0].count["host_pull"] == 1 and whole[0].frames_pulled == 6
    for got, ref in ((a2, whole[3]), (d, whole[4])):
        assert client.out[got.rid] == whole[2].out[ref.rid]
        assert (got.kind, got.shared, got.restart) == (ref.kind, ref.shared, ref.restart)
    for name in ("prefill_tokens", "continued", "after_eviction", "tokens", "admitted"):
        assert sched.c[name] == whole[1].c[name], name
    s, w = sched.store.stats, whole[1].store.stats
    assert (s.host_parks, s.host_restores, s.reprefill_tokens) == (w.host_parks, w.host_restores, w.reprefill_tokens)
    st = sched.stats()
    assert st["tier_stall_ms"]["max"] <= 6.0 and sum(st["tier_stall_ms"]["hist"].values()) >= 6
    assert sum(st["restore_ms"]["hist"].values()) == 1 and st["waiting_restore"] == 0
    sched.store.check()


def test_host_slice_zero_moves_whole():
    eng, sched, client, a2, d, _ = returning_while_decoding(0.0)
    assert client.done[a2.rid] == client.done[d.rid] == "length"
    moves = [op for op in eng.ops if op[0] in ("host_push", "host_pull")]
    assert moves == [("host_push", 6), ("host_push", 6), ("host_pull", 6)], moves
    sched.store.check()


@pytest.mark.parametrize("slice_s", [0.006, 0.0])
def test_stall_histograms_add_up(monkeypatch, slice_s):
    """tier_stall_ms counts one value for every decode pass that had a slice of tier moves before it while a row was
    bound, tier_stall_prefill_ms the same for prefill passes, restore_ms one value per restored request; stats()
    has them twice (top level and in the ``tiers`` block) and the ``tiers`` block's moves add up."""
    real = Scheduler._tier_step

    def step(self, *budget):
        spent = real(self, *budget)
        if spent:  # (a marker in the engine's record: a slice ran before this turn's pass, with a row bound or not)
            self.engine.ops.append(("slice", any(r is not None for r in self.rows)))
        return spent

    monkeypatch.setattr(Scheduler, "_tier_step", step)
    eng, sched, client, a2, d, _ = returning_while_decoding(slice_s)
    assert client.done[a2.rid] == client.done[d.rid] == "length"
    decode = prefill = 0
    bound = False
    for op in eng.ops:
        if op[0] == "slice":
            bound = bound or op[1]
        elif op[0] in ("decode", "prefill"):
            decode += op[0] == "decode" and bound
            prefill += op[0] == "prefill" and bound
            bound = False
    st = sched.stats()
    counts = lambda h: sum(h["hist"].values())  # noqa: E731
    assert counts(st["tier_stall_ms"]) == decode and counts(st["tier_stall_prefill_ms"]) == prefill, (decode, prefill)
    assert decode + prefill > 0
    restored = [r for r in (a2, d) if r.restore_s is not None]
    assert counts(st["restore_ms"]) == len(restored) == sched.store.stats.host_restores == 1
    tiers = st["tiers"]
    for name in ("tier_stall_ms", "tier_stall_prefill_ms", "restore_ms"):
        assert tiers[name] == st[name], name
    moves = tiers["moves"]
    assert moves["pulled_frames"] == eng.frames_pulled == 6 and moves["pushed_frames"] == eng.frames_pushed
    assert moves["jobs_queued"] == len(sched.store.device_jobs()) and moves["push_s"] > 0 and moves["pull_s"] > 0
    sched.store.check()


def test_cancel_during_restore():
    eng, sched, client, a2, d, prompts = returning_while_decoding(0.006, cancel_after_pull=1)
    assert client.done[a2.rid] == "cancelled" and client.done[d.rid] == "length"
    store = sched.store
    store.check()
    assert store.state(a2.key) == "host" and store.stats.host_restores_aborted == 1 and not sched.restoring
    again = client.send(prompts[3], 4)
    drive(sched, client, again)
    assert again.kind == "continue" and again.key == a2.key and store.stats.reprefill_tokens == 0
    store.check()


@pytest.mark.parametrize("store_kind", ["host", "disk"])
def test_tier_texts_sliced(store_kind):
    """test_host_tier_texts and test_disk_tier_texts with host_slice_s=0.006 and the configuration's cost
    estimate (the scripted pool is too fast to teach BoardEngine.host_cost one), beside one more request that
    decodes throughout (so that rows are bound while the tiers move): every text right, pulls in more slices than
    there are restores, and every clean prefix the store frees equal to its host frames (host_same)."""
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    if store_kind == "host":
        model_kw, sizes = dict(pool_frames=10, host_frames=48), (FRAME // 2, 2 * FRAME)
    else:
        model_kw = dict(pool_frames=10, host_frames=12, disk_frames=96, disk_delay=3)
        sizes = (2 * FRAME + 500, 3 * FRAME - 1300)
    cfg, model, eng, sched, client = scripted(start=False, cfg_kw=dict(host_slice_s=0.006), **model_kw)
    eng.host_cost = cfg.host_cost
    sched.start()
    rng = np.random.default_rng(11)
    prompts = [rng.integers(1000, 120000, int(n)).astype(np.int32) for n in rng.integers(*sizes, 9)]
    under = rng.integers(1000, 120000, 1000).astype(np.int32)
    long = client.send(under, 6000, ignore_eos=True)
    try:
        for turn in range(4):
            order = rng.permutation(len(prompts))
            for group in (order[:3], order[3:6], order[6:]):
                reqs = [client.send(prompts[i], 24, ignore_eos=True) for i in group]
                assert all(reason == "length" for reason in client.wait(*reqs, timeout=60))
                for i, req in zip(group, reqs):
                    assert client.out[req.rid] == expected(prompts[i], 24), (turn, i, req.kind)
                    if turn:
                        assert req.kind == "continue"
            for i in range(len(prompts)):
                prompts[i] = np.concatenate(
                    [prompts[i], rng.integers(1000, 120000, int(rng.integers(40, 300))).astype(np.int32)]
                )
        assert long.rid not in client.done, "the request beside them ended early"
        sched.cancel(long)
        assert client.wait(long) == ["cancelled"]
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    got = client.out[long.rid]
    assert got == expected(under, 6000)[: len(got)] and len(got) > 100
    s = sched.store.stats
    assert s.reprefill_tokens == 0 and s.evictions == 0 and s.host_drops == 0, vars(s)
    assert model.calls["host_pull"] > s.host_restores > 10, (model.calls, vars(s))
    assert model.calls["host_same"] > 0  # (the model asserted each: a failure would have ended the loop)
    sched.store.check()


def test_no_row_bound():
    cfg, eng, sched, client = make(start=False, kv_tokens=130 * FRAME, host_tokens=140 * FRAME, host_slice_s=0.006)
    rng = np.random.default_rng(5)
    small = rng.integers(0, 120000, 6 * FRAME - 100).astype(np.int32)
    big = rng.integers(0, 120000, 120 * FRAME - 100).astype(np.int32)
    other = rng.integers(0, 120000, 124 * FRAME).astype(np.int32)
    drive(sched, client, client.send(small, 4))
    drive(sched, client, client.send(big, 4))
    drive(sched, client, client.send(other, 4))  # small and big parked (no row bound: one call for 6 frames)
    assert sched.store.state(1) == sched.store.state(2) == "host"
    before = len(eng.ops)
    drive(sched, client, client.send(np.concatenate([small, small[:20]]), 4))  # other's 124 frames pushed, small pulled
    pulls = [op for op in eng.ops[before:] if op[0] == "host_pull"]
    assert pulls == [("host_pull", 6)], pulls
    before = len(eng.ops)
    drive(sched, client, client.send(np.concatenate([big, big[:20]]), 4))
    pulls = [op for op in eng.ops[before:] if op[0] == "host_pull"]
    assert len(pulls) >= 3 and sum(n for _, n in pulls) == 120, pulls
    # write-behind: a push that keeps its frames waits while a request is in the prefill queue (no row bound)
    store = sched.store
    assert store.begin("probe", 128 * FRAME - 10) is None  # (pushes of small and big are queued ...)
    store.forget("probe")
    store.relax()  # (... and nobody waits for them: write-behind)
    jobs = store.device_jobs()
    assert {j.key for j in jobs} == {1, 2} and all(j.then == "keep" and not j.urgent and j.done == 0 for j in jobs)
    late = client.send(rng.integers(0, 120000, 3 * CHUNK).astype(np.int32), 4)
    for _ in range(50):
        sched.turn()
        if late.state not in ("new", "kv", "prefill"):
            break
        assert all(j.done == 0 for j in jobs)  # (a request waits: the write-behind does not run)
    drive(sched, client, late)
    for _ in range(50):
        if all(j.state == "done" for j in jobs):
            break
        sched.turn()
    assert all(j.state == "done" for j in jobs) and store.state(1) == store.state(2) == "pool"
    store.check()


def test_an_idle_server_admits_after_a_push():
    """One request alone, the pool full of idle conversations with valid rows, nothing else arrives: its victims'
    pushes run while no row is bound (the loop's turn returns policy.TIER, not IDLE), the frames they free are a
    change of the store, and the request is admitted at once, without the loop's 0.5 s idle wait. (No write-behind:
    it would have made the victims clean before the request came.)"""
    cfg, eng, sched, client = make(start=False, kv_tokens=4 * FRAME, host_tokens=12 * FRAME, pool_clean_tokens=0)
    rng = np.random.default_rng(9)
    for _ in range(2):
        drive(sched, client, client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4))
    assert sched.store.pool.free == 0
    sched.thread = threading.Thread(target=sched._run, name="device-owner", daemon=True)  # (turn() took this one's)
    sched.start()
    idle = sched.c["idle_s"]
    t0 = time.perf_counter()
    r = client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)
    assert client.wait(r, timeout=5) == ["length"]
    waited = time.perf_counter() - t0
    sched.stop()
    s = sched.store.stats
    assert s.push_waits >= 1 and s.host_parks == 1 and s.evictions == 0, vars(s)
    assert waited < 0.4 and sched.c["idle_s"] - idle < 0.4, (waited, sched.c["idle_s"] - idle)
    assert sched.fatal is None


def test_an_idle_turn_with_moves_is_not_idle():
    from vllm_tt_plugin.hy4 import policy as pol

    cfg, eng, sched, client = make(start=False, kv_tokens=4 * FRAME, host_tokens=12 * FRAME)
    rng = np.random.default_rng(9)
    for _ in range(2):
        drive(sched, client, client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4))
    client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)
    assert sched.turn() == pol.TIER  # (the victim's push ran; no pass)
    assert sched.store.stats.host_parks == 1 and sched.turn() == pol.PREFILL


def test_cancelled_waiter_relaxes_its_pushes():
    # (no write-behind: the one push is the waiter's victim's)
    cfg, eng, sched, client = make(
        start=False, kv_tokens=6 * FRAME, host_tokens=12 * FRAME, host_slice_s=0.006, pool_clean_tokens=0
    )
    rng = np.random.default_rng(13)
    for _ in range(2):
        drive(sched, client, client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4))
    d = client.send(rng.integers(0, 120000, 1000).astype(np.int32), 300)
    for _ in range(50):
        sched.turn()
        if d.generated > 3:
            break
    w = client.send(rng.integers(0, 120000, 3 * FRAME - 100).astype(np.int32), 4)  # needs a victim's push
    sched.turn()
    (job,) = sched.store.device_jobs()
    assert w.state == "kv" and job.urgent and job.then == "free"
    sched.cancel(w)
    sched.turn()
    assert client.done[w.rid] == "cancelled" and not job.urgent and job.then == "keep"
    done = job.done
    for _ in range(20):  # (a row decodes and no walk: write-behind gets no time beside a decode pass)
        sched.turn()
    assert job.done == done
    drive(sched, client, d)
    sched.store.check()


def test_host_cost_is_learnt(monkeypatch):
    from models.experimental.hy4_preview.fused.serve import board_engine as be
    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
    from models.experimental.hy4_preview.fused.serve.scripted_pool import ScriptedPoolModel

    model = ScriptedPoolModel(max_positions=4 * FRAME, pool_frames=16, host_frames=16)
    eng = BoardEngine(model, clock=False)
    clock = [100.0]
    monkeypatch.setattr(be, "time", types.SimpleNamespace(perf_counter=lambda: clock[0]))
    pull = model.host_pull

    def timed(pairs):
        pull(pairs)
        clock[0] += 0.001 + 0.005 * len(pairs)

    model.host_pull = timed
    model.host[:] = [(model.pool[0].copy(), model.mtp[0].copy())] * 16
    rng = np.random.default_rng(2)
    for _ in range(20):
        n = int(rng.integers(1, 13))
        eng.host_pull([(k, k) for k in range(n)])
    want = 0.001 + 0.005 * 12
    assert abs(eng.host_cost(12, True) - want) <= 0.05 * want, (eng.host_cost(12, True), want)
    assert eng.host_cost(12, False) == pytest.approx(0.001 + 0.00482 * 12)  # (no push yet: the defaults)


# ---- forks from a parked conversation (store.fork(total=)) and the tier policy (write-behind, return gaps) --------
def test_fork_from_a_parked_conversation_texts():
    """Conversation A is parked; a request shares its first two chunks and differs after: a fork whose shared start
    is pulled from A's host frames (no pool copy), only what is not shared is prefilled, its text is right. Then A's
    own next turn and another such fork arrive together: both texts right, nothing prefilled again."""
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    cfg, model, eng, sched, client = scripted(start=False, pool_frames=5, host_frames=24)
    store = sched.store
    rng = np.random.default_rng(31)
    pa = rng.integers(1000, 120000, 2 * FRAME + 500).astype(np.int32)  # 3 frames
    pb = rng.integers(1000, 120000, 2 * FRAME + 600).astype(np.int32)
    a = client.send(pa, 24, ignore_eos=True)
    drive(sched, client, a)
    drive(sched, client, client.send(pb, 24, ignore_eos=True))  # A parked for B
    assert store.state(a.key) == "host"
    px = np.concatenate([pa[: 2 * CHUNK], rng.integers(1000, 120000, 1000).astype(np.int32)])
    prefill, copies = sched.c["prefill_tokens"], eng.count["copy_pool"]
    x = client.send(px, 24, ignore_eos=True)
    assert drive(sched, client, x) == ["length"]
    assert x.kind == "fork" and x.shared == 2 * CHUNK and x.restart == 2 * CHUNK and x.key != a.key
    assert sched.c["prefill_tokens"] - prefill == len(px) - 2 * CHUNK and eng.count["copy_pool"] == copies
    assert client.out[x.rid] == expected(px, 24) and store.stats.fork_pulls == 1
    assert store.state(a.key) == "host" and store.conversation(a.key).host_pins == 0
    # A's own next turn and another fork of it at the same time
    pa2 = np.concatenate([pa, rng.integers(1000, 120000, 200).astype(np.int32)])
    # (three chunks: the first two are X's too, the newest owner of that start; the third is A's alone)
    py = np.concatenate([pa[: 3 * CHUNK], rng.integers(1000, 120000, 1500).astype(np.int32)])
    a2, y = client.send(pa2, 24, ignore_eos=True), client.send(py, 24, ignore_eos=True)
    assert drive(sched, client, a2, y) == ["length", "length"]
    assert a2.kind == "continue" and a2.key == a.key and client.out[a2.rid] == expected(pa2, 24)
    assert y.kind == "fork" and y.shared == 3 * CHUNK and client.out[y.rid] == expected(py, 24)
    s = store.stats
    assert s.reprefill_tokens == 0 and s.evictions == 0 and s.host_drops == 0 and s.forks == 2, vars(s)
    assert sched.c["forks"] == 2 and model.calls["host_same"] >= 0
    store.check()


def test_fork_waits_for_a_source_on_disk():
    """A request that shares a start with a conversation that is on disk only: the source is loaded first (the
    request waits without holding the line), then forked from its host frames."""
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    cfg, model, eng, sched, client = scripted(start=False, pool_frames=6, host_frames=6, disk_frames=48)
    rng = np.random.default_rng(32)
    prompt, first = to_disk_only(sched, client, rng)
    px = np.concatenate([prompt[:CHUNK], rng.integers(1000, 120000, 700).astype(np.int32)])
    x = client.send(px, 8, ignore_eos=True)
    assert drive(sched, client, x) == ["length"]
    assert x.kind == "fork" and x.shared == CHUNK and client.out[x.rid] == expected(px, 8)
    assert sched.c["fork_waits"] == 1 and sched.store.stats.disk_loads >= 1 and sched.store.stats.fork_pulls == 1
    assert sched.store.stats.reprefill_tokens == 0
    sched.store.check()


def test_cancel_of_a_fork_in_restore():
    """A fork whose pull is in flight is cancelled: its destination is forgotten, the source may move again."""
    cfg, eng, sched, client = make(start=False, kv_tokens=10 * FRAME, host_tokens=20 * FRAME, host_slice_s=0.006)
    store = sched.store
    rng = np.random.default_rng(33)
    pa = rng.integers(0, 120000, 6 * FRAME - 100).astype(np.int32)
    a = client.send(pa, 4)
    drive(sched, client, a)
    drive(sched, client, client.send(rng.integers(0, 120000, 6 * FRAME - 200).astype(np.int32), 4))  # A parked
    d = client.send(rng.integers(0, 120000, 1000).astype(np.int32), 300)  # a row decodes: one frame a pass
    for _ in range(100):
        sched.turn()
        if d.generated > 3:
            break
    x = client.send(np.concatenate([pa[: 5 * CHUNK], rng.integers(0, 120000, 300).astype(np.int32)]), 4)
    for _ in range(300):
        sched.turn()
        if x.state == "restore" and x.job.done >= 1:
            break
    assert x.state == "restore" and x.kind == "fork" and store.conversation(a.key).host_pins == 1
    sched.cancel(x)
    sched.turn()
    assert client.done[x.rid] == "cancelled" and x.key not in store.conversations
    assert store.conversation(a.key).host_pins == 0 and store.state(a.key) == "host"
    store.check()
    a2 = client.send(np.concatenate([pa, rng.integers(0, 120000, 30).astype(np.int32)]), 4)
    drive(sched, client, a2, d)
    assert a2.kind == "continue" and store.stats.reprefill_tokens == 0
    store.check()


def test_write_behind_waits_for_waiting_requests():
    """No row bound and a request in the prefill queue: the write-behind push does not advance; with nothing in
    flight it does, in slices of host_slice_prefill_s (12 frames at the default costs)."""
    cfg, eng, sched, client = make(
        start=False, kv_tokens=30 * FRAME, host_tokens=40 * FRAME, host_slice_s=0.006, pool_clean_tokens=0
    )
    store = sched.store
    rng = np.random.default_rng(34)
    a = client.send(rng.integers(0, 120000, 20 * FRAME - 100).astype(np.int32), 4)  # 20 frames
    drive(sched, client, a)
    store.clean_frames = 30  # (write-behind from now on)
    r = client.send(rng.integers(0, 120000, 3 * CHUNK + 10).astype(np.int32), 4)
    jobs = []
    for _ in range(100):
        sched.turn()
        jobs = store.device_jobs(urgent=False) or jobs
        if r.state in ("ready", "decode") or r.rid in client.done:
            break
        if jobs:
            assert all(j.done == 0 for j in jobs), "the write-behind ran while a request waited"
    assert jobs and jobs[0].key == a.key and jobs[0].done == 0
    drive(sched, client, r)
    assert jobs[0].done == 0  # (a row decoded meanwhile, no walk: no time for it either)
    before = len(eng.ops)
    for _ in range(20):
        sched.turn()
        if jobs[0].state == "done":
            break
    pushes = [op for op in eng.ops[before:] if op[0] == "host_push"]
    assert pushes == [("host_push", 12), ("host_push", 8)], pushes
    assert store.state(a.key) == "pool" and store.conversation(a.key).host_clean == 20
    assert store.stats.host_writebacks == 1 and store.stats.host_writeback_frames == 20
    store.check()


def test_write_behind_frees_a_victim_without_a_push():
    """With write-behind on (the default) the idle conversations are clean before the pool is short: the request
    that needs their frames is admitted with no push of its own (the victim's frames are freed at once)."""
    cfg, eng, sched, client = make(start=False, kv_tokens=4 * FRAME, host_tokens=12 * FRAME)
    rng = np.random.default_rng(9)
    for _ in range(2):
        drive(sched, client, client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4))
    for _ in range(5):
        sched.turn()  # (idle: the write-behind runs)
    assert sched.store.stats.host_writebacks == 2 and not sched.store.device_jobs()
    pushes = eng.count["host_push"]
    r = client.send(rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32), 4)
    drive(sched, client, r)
    s = sched.store.stats
    assert eng.count["host_push"] == pushes and s.push_waits == 0 and s.host_parks == 1, vars(s)
    sched.store.check()


def test_return_gap_statistics():
    """stats()["tiers"]["return_gap_s"]: per returning conversation, the seconds since its last request ended, by
    the tier it was found in."""
    cfg, eng, sched, client = make(start=False, kv_tokens=4 * FRAME, host_tokens=12 * FRAME, pool_clean_tokens=0)
    rng = np.random.default_rng(35)
    p = [rng.integers(0, 120000, 2 * FRAME - 100).astype(np.int32) for _ in range(3)]
    first = []
    for x in p:
        first.append(client.send(x, 4))
        drive(sched, client, first[-1])
    assert sched.store.state(first[0].key) == "host" and sched.store.state(first[2].key) == "pool"
    now = time.perf_counter()
    sched._ended[first[0].key] = now - 50.0  # (away 50 s, found in the host tier)
    sched._ended[first[2].key] = now - 2.0  # (away 2 s, found in the pool)
    for i in (0, 2):
        drive(sched, client, client.send(np.concatenate([p[i], rng.integers(0, 120000, 30).astype(np.int32)]), 4))
    gaps = sched.stats()["tiers"]["return_gap_s"]
    assert gaps["host"]["hist"]["100"] == 1 and sum(gaps["host"]["hist"].values()) == 1, gaps
    assert gaps["pool"]["hist"]["3"] == 1 and sum(gaps["pool"]["hist"].values()) == 1, gaps
    assert sum(gaps["disk"]["hist"].values()) == sum(gaps["lost"]["hist"].values()) == 0
    # lost: no host tier, an eviction drops the rows
    cfg, eng, sched, client = make(start=False, kv_tokens=4 * FRAME)
    first = []
    for x in p:
        first.append(client.send(x, 4))
        drive(sched, client, first[-1])
    sched._ended[first[0].key] = time.perf_counter() - 500.0
    drive(sched, client, client.send(np.concatenate([p[0], rng.integers(0, 120000, 30).astype(np.int32)]), 4))
    gaps = sched.stats()["tiers"]["return_gap_s"]
    assert gaps["lost"]["hist"]["1000"] == 1, gaps
    # disk: on disk only when it returns
    cfg, model, eng, sched, client = scripted(start=False, pool_frames=6, host_frames=6, disk_frames=48)
    prompt, r0 = to_disk_only(sched, client, rng)
    drive(sched, client, client.send(np.concatenate([prompt, rng.integers(1000, 120000, 50).astype(np.int32)]), 8))
    gaps = sched.stats()["tiers"]["return_gap_s"]
    assert sum(gaps["disk"]["hist"].values()) == 1, gaps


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
    [
        (8, 2, "equal"),
        (8, 4, "equal"),
        (16, 2, "equal"),
        (16, 4, "equal"),
        (8, 4, "short"),
        (16, 4, "short"),
        (8, 2, "young"),
        (16, 4, "young"),
    ],
)
def test_blocks_tokens_and_contract(rows, block_max, rule):
    cfg, eng, sched, client = make_blocks(
        start=False, rows=rows, block_max=block_max, block_rule=rule, kv_tokens=64 * FRAME
    )
    rng = np.random.default_rng(8)
    wants = [37, 5, 64, 1, 2, 50, 23, 41, 3, 60, 17]
    reqs = [
        client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), m, ignore_eos=True)
        for i, m in enumerate(wants)
    ]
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
    reqs = [
        client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), 200, ignore_eos=True)
        for i in range(users)
    ]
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
    reqs = [
        client.send(rng.integers(0, 120000, 4100 + 300 * i).astype(np.int32), asked, ignore_eos=True) for i in range(2)
    ]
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
        assert not (
            ready and bound < s.cfg.rows
        ), f"a prefill pass while {ready} prefilled requests wait beside {s.cfg.rows - bound} free rows"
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
    cfg = ServeConfig.load(
        time_scale=0.0, policy=policy, policy_k=k, max_wait_s=wait, prefill_cap=cap, kv_tokens=400 * FRAME
    )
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
    view = lambda **kw: pol.View(
        **{
            **dict(prefill_waiting=1, oldest_wait_s=0.0, rows_active=0, rows_free=8, ready=0, decode_since_prefill=0),
            **kw,
        }
    )
    assert p.choose(view(rows_active=0)) == pol.PREFILL and p.choose(view(rows_active=2)) == pol.PREFILL
    assert (
        p.choose(view(rows_active=3)) == pol.DECODE and p.choose(view(rows_active=3, oldest_wait_s=5.0)) == pol.PREFILL
    )
    assert (
        p.choose(view(prefill_waiting=0, rows_active=3)) == pol.DECODE and p.choose(view(prefill_waiting=0)) == pol.IDLE
    )
    assert pol.make("few_rows", 0, 2.0).choose(view(rows_active=1)) == pol.DECODE  # (0 rows: decode first)
    cfg, eng, sched, client = make(kv_tokens=64 * FRAME, policy="few_rows", policy_k=2, max_wait_s=5.0)
    rng = np.random.default_rng(16)
    reqs = [
        client.send(rng.integers(0, 120000, 9000 + 100 * i).astype(np.int32), 40, ignore_eos=True) for i in range(10)
    ]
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
        deal = lambda users, weights, bm=4: pol.deal_rows(
            users, rows, bm, ge, cfg.decode_cost, cfg.draft_pass_s, 0, weights
        )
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
    assert (
        max(len(b.rows) for p in eng.blocks_seen if len(p) == 1 for b, _ in p) == 4
    )  # alone, the long one has the rows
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
    reqs = [
        client.send(rng.integers(0, 120000, 4100 + 200 * i).astype(np.int32), m, ignore_eos=True)
        for i, m in enumerate((300, 40, 300))
    ]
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
    from pathlib import Path

    run = Path("generated/hy4_preview/serve_runs/g50e_r4_fast")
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

    view = lambda **kw: pol.View(
        **{
            **dict(prefill_waiting=1, oldest_wait_s=0.0, rows_active=2, rows_free=6, ready=0, decode_since_prefill=0),
            **kw,
        }
    )
    p = pol.make("guard", 256, 2.0)
    assert p.choose(view(decoding=((4000, 10), (900, 800)))) == pol.PREFILL  # only long answers decode
    assert p.choose(view(decoding=((4000, 10), (120, 3)))) == pol.DECODE  # a short one is decoding
    assert p.choose(view(decoding=((120, 3),), oldest_wait_s=2.5)) == pol.PREFILL  # it has waited long enough
    assert (
        p.choose(view(decoding=(), rows_active=0)) == pol.PREFILL
        and p.choose(view(prefill_waiting=0, decoding=((120, 3),))) == pol.DECODE
    )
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

    q = [
        NS(passes_left=1, max_new=4000, admit_seq=1),
        NS(passes_left=2, max_new=20, admit_seq=2),
        NS(passes_left=1, max_new=40, admit_seq=3),
    ]
    assert (
        pol.pick_prefill(q, "fifo") is q[0]
        and pol.pick_prefill(q, "srpt") is q[0]
        and pol.pick_prefill(q, "sjf") is q[2]
    )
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
    assert (
        f"positions 0 .. {cfg.chunk} of {2 * cfg.chunk + 100}" in passes[0]
        and "prefill pass 1 since the last decode pass, 1 since ready" in passes[0]
    )
    assert (
        f"positions {2 * cfg.chunk} .. {2 * cfg.chunk + 100}" in passes[2]
        and "prefill pass 3 since the last decode pass, 3 since ready" in passes[2]
    )
    assert any(" copy_out rid " in l for l in lines[lines.index(passes[2]) :])


# ---------------------------------------------------------------------------------------------------------------
# Rows for the short answers when the pass is crowded (policy.park_rows, Scheduler._park; ServeConfig.park_rows)
# ---------------------------------------------------------------------------------------------------------------
def test_park_rule():
    """policy.park_rows: while a short answer decodes at most K requests have a row; the longest answers beyond K
    that have had their first token wait; a short answer and a request before its first token never do; with the
    limit a request is without a row for at most that long and then keeps one for as long."""
    from models.experimental.hy4_preview.fused.serve import policy as pol

    parked = lambda users, *a, **kw: [p for p, _, _ in pol.park_rows(users, *a, **kw)]
    u = lambda limit, started=True, since=None, hold=None: (limit, started, since, hold)
    eight = [u(900), u(100), u(4000), u(700), u(64), u(2000), u(300), u(800)]
    assert parked(eight, 0) == [False] * 8  # off
    assert parked(eight, 8) == [False] * 8 and parked(eight[:5], 5) == [False] * 5  # not crowded
    assert parked([x for x in eight if x[0] > 256], 5) == [False] * 6  # no short answer decodes
    assert parked(eight, 5) == [True, False, True, False, False, True, False, False]  # the three longest
    assert parked(eight, 6) == [False, False, True, False, False, True, False, False]
    assert parked(eight, 2) == [True, False, True, True, False, True, True, True]  # (the two short ones keep theirs)
    assert parked(eight, 1) == parked(eight, 2)  # a short answer is never parked
    assert parked(eight, 5, short=64) == [True, False, True, False, False, True, False, False]
    assert parked(eight, 5, short=50) == [False] * 8
    fresh = list(eight)
    fresh[2] = u(4000, started=False)  # before its first token: the next longest in its place
    assert parked(fresh, 5) == [True, False, False, False, False, True, False, True]
    assert parked([u(500), u(100), u(500), u(500)], 2) == [True, False, True, False]  # equal limits: bound first
    # the state: a stretch begins at the call that parks, and goes on
    out = pol.park_rows(eight, 5, 256, 2.0, now=10.0)
    assert [s for _, s, _ in out] == [10.0, None, 10.0, None, None, 10.0, None, None] and all(
        h is None for _, _, h in out
    )
    carry = lambda out: [(x[0], x[1], s, h) for x, (_, s, h) in zip(eight, out)]
    out = pol.park_rows(carry(out), 5, 256, 2.0, now=11.9)
    assert [p for p, _, _ in out] == [True, False, True, False, False, True, False, False] and out[0][1] == 10.0
    # at the limit: the three have their rows again and keep them for as long; the next longest wait
    out = pol.park_rows(carry(out), 5, 256, 2.0, now=12.0)
    assert [p for p, _, _ in out] == [False, False, False, True, False, False, True, True]
    assert [h for _, _, h in out] == [14.0, None, 14.0, None, None, 14.0, None, None] and out[3][1] == 12.0
    out = pol.park_rows(carry(out), 5, 256, 2.0, now=13.9)
    assert [p for p, _, _ in out] == [False, False, False, True, False, False, True, True]
    out = pol.park_rows(carry(out), 5, 256, 2.0, now=14.0)  # both ends at once: the first three wait again
    assert [p for p, _, _ in out] == [True, False, True, False, False, True, False, False]
    assert [h for _, _, h in out] == [None, None, None, 16.0, None, None, 16.0, 16.0]
    # without the limit nothing is held; a stretch ends with the short answers
    out = pol.park_rows(carry(pol.park_rows(eight, 5, 256, 0.0, now=1.0)), 5, 256, 0.0, now=500.0)
    assert [p for p, _, _ in out] == [True, False, True, False, False, True, False, False] and out[0][1] == 1.0
    gone = [x for x in carry(out) if x[0] > 256]
    assert pol.park_rows(gone, 5, 256, 0.0, now=501.0) == [(False, None, None)] * 6


def text_engine(cfg, clock=None):
    """BoardEngine (the device's engine) over scripted_pool.ScriptedPoolModel: a request's token at a position is a
    function of its conversation's tokens below it, read through the tables' frames; every row of every block writes
    its token into those frames, right or wrong. So a request's text can be computed from its prompt alone
    (scripted_pool.expected), and a layout that binds a row to another conversation's frames, a block that starts
    off its committed position or a table that was not written changes the text or trips the model's checks.
    Recorded: ``ops`` ("tables" / "blocks"), ``passes``: per pass of blocks [(the request's first decode position,
    the block's rows, its position)]. clock: a fake clock that a decode pass advances by one second."""
    from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
    from models.experimental.hy4_preview.fused.serve.scripted_pool import ScriptedPoolModel

    class TextEngine(BoardEngine):
        def __init__(self):
            super().__init__(ScriptedPoolModel(max_positions=4 * FRAME, pool_frames=64, draft_steps=2), clock=False)
            self.ops, self.passes = [], []

        def write_tables(self, tables):
            self.ops.append("tables")
            super().write_tables(tables)

        def decode_blocks(self, blocks, ahead=False):
            self.ops.append("blocks")
            self.passes.append([(b.start, tuple(b.rows), b.position) for b in blocks])
            if clock is not None:
                clock.t += 1.0
            return super().decode_blocks(blocks)

    return TextEngine()


def park_run(
    longs=(700, 800, 900, 650, 750, 850), waves=((40, (90, 200)), (420, (64, 150))), hook=None, clock=None, **park
):
    """Six long answers started first; the short answers of each wave arrive on top when every long answer has at
    least the wave's number of tokens (sent from the device thread, so the run is the same every time). Blocks of
    up to 4 rows, rule short, 8 rows. park: ServeConfig's park fields (none: the configuration's defaults).
    hook(sched, eng, reqs): called before the device thread starts."""
    from models.experimental.hy4_preview.fused.serve.scripted_pool import expected

    cfg = ServeConfig.load(**{**dict(time_scale=0.0, pass_rows=True, rows=8, block_max=4, block_rule="short"), **park})
    eng = text_engine(cfg, clock)
    sched = Scheduler(cfg, eng)
    client = Client(sched)
    rng = np.random.default_rng(41)
    wants = list(longs) + [m for _, wave in waves for m in wave]
    prompts = [rng.integers(1000, 120000, 600 + 37 * i).astype(np.int32) for i in range(len(wants))]
    reqs = [client.send(p, m, ignore_eos=True) for p, m in zip(prompts, longs)]
    pending = [
        (at, [len(longs) + sum(len(w) for _, w in waves[:k]) + j for j in range(len(wave))])
        for k, (at, wave) in enumerate(waves)
    ]

    def watch(req):
        inner = req.emit

        def emit(tok, fin):
            inner(tok, fin)
            while pending and all(r.generated >= pending[0][0] or r.t_done is not None for r in reqs[: len(longs)]):
                for i in pending.pop(0)[1]:
                    reqs.append(client.send(prompts[i], wants[i], ignore_eos=True))

        req.emit = emit

    for r in reqs:
        watch(r)
    if hook is not None:
        hook(sched, eng, reqs)
    sched.start()
    try:
        with client.cv:
            assert client.cv.wait_for(
                lambda: len(reqs) == len(wants) and all(r.rid in client.done for r in reqs), 120
            ), "requests did not end"
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    texts = [client.out.get(r.rid, []) for r in reqs]
    right = [expected(p, m) for p, m in zip(prompts, wants)]
    return dict(cfg=cfg, eng=eng, sched=sched, reqs=reqs, reasons=[client.done[r.rid] for r in reqs], texts=texts, right=right,
                stats=sched.stats(), short={r.n - 1 for r in reqs if r.max_new <= 256}, by_start={r.n - 1: r for r in reqs})  # fmt: skip


def park_digest(run) -> str:
    import hashlib

    return hashlib.sha256(repr((run["eng"].ops, run["eng"].passes, run["texts"])).encode()).hexdigest()


# park_digest(park_run()) on the trunk before the park code (831b874a3b9; the same file loaded against that tree):
# every table write, every pass's blocks (rows and positions) and every token of the run with park off
PARK_OFF_DIGEST = "6d7cf1dfa4d96c787eec76b7e707ebf767c4136d5ab4c75547027aadc4c59953"


def test_park_off_is_todays_pass():
    """park_rows 0 (the default): the table writes, the layouts, the positions and the tokens of the run are the
    trunk's, pass for pass; nothing is parked; with 8 requests in decode a short answer is on a single row."""
    run = park_run()
    assert run["reasons"] == ["length"] * 10 and run["texts"] == run["right"]
    assert park_digest(run) == PARK_OFF_DIGEST
    s = run["stats"]
    assert (s["parks"], s["park_changes"], s["parked_now"], s["parked_s"]) == (0, 0, 0, 0.0) and s["park"]["rows"] == 0
    assert all(r.parks == 0 and r.parked_s == 0.0 for r in run["reqs"])
    crowded = [p for p in run["eng"].passes if len(p) == 8]
    assert crowded and all(len(rows) == 1 for p in crowded for _, rows, _ in p)  # (what the rule is for)
    assert park_digest(park_run(park_rows=0, park_short=256, park_max_s=2.0)) == PARK_OFF_DIGEST


@pytest.mark.parametrize("k, max_s", [(5, 0.0), (2, 0.0), (4, 0.0), (5, 2.0)])
def test_park_texts_and_rows(k, max_s):
    """With the rule on, the condition of the line: EVERY request's tokens are the tokens without it (the model's own
    text from its prompt), whoever waited and wherever its rows lay. While a short answer decodes, at most K requests
    have a row (short answers and requests before their first token aside); a short answer has block rows with 8
    requests in decode and needs fewer passes; the requests parked for the short answers return in the table write
    in which the last of them leaves; nothing is parked before its first token; the counters and the record."""
    off = park_run()
    seen = []

    def hook(sched, eng, reqs):
        inner = sched._park

        def park():
            changed = inner()
            bound = [r for r in sched.rows if r is not None]
            assert not any(r.parked and (r.t_first is None or r.max_new <= 256) for r in bound)
            assert sched._parked == sum(r.parked for r in bound)
            seen.append((len(eng.passes), changed, tuple(r.n - 1 for r in bound if r.parked), len(bound)))
            return changed

        sched._park = park

    run = park_run(hook=hook, park_rows=k, park_max_s=max_s)
    assert run["reasons"] == ["length"] * 10
    assert run["texts"] == run["right"] == off["texts"], "the committed tokens changed"
    eng, short, by_start = run["eng"], run["short"], run["by_start"]
    assert run["sched"]._parked == 0 and run["stats"]["parked_now"] == 0
    parks = sum(r.parks for r in run["reqs"])
    assert parks == run["stats"]["parks"] > 0 and all(r.parks == 0 for r in run["reqs"] if r.max_new <= 256)
    assert abs(sum(r.parked_s for r in run["reqs"]) - run["stats"]["parked_s"]) < 1e-6 and run["stats"]["parked_s"] > 0
    rec = run["sched"].record(max(run["reqs"], key=lambda r: r.parks), "length")
    assert rec["parks"] >= 1 and rec["parked_s"] > 0
    # at most K with a row while a short answer decodes (every long answer here has had its first token by then)
    with_short = [p for p in eng.passes if any(s in short for s, _, _ in p)]
    assert with_short and max(len(p) for p in with_short) == max(k, 2)
    for p in with_short:
        n_short = sum(s in short for s, _, _ in p)
        assert len(p) <= max(k, n_short), (len(p), k)
    # a short answer keeps block rows: 6 long answers + 2 short ones are in decode (8 requests), the pass has K blocks
    if max_s == 0.0:
        widest = {s: max(len(rows) for p in eng.passes for q, rows, _ in p if q == s) for s in short}
        assert all(w >= 2 for w in widest.values()), widest
        assert max(widest.values()) == 4 if k <= 4 else max(widest.values()) >= 2
        for s in short:
            assert by_start[s].passes_decode < off["by_start"][s].passes_decode, "a short answer did not gain a pass"
    # every change of the set is ONE table write before the pass; the last short answer's leaving brings everyone back
    order = []  # the ops with the pass index of each "blocks"
    n = 0
    for op in eng.ops:
        order.append((op, n))
        n += op == "blocks"
    for at, changed, parked, bound in seen:
        if changed:  # the pass with index ``at`` is the first on the new set: exactly one table write before it
            i = order.index(("blocks", at))
            assert order[i - 1][0] == "tables" and (i < 2 or order[i - 2][0] != "tables")
    last = max(i for i, p in enumerate(eng.passes) if any(s in short for s, _, _ in p))
    returned = 0  # ends of a wave of short answers at which requests were parked
    for wave_last in [
        i
        for i in range(len(eng.passes) - 1)
        if any(s in short for s, _, _ in eng.passes[i]) and not any(s in short for s, _, _ in eng.passes[i + 1])
    ]:
        behind = eng.passes[wave_last + 1]
        alive = {
            q for p in eng.passes[wave_last + 1 :] for q, _, _ in p if q not in short
        }  # (the long answers still decoding)
        returned += any(parked for at, _, parked, _ in seen if at == wave_last)
        assert {s for s, _, _ in behind} == alive, "the parked requests did not return with the last short answer"
        assert all(not parked for at, _, parked, _ in seen if at == wave_last + 1)
    assert last < len(eng.passes) - 1 and returned >= 1
    # the passes counted by (conversations with a row, rows in use)
    joint = run["stats"]["passes_by_users_rows"]
    assert sum(v[0] for v in joint.values()) == run["stats"]["decode_passes"] == len(eng.passes)
    assert run["stats"]["table_writes"] == eng.ops.count("tables") and run["stats"]["park_changes"] == sum(
        c for _, c, _, _ in seen
    )
    run["sched"].store.check()
    assert all(c.pins == 0 and c.row is None for c in run["sched"].store.conversations.values())


def test_park_limit_holds():
    """park_max_s on a clock that a decode pass advances by one second: a request is without a row for at most that
    many passes at a time and then has a row in at least as many, while the short answers go on; the tokens are the
    model's."""
    import time as real_time

    from models.experimental.hy4_preview.fused.serve import scheduler as sched_mod

    class Clock:
        t = 0.0

        def perf_counter(self):
            return self.t

        def __getattr__(self, name):
            return getattr(real_time, name)

    clock, cap = Clock(), 5
    saved = sched_mod.time
    sched_mod.time = clock
    try:
        run = park_run(waves=((40, (250, 256)),), clock=clock, park_rows=5, park_max_s=float(cap))
    finally:
        sched_mod.time = saved
    assert run["reasons"] == ["length"] * 8 and run["texts"] == run["right"]
    eng, short = run["eng"], run["short"]
    stretches, capped = [], 0
    for r in run["reqs"]:
        if r.max_new <= 256:
            assert r.parks == 0
            continue
        s = r.n - 1
        inside = [any(q == s for q, _, _ in p) for p in eng.passes]
        first, end = inside.index(True), len(inside) - inside[::-1].index(True)
        runs, i = [], first
        while i < end:  # runs of passes with and without a row between its first and its last pass
            j = i
            while j < end and inside[j] == inside[i]:
                j += 1
            runs.append((inside[i], j - i))
            i = j
        assert len([1 for has, _ in runs if not has]) == r.parks
        for n, (has, length) in enumerate(runs):
            if has:
                continue
            stretches.append(length)
            assert length <= cap, (s, runs)
            if length == cap and n + 1 < len(runs) - 1:  # ended by the limit: a row for at least as long behind it
                capped += 1
                assert runs[n + 1][1] >= cap, (s, runs)
    assert stretches and max(stretches) == cap and capped > 0
    with_short = [p for p in eng.passes if any(s in short for s, _, _ in p)]
    assert max(len(p) for p in with_short) <= 5 + 3  # (a request that keeps its row behind the limit is beyond K)
    assert run["stats"]["parked_now"] == 0 and abs(run["stats"]["parked_s"] - sum(stretches)) < 1e-6


def test_park_cancel_of_a_parked_request():
    """A client's cancel of a request that is parked: it ends as cancelled with the tokens it had, its place and its
    frames are free, the others' tokens are the model's, nothing stays parked."""
    cancelled = []

    def hook(sched, eng, reqs):
        inner = sched._park

        def park():
            changed = inner()
            if not cancelled:
                for r in sched.rows:
                    if r is not None and r.parked:
                        cancelled.append((r, r.generated, len(eng.passes)))
                        sched.cancel(r)  # (seen by the loop before its next pass: the request is parked then)
                        break
            return changed

        sched._park = park

    run = park_run(hook=hook, park_rows=5)
    (victim, had, at) = cancelled[0]
    for r, why, text, right in zip(run["reqs"], run["reasons"], run["texts"], run["right"]):
        if r is victim:
            assert why == "cancelled" and len(text) == had < r.max_new and text == right[:had]
            assert r.parks == 1 and not r.parked and r.parked_s > 0 and r.row is None
        else:
            assert why == "length" and text == right
    assert not any(q == victim.n - 1 for p in run["eng"].passes[at:] for q, _, _ in p)  # no row after it was parked
    s = run["stats"]
    assert (s["cancelled"], s["done"], s["parked_now"]) == (1, 9, 0) and s[
        "parks"
    ] > 1  # (the next longest waited in its place)
    run["sched"].store.check()
    assert all(c.pins == 0 and c.row is None for c in run["sched"].store.conversations.values())


def test_park_set_while_serving_and_without_blocks():
    """Scheduler.set_park (POST /admin/model?park_rows=): from the next decode pass on; switched off, whoever is
    parked returns in that pass. Without verify blocks nobody is parked (one row and one token a pass whoever else
    decodes). The tokens are the model's."""
    marks = {}

    def hook(sched, eng, reqs):
        sched.set_park(5, max_s=0.0)
        inner = sched._park

        def park():
            changed = inner()
            if "off" not in marks and sched._parked:
                marks["off"], marks["parked"] = len(eng.passes), sched._parked
                sched.park = (0, sched.park[1], sched.park[2])  # (what the loop does with set_park(0) before a pass)
            elif "off" in marks and "back" not in marks:
                marks["back"] = (len(eng.passes), sched._parked, changed)
            return changed

        sched._park = park

    run = park_run(hook=hook)
    assert run["reasons"] == ["length"] * 10 and run["texts"] == run["right"]
    assert run["stats"]["park"] == dict(rows=0, short=256, max_s=0.0) and run["stats"]["parks"] == marks["parked"] >= 1
    assert marks["back"] == (marks["off"] + 1, 0, True)  # one pass on K = 5, then everyone has a row again
    plain = park_run(park_rows=2, block_max=1)
    assert plain["reasons"] == ["length"] * 10 and plain["texts"] == plain["right"]
    assert plain["stats"]["parks"] == 0 and plain["stats"]["block_max"] == 1


@pytest.mark.parametrize(
    "k, max_s, stops", [(5, 0.0, False), (2, 0.0, False), (5, 0.002, False), (2, 0.0, True), (1, 0.0, True)]
)
def test_park_on_the_walk(k, max_s, stops):
    """The engine that serves (HY4_DM_WALK=1: the device walks the blocks, a pass on an unchanged layout is queued
    ahead; test_device_walk's emulated chips, whose cache knows which rows were written from the right token): with
    the rule on every request's tokens are the text, no pass is unexplained, a change of the set of parked requests
    is a host-written pass and is counted with its reason, nothing is queued at the end. stops: the short answers end
    on a stop token, which the loop sees one pass late: the pass queued ahead then ran for the short answers alone,
    that is for nobody, and the pass behind it brings the parked requests back."""
    from models.experimental.hy4_preview.fused.serve.tests import test_device_walk as TW

    wants = [3000, 2600, 2200, 2800, 2400, 2000] + [90, 200, 64, 150, 120, 256]
    later = set(range(6, len(wants)))
    ends = {i: wants[i] - 7 * (i - 5) for i in later} if stops else {}
    eng, sched, reqs, reasons, client = TW.run_walk(
        wants, ends, later=later, park_rows=k, park_max_s=max_s, block_rule="short", timeout=300
    )
    assert sched.fatal is None, sched.fatal
    for i, (req, why) in enumerate(zip(reqs, reasons)):
        got = client.out.get(req.rid, [])
        assert why == ("stop" if i in ends else "length"), (i, why)
        assert got == TW.text_of(
            eng, req, ends[i] - 1 if i in ends else wants[i]
        ), f"request {i}: the committed tokens are the text"
    c = eng.wd.c
    assert c["mismatch"] == 0 and c["fallback"] == 0 and not eng.problems, eng.problems
    assert c["host"] == eng.host_writes and c["host"] + c["device"] == sched.c["decode_passes"]
    hosts = {k_[10:]: v for k_, v in sched.c.items() if k_.startswith("walk_host_")}
    assert sum(hosts.values()) == c["host"], (hosts, c)
    assert sched.c["parks"] > 0 and sched._parked == 0 and all(r.parks == 0 for r in reqs[6:])
    assert c["device"] > c["host"]  # (most passes are still the device's own)
    if stops:  # (the stop tokens were seen a pass late: rows that ran for an ended request, passes that ran for nobody)
        assert c["stale_rows"] > 0 and sched.c["park_changes"] > 0
        assert k > 1 or c["dropped"] > 0  # (K 1: the short answers alone have rows; behind the last one's stop: nobody)
    else:  # (host-written for the set alone: behind the pass in which the last short answer could end, or the limit)
        assert hosts.get("park", 0) > 0
    assert not eng.wd.in_flight and eng.queued is None
    print(f"\nHY4_PARK walk K {k} limit {max_s} s: {sched.c['decode_passes']} decode passes, host-written {c['host']} by why {hosts}, "
          f"parks {sched.c['parks']}, set changes {sched.c['park_changes']}, table writes {sched.c['table_writes']}, stale rows {c['stale_rows']}, dropped {c['dropped']}")  # fmt: skip


def test_park_on_the_walk_cancel_of_a_parked_request():
    import time

    from models.experimental.hy4_preview.fused.serve.tests import test_device_walk as TW

    # (answers of up to 6,000 tokens count as short here: they decode long enough for the test's thread to find a
    # parked request and cancel it while it is parked)
    wants = [30000, 26000, 22000, 28000, 24000, 20000] + [5000, 6000]
    cfg = ServeConfig.load(time_scale=0.0, pass_rows=True, rows=8, block_max=4, kv_tokens=400 * FRAME, accept_seed=3,
                           park_rows=5, park_short=6000, park_max_s=0.0, block_rule="short")  # fmt: skip
    eng = TW.WalkEngine(cfg)
    sched = Scheduler(cfg, eng, eos_id=TW.EOS)
    client = Client(sched)
    rng = np.random.default_rng(3)
    reqs = []
    for i, m in enumerate(wants):
        n = 4100 + 300 * i + int(rng.integers(0, 50))
        eng.last[n - 1] = n - 1 + m - 1
        reqs.append((rng.integers(1000, 120000, n).astype(np.int32), m))
    sent = [client.send(p, m) for p, m in reqs[:6]]
    sched.start()
    try:
        time.sleep(0.005)
        sent += [client.send(p, m) for p, m in reqs[6:]]
        victim = None
        for _ in range(200000):
            victim = next((r for r in sent[:6] if r.parked), None)
            if victim is not None or all(r.t_done is not None for r in sent[6:]):
                break
            time.sleep(0.0002)
        assert victim is not None, "no request was parked while the short answers decoded"
        had = victim.generated
        sched.cancel(victim)
        reasons = client.wait(*sent, timeout=300)
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    for r, why, (_, m) in zip(sent, reasons, reqs):
        got = client.out.get(r.rid, [])
        assert got == TW.text_of(eng, r, len(got))
        assert (why, len(got)) == ("length", m) if r is not victim else why == "cancelled" and had <= len(got) < m
    assert eng.wd.c["mismatch"] == 0 and not eng.problems and sched._parked == 0 and not eng.wd.in_flight
    sched.store.check()


def test_park_in_the_simulator():
    """sim_blocks.BlockSim behind the same configuration fields calls the SAME rule (policy.park_rows) as the
    Scheduler; on the recorded AgentX workload the rule raises the per-user figure (the short answers' rate) and
    leaves the first-token median where it is; off, the simulator's run is unchanged by the code."""
    from pathlib import Path

    from models.experimental.hy4_preview.fused.serve import policy as pol
    from models.experimental.hy4_preview.fused.serve import sim_blocks as SB

    calls = {"sim": 0, "sched": 0}
    inner = pol.park_rows

    def counted(users, *a, **kw):
        who = sys._getframe(1).f_globals["__name__"].rsplit(".", 1)[-1]
        calls["sim" if who == "sim_blocks" else "sched"] += 1
        return inner(users, *a, **kw)

    pol.park_rows = counted
    try:
        run = park_run(park_rows=5)
        assert run["texts"] == run["right"] and calls["sched"] > 0 and calls["sim"] == 0
        path = Path("generated/hy4_preview/serve_runs/g50e_r4_fast")
        if not (path / "agentx" / "profile_export.jsonl").exists():
            pytest.skip("the recorded workload is not on this host")
        reqs, trees = SB.load(path)
        base = dict(rows=8, block_max=4, pass_a_s=0.0203, pass_b_s=0.00102, prefill_pass_s=0.96, prefill_per_token_s=0.0,
                    prefill_per_context_token_s=0.0, kv_tokens=391 * FRAME, policy="guard", policy_k=256, max_wait_s=7.0, queue="sjf",
                    prefill_cap=8, draft_pass_s=0.0, accept_hist=(16, 28, 21, 35))  # fmt: skip
        out = {}
        for name, over in (
            ("off", {}),
            ("k5", dict(park_rows=5, park_max_s=0.0)),
            ("k5cap", dict(park_rows=5, park_max_s=2.0)),
            ("k8", dict(park_rows=8)),
        ):
            cfg = ServeConfig.load(**base, **over)
            before = calls["sim"]
            sim = SB.BlockSim(reqs, trees, cfg, 8, 930.0, hold_truncated=True, stop_arrivals_at=900.0, verify=4)
            r = out[name] = sim.run()
            assert (calls["sim"] > before) == (name != "off")
            assert sum(r["passes_by_users_rows"].values()) == r["decode_passes"]
            rate = lambda lo, hi: [(x.req.osl - 1) / (x.done - x.first) for x in sim.runs
                                   if x.done is not None and x.first is not None and x.done > x.first and lo < x.req.osl <= hi]  # fmt: skip
            r["short_rate"] = sum(rate(32, 256)) / max(1, len(rate(32, 256)))
    finally:
        pol.park_rows = inner
    off, k5, cap, k8 = out["off"], out["k5"], out["k5cap"], out["k8"]
    assert (
        off["parks"] == 0 == k8["parks"]
        and k8["per_user_avg"] == off["per_user_avg"]
        and k8["decode_passes"] == off["decode_passes"]
    )
    assert k5["parks"] > 20 and k5["park_changes"] > 20 and k5["parked_s"] > 0 and cap["parks"] >= k5["parks"]
    assert k5["short_rate"] > off["short_rate"] * 1.05 and k5["per_user_avg"] > off["per_user_avg"] + 1.0
    assert cap["per_user_avg"] > off["per_user_avg"] + 1.0 and abs(k5["ttft_p50"] - off["ttft_p50"]) < 0.5
    print(f"\nHY4_PARK simulator (r4's workload, pass 20.3 + 1.02 x rows): per user / E2E off {off['per_user_avg']:.1f} / {off['e2e_avg']:.1f}, "
          f"K 5 {k5['per_user_avg']:.1f} / {k5['e2e_avg']:.1f}, K 5 and 2 s {cap['per_user_avg']:.1f} / {cap['e2e_avg']:.1f}; "
          f"answers of 33..256 tokens {off['short_rate']:.1f} -> {k5['short_rate']:.1f}; parks {k5['parks']}, {cap['parks']}")  # fmt: skip
