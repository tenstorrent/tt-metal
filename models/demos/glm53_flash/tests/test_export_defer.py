# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM53F_EXPORT_DEFER (tt-blaze G53F-0326 follow-up): the deferred export finish's policy, a model of the runner on the
engine's socket (acks in order, never a wait with acks owed that the engine needs), and the deferred host-store put.
No device, no ttnn:

    pytest --noconftest models/demos/glm53_flash/tests/test_export_defer.py
"""

from __future__ import annotations

import random
from collections import deque

import pytest
import torch

from models.demos.glm53_flash.tests.test_prefix_reuse import C, toks
from models.demos.glm53_flash.tests.test_prefix_reuse_multi import StoreDevice, run
from models.demos.glm53_flash.tt.runners.export_defer import DeferredExport, may_hold
from models.demos.glm53_flash.tt.runners.prefix_reuse import LAST_CHUNK_FLAG, MARKED_FLAG


# ------------------------------------------------------------------------------------------------- the policy
def test_only_a_marked_full_not_last_chunk_may_be_held():
    assert may_hold(False, 0, 12288, 12288)
    assert not may_hold(True, 0, 12288, 12288), "the burst's last chunk: the engine sends nothing until its acks"
    assert not may_hold(None, 0, 12288, 12288), "an unmarked header may be the last"
    assert not may_hold(False, 12288, 20000, 12288), "a ragged chunk is always a burst's last"
    assert not may_hold(False, 5, 5, 12288), "an empty chunk"


def _held(d, start=0, end=C, rid=0):
    ran = []
    d.hold(lambda: ran.append((start, end)), start, end, rid)
    return ran


def test_the_continuation_runs_the_held_finish_after_its_dispatch():
    d = DeferredExport()
    ran = _held(d)
    d.before_chunk(C, computed=True)
    assert ran == [] and d.held is not None, "the continuation keeps it held until its own dispatch"
    assert d.after_dispatch() and ran == [(0, C)]
    assert d.held is None and d.overlapped == 1
    assert not d.after_dispatch(), "nothing held: nothing runs"


@pytest.mark.parametrize("start,computed", [(0, True), (2 * C, True), (C, False)])
def test_anything_else_runs_it_first(start, computed):
    d = DeferredExport()
    ran = _held(d)
    d.before_chunk(start, computed=computed)
    assert ran == [(0, C)] and d.held is None and d.in_order == 1


def test_a_second_hold_without_a_finish_is_a_bug():
    d = DeferredExport()
    _held(d)
    try:
        _held(d, C, 2 * C)
    except AssertionError:
        return
    raise AssertionError("a second hold over an unfinished one was accepted")


@pytest.mark.parametrize(
    "head,kept",
    [
        ((MARKED_FLAG, C, 2 * C), True),  # the continuation is already in the socket
        ((MARKED_FLAG | LAST_CHUNK_FLAG, C, C + 100), True),  # ... and it is the burst's (ragged) last
        (None, False),  # nothing waiting: an aborted burst, or the engine is behind
        ((MARKED_FLAG, 0, C), False),  # a new prompt (the held burst ended without a last chunk)
        ((MARKED_FLAG, C, C), False),  # an empty chunk
        ((-1, -1, -1), False),  # the shutdown sentinel
        ((-2, -2, -2), False),  # a warm-up sentinel
    ],
)
def test_the_socket_guard_keeps_it_only_for_the_waiting_continuation(head, kept):
    d = DeferredExport(probe=lambda: head)
    ran = _held(d)
    assert d.before_socket_wait() == ("kept" if kept else "drained")
    assert ran == ([] if kept else [(0, C)])


def test_no_probe_or_a_failing_probe_drains_before_every_wait():
    d = DeferredExport()
    ran = _held(d)
    assert d.before_socket_wait() == "drained" and ran == [(0, C)]

    def boom():
        raise RuntimeError("noc read failed")

    logs = []
    d = DeferredExport(probe=boom, log=logs.append)
    ran = _held(d)
    assert d.before_socket_wait() == "drained" and ran == [(0, C)]
    assert d.probe is None and "noc read failed" in d.probe_error and logs
    assert d.before_socket_wait() == "idle"


# ------------------------------------------------------------------------------------------------- runner x engine
class Engine:
    """tt-d-gen's prefill side as the runner sees it: a burst's chunks are pushed back to back into the H2D socket (the
    chunk FIFO holds several), a request's NEXT burst only once every chunk of the previous one is acknowledged (the
    landing / slot release waits for its acks: G53F-0309). An aborted burst stops sending; its chunks still retire."""

    def __init__(self, bursts, fifo=8):
        self.bursts = deque(bursts)  # each: list of (start, end, last flag or None for unmarked)
        self.socket: deque = deque()
        self.sent: list = []  # every pushed chunk, in order
        self.acked: list = []  # chunk indexes, in ack order
        self.fifo = fifo
        self.cur = None

    def pump(self):
        while True:
            if self.cur is None:
                if not self.bursts or len(self.acked) < len(self.sent):
                    return  # the next burst only after every chunk sent so far is acknowledged
                self.cur = deque(self.bursts.popleft())
            if not self.cur or len(self.sent) - len(self.acked) >= self.fifo:
                if not self.cur:
                    self.cur = None
                    continue
                return
            s, e, last = self.cur.popleft()
            word = 0 if last is None else (MARKED_FLAG | (LAST_CHUNK_FLAG if last else 0))
            self.socket.append((len(self.sent), word, s, e))
            self.sent.append((s, e))

    def probe(self):
        return None if not self.socket else self.socket[0][1:]

    def ack(self, idx):
        assert idx == len(self.acked), f"ack of chunk {idx} out of order (expected {len(self.acked)})"
        self.acked.append(idx)


def serve(engine, defer: DeferredExport):
    """The runtime's loop with GLM53F_EXPORT_DEFER: the socket guard, then prefill_chunk's order of calls."""
    writes = []
    while True:
        engine.pump()
        defer.before_socket_wait()
        engine.pump()
        if not engine.socket:
            if len(engine.acked) < len(engine.sent):
                raise AssertionError(f"DEADLOCK: the runner blocks on the socket owing acks {engine.acked[-1:]}..")
            if not engine.bursts and engine.cur is None:
                return writes
            raise AssertionError("the engine has bursts left but sent nothing")
        idx, word, s, e = engine.socket.popleft()
        last = None if not word & MARKED_FLAG else bool(word & LAST_CHUNK_FLAG)
        defer.before_chunk(s, computed=e > s)
        if e <= s:  # an empty chunk: acks only
            engine.ack(idx)
            continue
        defer.after_dispatch()  # (the model was dispatched just before)

        def finish(idx=idx, s=s, e=e):
            writes.append((s, e))
            engine.ack(idx)

        if may_hold(last, s, e, C):
            defer.hold(finish, s, e, idx)
        else:
            finish()


def prompt(n, marked=True, abort_after=None):
    parts = [(s, min(n, s + C)) for s in range(0, n, C)]
    out = [(s, e, (k == len(parts) - 1) if marked else None) for k, (s, e) in enumerate(parts)]
    return out if abort_after is None else out[:abort_after]  # aborted: no last chunk ever comes


@pytest.mark.parametrize("probe", [True, False])
def test_every_ack_goes_out_in_order_and_no_wait_owes_one(probe):
    bursts = [
        prompt(4 * C),  # full last chunk
        prompt(3 * C + 100),
        prompt(C - 4),
        prompt(5 * C, abort_after=2),  # aborted mid-burst: chunk 1 is held and no chunk follows
        [(0, 0, True)],  # a declined request's empty chunk
        prompt(2 * C, marked=False),  # an engine without mark_last_chunk: nothing held
        prompt(6 * C + 7),
    ]
    eng = Engine(bursts)
    d = DeferredExport()
    if probe:
        d.probe = eng.probe
    writes = serve(eng, d)
    assert eng.acked == list(range(len(eng.sent)))
    assert writes == [(s, e) for s, e in eng.sent if e > s], "every non-empty chunk exported once, in order"
    assert d.held is None
    if probe:
        assert d.overlapped >= 10, d.summary()
        assert d.drained == 1, "only the aborted burst drains at a socket wait"
    else:
        assert d.overlapped == 0, "without a probe nothing overlaps"


def test_fuzz_bursts_never_deadlock():
    rng = random.Random(0)
    for _ in range(200):
        bursts = []
        for _ in range(rng.randint(1, 8)):
            n = rng.choice([0, rng.randint(1, C), rng.randint(C, 6 * C), rng.randint(1, 6) * C])
            if n == 0:
                bursts.append([(0, 0, True)])
                continue
            k = -(-n // C)
            bursts.append(
                prompt(
                    n,
                    marked=rng.random() > 0.1,
                    abort_after=rng.randint(1, k) if rng.random() < 0.2 and k > 1 else None,
                )
            )
        eng = Engine(bursts, fifo=rng.randint(1, 8))
        d = DeferredExport(probe=eng.probe if rng.random() > 0.2 else None)
        writes = serve(eng, d)
        assert eng.acked == list(range(len(eng.sent)))
        assert writes == [(s, e) for s, e in eng.sent if e > s]


# ------------------------------------------------------------------------------------------------- the deferred store put
def run_deferred(dev, pr, tokens, *, marks=True, pending=None):
    """``run`` with the runtime's deferred order: a computed full not-last chunk's store put waits until the next chunk
    of the prompt has begun (and computed); anything else puts at once. Returns the same per-chunk record."""
    did = []
    parts = [(s, min(len(tokens), s + C)) for s in range(0, len(tokens), C)]
    held = pending if pending is not None else []
    for k, (s, e) in enumerate(parts):
        ids = tokens[s:e]
        last = (k == len(parts) - 1) if marks else None
        n_restored = pr.stats.restored_chunks
        if held and not (held[0][1] == s):
            held.pop()[2]()  # in order
        if pr.begin_chunk(torch.tensor(ids), s, e, last):
            if held:
                held.pop()[2]()
            did.append("R" if pr.stats.restored_chunks > n_restored else "S")
        else:
            dev.prefill(ids, s)
            pr.end_compute(torch.tensor(ids), s, e)
            if held:
                held.pop()[2]()  # after the dispatch
            dev.export(s, e)
            ticket = pr.store_ticket(s, e)
            rows = [dev.rows[p] for p in range(s, e)]

            def put(ticket=ticket, ids=ids, s=s, e=e, rows=rows):
                pr.store_rows_ticket(ticket, torch.tensor(ids), s, e, rows, 1)

            if may_hold(last, s, e, C):
                held.append((s, e, put))
            else:
                put()
            did.append("C")
        if last:
            pr.flush_spills()
    if held:  # the socket guard: nothing of this prompt follows
        held.pop()[2]()
    return did


def test_the_deferred_store_put_keeps_the_store_and_the_reuse_identical():
    rng = random.Random(7)
    for trial in range(20):
        convs = [toks(rng.randint(1, 5) * C + rng.randint(0, C - 1), 100 + c) for c in range(3)]
        sequence = []
        for _ in range(12):
            c = rng.randrange(3)
            convs[c] = convs[c] + toks(rng.randint(1, 2 * C), rng.randint(0, 10**6))
            sequence.append(list(convs[c]))
        out = []
        for deferred in (False, True):
            dev, pr, _ = _setup()
            did = [(run_deferred if deferred else run)(dev, pr, t) for t in sequence]
            entries = {h: (e.parent, e.start, e.end, e.children, e.stamp) for h, e in pr.store.entries.items()}
            out.append((did, entries, dict(dev.slab), pr.stats.restored_chunks, pr.stats.skipped_chunks))
        assert out[0] == out[1], f"trial {trial}: the deferred put changed what the store holds or what was reused"


def _setup():
    dev = StoreDevice(8)
    return dev, dev.retention(C, 8), []
