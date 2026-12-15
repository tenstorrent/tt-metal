# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of tt/admit_shadow.py (DSV41_ADMIT_*) and of the APC hook's prehash / peek cache: the shadow queue's budget rules, and that
plans, page tables and index state are identical with the admission work computed ahead and without it. No device, no ttnn/torch.
Run:  python_env/bin/python -m pytest models/demos/blackhole/deepseek_v41_flash/tests/test_admit_shadow_cpu.py -q"""
import importlib.util
import os
import random

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AS = _load("admit_shadow_under_test", "../tt/admit_shadow.py")
AP = _load("apc_paged_admit_under_test", "../tt/apc_paged.py")
C = 512


class Clock:
    """a manual clock: work functions advance it by their cost"""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def work(self, ms, log=None, tag=None):
        def fn():
            self.t += ms / 1e3
            if log is not None:
                log.append(tag)

        return fn


# ---- shadow queue ------------------------------------------------------------------------------------------------------------------------------------


def test_fifo_dedupe_and_drop():
    clk, log = Clock(), []
    q = AS.ShadowQueue(cap_ms=100, guard_ms=0, must_in_budget=False, clock=clk)
    assert q.add("a", "prehash", clk.work(1, log, "a"))
    assert not q.add("a", "prehash", clk.work(1, log, "a2"))  # (a queued key keeps its place and function)
    q.add("b", "prehash", clk.work(1, log, "b"))
    q.add("c", "prehash", clk.work(1, log, "c"))
    assert q.drop("b") and not q.drop("b")
    q.run()
    assert log == ["a", "c"] and len(q) == 0 and q.stats["dup"] == 1 and q.stats["dropped"] == 1


def test_optional_work_waits_for_a_budget_that_fits_it():
    clk, log = Clock(), []
    q = AS.ShadowQueue(cap_ms=5, guard_ms=0, must_in_budget=False, clock=clk)
    q.add("x", "prehash", clk.work(4, log, "x"))
    q.run()  # (no estimate yet: runs, and teaches the queue that a prehash costs 4 ms)
    q.add("y", "prehash", clk.work(4, log, "y"))
    q.add("z", "prehash", clk.work(4, log, "z"))
    spent = q.run()
    assert (
        log == ["x", "y"] and spent == pytest.approx(4.0) and q.pending() == ["z"]
    )  # (z's 4 ms does not fit the 1 ms left)
    assert q.stats["deferred"] == 1
    q.run()
    assert log == ["x", "y", "z"]


def test_a_prebind_runs_in_the_first_shadow_whatever_the_budget():
    clk, log = Clock(), []
    q = AS.ShadowQueue(cap_ms=2, guard_ms=0, must_in_budget=False, clock=clk)
    q.est["prebind"] = 70.0
    q.add(("prebind", "R"), "prebind", clk.work(70, log, "R"), must=True)
    spent = q.run()
    assert log == ["R"] and spent == pytest.approx(70.0) and q.stats["overrun_ms"] == pytest.approx(68.0)


def test_prebind_in_budget_is_held_then_flushed_at_the_forward():
    clk, log = Clock(), []
    q = AS.ShadowQueue(cap_ms=2, guard_ms=0, must_in_budget=True, clock=clk)
    q.est["prebind"] = 70.0
    q.add(("prebind", "R"), "prebind", clk.work(70, log, "R"), must=True)
    q.add("h", "prehash", clk.work(1, log, "h"))
    q.run()
    assert log == ["h"] and q.pending("prebind") == [("prebind", "R")]
    assert q.flush_must() == 1 and log == ["h", "R"] and q.stats["ran_flush"] == 1


def test_flush_runs_must_items_only():
    clk, log = Clock(), []
    q = AS.ShadowQueue(cap_ms=0, guard_ms=0, must_in_budget=True, clock=clk)
    q.est["prehash"] = 1.0
    q.add("h", "prehash", clk.work(1, log, "h"))
    q.add(("prebind", "R"), "prebind", clk.work(1, log, "R"), must=True)
    q.flush_must()
    assert log == ["R"] and q.pending() == ["h"]


def test_budget_follows_the_device_time_left_after_the_shadow():
    q = AS.ShadowQueue(cap_ms=8, guard_ms=0.5, must_in_budget=False, clock=Clock())
    q.note_wait(spent_ms=3.0, wait_ms=20.0)  # (device had 23 ms of work after the traces: the cap applies)
    assert q.budget == pytest.approx(8.0)
    q.note_wait(spent_ms=3.0, wait_ms=0.1)  # (the shadow work ran past the device: next budget 2.6 ms)
    assert q.budget == pytest.approx(2.6)
    q.note_wait(spent_ms=0.0, wait_ms=0.0)
    assert q.budget == 0.0


def test_a_failing_item_is_counted_and_the_round_goes_on():
    clk, log = Clock(), []
    q = AS.ShadowQueue(cap_ms=10, guard_ms=0, must_in_budget=False, clock=clk, log=log.append)

    def boom():
        raise RuntimeError("x")

    q.add("bad", "prehash", boom)
    q.add("ok", "prehash", clk.work(1, log, "ok"))
    q.run()
    assert q.stats["failed"] == 1 and "ok" in log and any("failed" in str(x) for x in log)


def test_module_off_is_a_no_op():
    AS.reset(on=False)
    assert AS.round_shadow() is None and AS.flush_must() == 0
    AS.round_waited(None)
    q = AS.reset(cap_ms=5, guard_ms=0, must_in_budget=False, on=True)
    ran = []
    q.add("a", "prehash", lambda: ran.append(1))
    tok = AS.round_shadow()
    AS.round_waited(tok)
    assert ran == [1] and tok is not None
    AS.reset(on=False)


# ---- prehash and peek cache: identical plans, page tables and index state ------------------------------------------------------------------------------


def _mk():
    return AP.BlockIndex(rows=2, users_per_row=3, pages_per_row=600, halo_a=24, halo_b=8, key_slots=96, zone=2560)


def _state(idx):
    """everything a plan or a bind can change: blocks, pages, slots, reservations, counters (the chain-cache counters excluded)"""
    rows = []
    for r in idx._rows:
        rows.append(
            (
                sorted(
                    (d, b.id, tuple(b.pages), b.key_slot, b.halo_a, b.halo_b, b.refs, b.state)
                    for d, b in r.blocks.items()
                ),
                tuple(r.free_pages),
                tuple(r.free_key),
                tuple(r.free_a),
                tuple(r.free_b),
                tuple(r.lru),
                tuple(r.a_lru),
                tuple(r.b_lru),
            )
        )
    reqs = sorted((rid, q.state, q.row, q.user, tuple(sorted(q.priv)), tuple(q.pages)) for rid, q in idx._reqs.items())
    ctr = {k: v for k, v in idx.counters.items() if not k.startswith("chain_")}
    return rows, reqs, sorted(idx._reserved.items()), ctr


def _plan_t(p):
    return (p.hit_tokens, p.row, p.user, p.block_ids, p.page_ids, p.key_slots, p.halo_a, p.halo_b)


def _drive(idx, hook, rid, t, queue, rng, pre):
    """one request the model's way (plan -> bind -> pages -> chunks), the plan through the hook; ``pre``: its plan inputs prehashed in
    a shadow pass first (with other queued work in between)"""
    e = len(t)
    if pre:
        hook.prepare(rid, t, e, queue=queue)
        if rng.random() < 0.5:
            queue.run(budget_ms=1e9)
    if queue is not None:
        queue.run(budget_ms=1e9)
    hit, row = hook.plan_hit(rid, t, e)
    plan = idx.reservation(rid) if hit else None
    user = None
    if not hit:
        user = next(u for r in range(idx.rows) for u in idx.free_users(r))
    b = idx.bind(rid, hit, user=user) if not hit else idx.bind(rid, hit)
    idx.restored(rid)
    pt = idx.page_table(rid, e)
    for st in range(hit, e // C * C, C):
        cp = idx.begin_chunk(rid, st, st + C, t, e)
        if cp is not None:
            idx.finish_chunk(cp)
    return (
        hit,
        row,
        None if plan is None else _plan_t(plan),
        b,
        tuple(np.asarray(pt).tolist()) if pt is not None else None,
    )


def _trace(seed, n=40):
    """prompts that share prefixes (agent-like: each turn extends an earlier one), lengths across the 512 grid"""
    rng = random.Random(seed)
    base = [np.random.default_rng(seed * 100 + i).integers(1, 100000, size=12000, dtype=np.int64) for i in range(4)]
    out, prev = [], {}
    for i in range(n):
        k = rng.randrange(4)
        L = prev.get(k, rng.randrange(600, 3000)) + rng.randrange(0, 2500)
        L = min(L, 12000)
        prev[k] = L
        out.append((f"r{i}", base[k][:L].copy(), rng.random() < 0.7))
    return out


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_prehash_leaves_plans_page_tables_and_state_identical(seed):
    rngA, rngB = random.Random(seed), random.Random(seed)
    A, B = _mk(), _mk()
    hA, hB = AP.ApcPagedHook(A), AP.ApcPagedHook(B)
    clk = Clock()
    qB = AS.ShadowQueue(cap_ms=1e9, guard_ms=0, must_in_budget=False, clock=clk)
    live = []
    for rid, t, release in _trace(seed):
        ra = _drive(A, hA, rid, t, None, rngA, pre=False)
        rb = _drive(B, hB, rid, t, qB, rngB, pre=True)
        assert ra == rb, rid
        assert _state(A) == _state(B), rid
        live.append(rid)
        if release or len(live) > 4:
            x = live.pop(0)
            A.release(x)
            B.release(x)
            assert _state(A) == _state(B)
    assert B.counters.get("chain_cached", 0) > 0  # (the plans did read what the shadow hashed)


@pytest.mark.parametrize("seed", [5, 6])
def test_prehash_of_requests_that_never_plan_changes_nothing(seed):
    """prepared requests that are aborted while waiting (never planned) only fill bounded caches"""
    A, B = _mk(), _mk()
    hA, hB = AP.ApcPagedHook(A), AP.ApcPagedHook(B)
    qB = AS.ShadowQueue(cap_ms=1e9, guard_ms=0, must_in_budget=False, clock=Clock())
    rng = random.Random(seed)
    for rid, t, release in _trace(seed, n=30):
        if rng.random() < 0.3:
            hB.prepare("ghost-" + rid, t[: max(600, len(t) // 2)], max(600, len(t) // 2), queue=qB)
            qB.run(budget_ms=1e9)
            continue
        assert _drive(A, hA, rid, t, None, rng, pre=False) == _drive(B, hB, rid, t, qB, rng, pre=True)
        assert _state(A) == _state(B)
        A.release(rid)
        B.release(rid)


@pytest.mark.parametrize("seed", [7, 8])
def test_peek_cache_answers_like_the_uncached_peek(monkeypatch, seed):
    idx = _mk()
    h = AP.ApcPagedHook(idx)
    rng = random.Random(seed)
    for rid, t, _rel in _trace(seed, n=30):
        n = len(t)
        monkeypatch.setenv("DSV41_ADMIT_PEEK_CACHE", "0")
        off = h.peek_home(rid, t, n)
        st0 = _state(idx)
        monkeypatch.setenv("DSV41_ADMIT_PEEK_CACHE", "1")
        on = h.peek_home(rid, t, n)
        on2 = h.peek_home(rid, t, n)  # (now from the cache)
        assert off == on == on2 and _state(idx) == st0, rid
        if rng.random() < 0.8:
            _drive(idx, h, rid, t, None, rng, pre=False)
            idx.release(rid)


def test_prepare_without_a_queue_is_declined(monkeypatch):
    monkeypatch.delenv("DSV41_ADMIT_PREHASH", raising=False)
    h = AP.ApcPagedHook(_mk())
    assert h.prepare("r", np.arange(1, 2000), 1999, queue=None) is False


def test_p_slot_watchdog_logs_a_holder_that_never_gets_a_chunk(monkeypatch):
    """DSV41_PONE_SLOT_WATCH (log only): N prefill steps in a row with no P chunk, every piece handed back because P's slot
    is busy, log one line naming the holder (the PBusy reason); again at 4N, 16N; and once when chunks run again"""
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

    class Busy:
        """P's slot held by a request that never gets a chunk (the ad8_a2 tail-zone holder)"""

        def __init__(self):
            self.free = False
            self.ev = 0

        def begin(self, user, rid, start, total, nocommit):
            if not self.free:
                raise PD.PBusy(
                    f"pone wire: no free P slot for request {rid} (user {user}): busy {{2: ('H', 'inside the tail zone')}}"
                )

        def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
            self.ev += 1
            return self.ev

        def wait(self, ev):
            pass

        def first(self, users, want_logits):
            return {u: (7, None) for u in users}

        def drop(self, user):
            pass

    monkeypatch.setenv("DSV41_PONE_SLOT_WATCH", "4")
    for k in ("DSV41_PONE_LANE", "DSV41_PONE_SPLIT"):
        monkeypatch.delenv(k, raising=False)
    be, logs, asked = Busy(), [], []
    cap = PD.PCapacity(step_tokens=C, sizes=(C,), step_users=1, inflight=2)
    pp = PD.PPrefill(be, cap, log=logs.append, retry=asked.append)
    toks = list(range(2 * C))

    def watch():
        return [x for x in logs if "P slot watchdog" in x]

    for i in range(1, 70):
        out = pp.run([(6, toks, C, 2 * C)], {6: 2 * C}, {6: True}, {6: "W"}, None, False)
        assert out[6] == (0, None) and pp.retried == {6}
        assert len(watch()) == (i >= 4) + (i >= 16) + (i >= 64), (i, watch())
    assert "64 prefill steps without a P chunk" in watch()[-1] and "('H', 'inside the tail zone')" in watch()[-1]
    assert len(asked) == 69 and pp.stats["slot_watch"] == 3
    be.free = True
    out = pp.run([(6, toks, C, 2 * C)], {6: 2 * C}, {6: True}, {6: "W"}, None, False)
    assert out[6][0] == 7 and "chunks run again after 69 prefill steps" in watch()[-1]
    # (off: no line)
    monkeypatch.setenv("DSV41_PONE_SLOT_WATCH", "0")
    be.free, logs[:] = False, []
    pp = PD.PPrefill(be, cap, log=logs.append, retry=asked.append)
    for _ in range(10):
        pp.run([(6, toks, C, 2 * C)], {6: 2 * C}, {6: True}, {6: "X"}, None, False)
    assert not watch()


def test_shadow_ordered_holds_a_prebind_until_the_synced_flush(monkeypatch):
    """DSV41_ADMIT_SHADOW_ORDERED: the round's shadow pass leaves a pre-bind queued (optional work still runs); the forward's flush
    syncs the device once and then runs it. Off: the pass runs it and the flush never syncs."""
    clk = Clock()
    log, syncs = [], []
    for ordered in (True, False):
        monkeypatch.setenv("DSV41_ADMIT_SHADOW_ORDERED", "1" if ordered else "0")
        log.clear(), syncs.clear()
        q = AS.ShadowQueue(cap_ms=8, guard_ms=0.5, must_in_budget=False, clock=clk)
        q.add(("prebind", "r"), "prebind", clk.work(3, log, "pb"), must=True)
        q.add(("prehash", "w"), "prehash", clk.work(1, log, "ph"))
        q.run()
        assert log == (["ph"] if ordered else ["pb", "ph"])
        assert q.stats["held_ordered"] == int(ordered)
        n = q.flush_must(sync=lambda: syncs.append(len(log)))
        assert n == int(ordered) and syncs == ([1] if ordered else [])
        assert log == (["ph", "pb"] if ordered else ["pb", "ph"])
        assert q.flush_must(sync=lambda: syncs.append("again")) == 0 and "again" not in syncs


def test_prebind_park_parks_prebound_users_at_their_bound_position(monkeypatch):
    """DSV41_ADMIT_PREBIND_PARK: a pone pre-bound user that is not live in a verify call runs at its bound position (where its first
    P chunk starts) instead of base 0; users bound and already chunking (no longer pre-bound) and live rows are untouched
    """
    pytest.importorskip("torch")
    import torch

    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as G

    monkeypatch.delenv("DSV41_ADMIT_PREBIND_PARK", raising=False)
    assert G._prebind_park_on() is False
    monkeypatch.setenv("DSV41_ADMIT_PREBIND_PARK", "1")
    assert G._prebind_park_on() is True

    class PP:
        _prebound = {3: "R", 5: "S", 6: "T"}
        pos = {3: 4608, 5: 8192}  # (6: its life went: position None)

        def position(self, u):
            return self.pos.get(u)

    assert G.prebound_parked(PP()) == {3: 4608, 5: 8192}
    assert G.prebound_parked(None) == {}
    base = torch.zeros(8, dtype=torch.long)
    base[5] = 9000  # (user 5 is live in this call)
    parked = {**{1: 7680}, **G.prebound_parked(PP())}
    out = G.park_idle_rows(base, live_rows=[5], parked=parked)
    assert base.tolist() == [0, 7680, 0, 4608, 0, 9000, 0, 0]
    assert sorted(out) == [(1, 1, 7680), (3, 3, 4608)]
