# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (P3h-3): HIT == COLD on the toy SP4 numerics (float64, bit-exact ``torch.equal``) through the real ``PrefillDriver`` / ``Sp4Backend`` / ``PagedKV`` / ``PrefixCache``.

The toy network of ``test_sp4_no_device`` (GDN-like carry layers, a PLE layer with the lag-9 halo, a vocab-parallel head) gets (1) a PAGED KV layer whose whole history lives in the lane's pages (written through the page
table, read back through it: shared / swapped / overwritten pages change the output) and (2) host PLE rows that depend on the previous two tokens (the n-gram tail the driver must seed at a resume).  A request that
resumes from the cache must reproduce, bit for bit, the cold run of the same prompt on a fresh environment: first token, R tap, every GDN carry, the PLE window, the n-gram tail, the lane's KV rows; and it must run
ONLY the cold plan's chunks from the resume point on.  Negative controls prove the comparison can fail (a poisoned shared page, a skipped restore, a PLE window not restored, an unseeded tail).
``mutants_p3h_v6.py`` breaks each rule of the driver / backend / store once."""

from concurrent.futures import Future

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR
from models.demos.blackhole.qwen4_35b_a3b.tests import test_sp4_no_device as t4
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.records import HostRecordStore
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import page_keys
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool

H, K, V, LAYERS = t4.H, t4.K, t4.V, t4.LAYERS
EOS, CHUNK, CONTEXT, SALT = 0, 256, 1280, b"toy"
GRID = CHUNK  # records every 256 tokens = every 2 pages


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rowfn(tokens, tail):
    """Host PLE rows (int16 [n, H]): row t depends on tokens t, t-1, t-2 (the n-gram), history ``tail`` = the 2 tokens before the first."""
    full = np.concatenate([np.asarray(tail, dtype=np.int64), np.asarray(tokens, dtype=np.int64)])
    a, b, c = full[2:], full[1:-1], full[:-2]
    return ((a[:, None] * 7 + b[:, None] * 3 + c[:, None] + np.arange(H)[None, :]) % 29 - 14).astype(np.int16)


class NgramModel(t4.Model):
    def ple_rows(self, ids):
        return torch.as_tensor(rowfn(np.asarray(ids), np.full(2, EOS)), dtype=torch.float64).reshape(1, 1, -1, H)


class ToyRows:
    def initial_tail(self):
        return np.full(2, EOS, dtype=np.int64)

    def submit(self, tokens, tail):
        f = Future()
        f.set_result((rowfn(tokens, tail), np.concatenate([tail, tokens])[-2:].copy()))
        return f


class QsaToy(t4.ToyLayer):
    """A layer whose only state is the lane's KV pages: this slice's K rows are written at the chunk's positions through the page table and the history [0, pos0) is read back through it."""

    kind = "qsa"

    def __init__(self, m, i, k, store, kv, pools):
        super().__init__(m, i, k, store)
        self.kv, self.pools = kv, pools

    def _rows(self, binding, pos):
        pair, user = self.kv.where(binding.user)
        return pair, self.kv.pools[pair].rows(user, pos)

    def new_carry(self):
        return None

    def mixer(self, x_full, ctx, carry):
        rows = x_full @ self.m.wm[self.i][self.k]
        n, p0 = ctx.n_real, ctx.pos0
        pair, w = self._rows(ctx.binding, np.arange(p0, p0 + n))
        self.pools[pair][w] = rows[0, 0, :n]
        hist = self.pools[pair][self._rows(ctx.binding, np.arange(p0))[1]].sum(0) if p0 else 0.0
        return torch.cumsum(rows, dim=-2) + hist

    def hand_off(self, carry, binding, n):
        pair, r = self._rows(binding, np.arange(n))
        self.store[("kv_rows", self.i, self.k)] = self.pools[pair][r].clone()
        return {"gdn_state": 1, "gdn_conv_ring": 1}  # the toy checklist is the GDN one for every layer


class Ops(t4.ToyOps):
    def __init__(self, m, k, store, kv, pools):
        super().__init__(m, k, store)
        self.layers[1] = QsaToy(m, 1, k, store, kv, pools)
        self.tail = np.full(2, EOS, dtype=np.int64)

    def begin_request(self, binding, tail=None):
        self.tail = (
            np.full(2, EOS, dtype=np.int64)
            if tail is None
            else np.concatenate([np.full(2, EOS), tail])[-2:].astype(np.int64)
        )

    def stage(self, plan, ci):
        rows = torch.as_tensor(plan.split(ci.ple_rows)[self.k], dtype=torch.float64).reshape(1, 1, -1, H)
        self.tail = np.concatenate([self.tail, ci.tokens[: ci.chunk.n_real]])[-2:].copy()
        return plan.split(ci.tokens)[self.k], rows

    def finish_request(self, binding, n):
        self.store[("tail", self.k)] = self.tail.copy()


class Env:
    def __init__(self, cache=True, arena=8, seed=0):
        self.m, self.slots, self.store, self.ran, self.n = NgramModel(seed), d.SlotTable(4, CONTEXT, 2), {}, [], 0
        self.kv = pk.PagedKV(h=2, pool_users=4, ctx=self.slots.slot_rows, pool_cls=SharedPairPool)
        self.pools = [[torch.zeros(self.kv.n_pages * PAGE, H) for _ in range(2)] for _ in range(K)]
        self.views = [Ops(self.m, k, self.store, self.kv, self.pools[k]) for k in range(K)]
        self.be = sp4.Sp4Backend(self.views, devices=K, resolve_lockstep=t4.host_seams())
        run = self.be.run_chunk

        def run_chunk(binding, inputs):
            self.ran.append((inputs.chunk.start, inputs.chunk.end))
            run(binding, inputs)

        self.be.run_chunk = run_chunk
        self.drv = d.PrefillDriver(
            self.be,
            self.slots,
            layer_types=[LINEAR] * LAYERS,
            chunk=CHUNK,
            eos_token_id=EOS,
            pages=self.kv,
            ple=ToyRows(),
        )
        self.rec = HostRecordStore(self.be)
        self.cache = (
            PrefixCache(self.kv, SALT, arena_slots=arena, store=self.rec, grid=GRID, ladder=()) if cache else None
        )

    def prefill(self, ids, lane=0, start_pos=None, rid=None, h=None):
        """The adapter's flow: cache.begin (pins + maps the shared pages), the driver with start / restore / on_chunk, commit (abort on failure)."""
        rid = rid or f"r{self.n}"
        self.n += 1
        self.ran.clear()
        self.store.clear()
        ids = np.asarray(ids)
        if self.cache is None:
            return self.drv.prefill_forward(ids.tolist(), rid, user=lane), None
        if h is None:
            h = self.cache.begin(
                lane, ids, self.cache.confirm(ids) if start_pos is None else start_pos, self.slots.slot_rows, req=rid
            )
        try:
            res = self.drv.prefill_forward(
                ids.tolist(),
                rid,
                user=lane,
                start=h.start,
                restore=lambda b: self.cache.restore(h, b),
                on_chunk=lambda b, end: self.cache.on_chunk(h, end, b),
            )
        except BaseException:
            self.cache.abort(h)
            raise
        self.cache.commit(h)
        return res, h

    def release(self, rid):
        self.drv.release(rid)


def same(a, b):
    assert sorted(a) == sorted(b)
    return all(np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray) else torch.equal(a[k], b[k]) for k in a)


def snap(env):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v.clone()) for k, v in env.store.items()}


BASE = np.random.default_rng(1).integers(1, V, 1100)


def expected_resume(n_prime, n, shared):
    """Independent of the cache code: the deepest grid point <= min(shared full pages, the primed prompt's full pages, the last-token cap)."""
    return min(shared // PAGE * PAGE, n_prime // PAGE * PAGE, (n - 1) // PAGE * PAGE) // GRID * GRID


CASES = [  # (primed prompt length, request length, tokens shared with the primed prompt)
    (1000, 1000, 1000),  # the same prompt again
    (1000, 1100, 1000),  # an extension (the next turn)
    (1000, 700, 700),  # a shorter prefix of it
    (769, 1000, 769),  # the primed prompt ends one token past a grid point's page
    (512, 513, 512),  # a one-token tail: the n-gram history must come from the prompt, not from the last chunk
    (1100, 1100, 1100),
    (1000, 1000, 600),  # diverges inside page 4
]


def primed(n_prime, rid="prime"):
    env = Env()
    env.prefill(BASE[:n_prime], lane=0, rid=rid)
    env.release(rid)
    return env


def request(n, shared):
    ids = BASE[:n].copy()
    if shared < n:
        ids[shared:] = np.where(ids[shared:] == 1, 2, 1)  # another continuation
    return ids


@pytest.mark.parametrize("n_prime, n, shared", CASES)
def test_hit_equals_cold(n_prime, n, shared):
    ids = request(n, shared)
    env = primed(n_prime)
    res, h = env.prefill(ids, lane=1)
    want = expected_resume(n_prime, n, shared)
    cold = Env(cache=False)
    cres, _ = cold.prefill(ids, lane=1)
    assert h.start == want > 0, (h.start, want)
    assert res.first_token == cres.first_token and same(env.store, cold.store)
    assert (
        env.ran == [r for r in cold.ran if r[0] >= h.start] and env.ran[0][0] == h.start
    )  # ONLY the cold plan's chunks from the resume point
    assert (
        env.kv.pools[0].lane_refs[env.kv.pools[0].table[1, : h.start // PAGE]].min() >= 1
    )  # the shared pages are mapped, not copied
    ref = t4.reference(env.m, ids)
    assert res.first_token == ref[1] and all(
        torch.allclose(env.store[("r_head_tap", k)], ref[0], atol=1e-9) for k in range(K)
    )


@pytest.mark.parametrize("start_pos", [256, 512, 768])
def test_resume_at_every_record_is_cold(start_pos):
    env = primed(1000)
    res, h = env.prefill(BASE[:1000], lane=1, start_pos=start_pos)
    cold = Env(cache=False)
    cres, _ = cold.prefill(BASE[:1000], lane=1)
    assert h.start == start_pos and res.first_token == cres.first_token and same(env.store, cold.store)
    assert env.ran == [r for r in cold.ran if r[0] >= start_pos]


def test_nothing_resident_is_a_plain_cold_run():
    env = Env()
    res, h = env.prefill(BASE[:1000], lane=0)
    cold = Env(cache=False)
    cres, _ = cold.prefill(BASE[:1000], lane=0)
    assert h.start == 0 and res.first_token == cres.first_token and same(env.store, cold.store) and env.ran == cold.ran


# ---------------------------------------------------------------------------------------------------------------------- negative controls: the comparison can fail
def run_hit_and_cold(env, n=1000):
    res, h = env.prefill(BASE[:n], lane=1)
    cold = Env(cache=False)
    cres, _ = cold.prefill(BASE[:n], lane=1)
    return h, res.first_token == cres.first_token and same(env.store, cold.store)


def test_control_a_poisoned_shared_page_changes_the_result():
    env = primed(1000)
    pair = 0
    page = env.cache.idx[pair].nodes[page_keys(BASE[:1000], SALT)[1]].page  # the cached page of tokens [128, 256)
    for k in range(K):
        env.pools[k][pair][page * PAGE : (page + 1) * PAGE] += 1.0
    h, ok = run_hit_and_cold(env)
    assert h.start == 768 and not ok


def test_control_a_skipped_restore_changes_the_result():
    env = primed(1000)
    env.rec.restore = lambda binding, slot: None
    h, ok = run_hit_and_cold(env)
    assert h.start == 768 and not ok


def test_control_an_unrestored_ple_window_changes_the_result():
    env = primed(1000)
    orig = env.rec.restore

    def no_ple(binding, slot):
        keep = [st.ple_carry for st in env.be.states]
        orig(binding, slot)
        for st, p in zip(env.be.states, keep):
            st.ple_carry = p  # back to the fresh zero window

    env.rec.restore = no_ple
    h, ok = run_hit_and_cold(env)
    assert h.start == 768 and not ok


def test_control_an_unseeded_ngram_tail_changes_the_result():
    env = primed(512)
    for v in env.views:
        v.begin_request = lambda binding, tail=None, v=v: setattr(
            v, "tail", np.full(2, EOS, dtype=np.int64)
        )  # the old behaviour: always a fresh history
    res, h = env.prefill(BASE[:513], lane=1)
    cold = Env(cache=False)
    cold.prefill(BASE[:513], lane=1)
    assert (
        h.start == 512
        and not same(env.store, cold.store)
        and not np.array_equal(env.store[("tail", 0)], cold.store[("tail", 0)])
    )


# ---------------------------------------------------------------------------------------------------------------------- retention, concurrency, failure
def test_retained_then_churned_then_hit_equals_cold_whatever_survived():
    rng = np.random.default_rng(5)
    env = Env(arena=6)
    env.prefill(BASE[:1000], lane=0, rid="a")
    env.release("a")
    hits = 0
    for i in range(8):  # other prompts (some sharing A's first pages) churn the pool, the records and the lanes
        ids = BASE[: int(rng.integers(300, 1100))].copy() if i % 2 else rng.integers(1, V, int(rng.integers(300, 1100)))
        lane = int(rng.integers(0, 4))
        _, h = env.prefill(ids, lane=lane, rid=f"c{i}")
        hits += h.start > 0
        env.release(f"c{i}")
        env.cache.check()
    res, h = env.prefill(BASE[:1100], lane=1, rid="final")
    cold = Env(cache=False)
    cres, _ = cold.prefill(BASE[:1100], lane=1)
    assert res.first_token == cres.first_token and same(env.store, cold.store) and hits > 0 and env.cache.S["hit"] > 0
    env.cache.check()


def test_two_lanes_hit_one_prefix_at_the_same_time_and_release_in_any_order():
    env = primed(1000)
    ids1, ids2 = BASE[:1000], request(1100, 1000)
    h1 = env.cache.begin(
        0, ids1, env.cache.confirm(ids1), env.slots.slot_rows, req="x"
    )  # both pinned before either runs
    h2 = env.cache.begin(1, ids2, env.cache.confirm(ids2), env.slots.slot_rows, req="y")
    assert h1.start == h2.start == 768 and env.cache.arena.pins[h1.hit.rkey] == 2
    r1, _ = env.prefill(ids1, lane=0, rid="x", h=h1)
    s1 = snap(env)
    r2, _ = env.prefill(ids2, lane=1, rid="y", h=h2)
    s2 = snap(env)
    c1, c2 = Env(cache=False), Env(cache=False)
    cr1, _ = c1.prefill(ids1, lane=0)
    cr2, _ = c2.prefill(ids2, lane=1)
    assert r1.first_token == cr1.first_token and r2.first_token == cr2.first_token
    assert same(s1, c1.store) and same(s2, c2.store)
    pool = env.kv.pools[0]
    shared = pool.table[0, : 768 // PAGE].tolist()
    assert shared == pool.table[1, : 768 // PAGE].tolist() and pool.lane_refs[shared].tolist() == [2] * len(shared)
    env.release("y")
    env.release("x")
    assert pool.lane_refs[shared].sum() == 0 and env.cache.arena.pins == {}
    env.cache.check()


def test_a_failing_restore_aborts_and_the_retry_is_cold_equal(expect_error):
    env = primed(1000)
    boom = env.rec.restore
    env.rec.restore = lambda binding, slot: 1 / 0
    with expect_error(ZeroDivisionError):
        env.prefill(BASE[:1000], lane=1, rid="bad")
    assert (
        env.cache.arena.pins == {}
        and not env.cache.arena.pending
        and env.kv.pools[0].mapped[1] == 0
        and env.drv.slots.bound == {}
    )
    env.cache.check()
    env.rec.restore = boom
    res, h = env.prefill(BASE[:1000], lane=1, rid="retry")
    cold = Env(cache=False)
    cres, _ = cold.prefill(BASE[:1000], lane=1)
    assert h.start == 768 and res.first_token == cres.first_token and same(env.store, cold.store)


def test_a_cancel_between_chunks_gives_everything_back(expect_error):
    env = primed(512)
    ids = BASE[:1000]
    h = env.cache.begin(1, ids, env.cache.confirm(ids), env.slots.slot_rows, req="cx")
    assert h.start == 512

    def hook(binding, end):  # the first chunk's record is snapshotted, then the request is cancelled
        env.cache.on_chunk(h, end, binding)
        env.drv.cancel("cx")

    with expect_error(d.Cancelled):
        env.drv.prefill_forward(
            ids.tolist(), "cx", user=1, start=h.start, restore=lambda b: env.cache.restore(h, b), on_chunk=hook
        )
    assert len(env.cache.arena.pending) == 1  # the snapshot slot is still held until the owner aborts
    env.cache.abort(h)
    assert (
        not env.cache.arena.pending
        and env.cache.arena.pins == {}
        and env.kv.pools[0].mapped[1] == 0
        and env.drv.slots.bound == {}
    )
    env.cache.check()


# ---------------------------------------------------------------------------------------------------------------------- driver contract
def test_driver_resume_contract(expect_error):
    seen = []

    class B:
        def begin(self, binding, **kw):
            seen.append(("begin", kw))

        def run_chunk(self, binding, inputs):
            seen.append(("chunk", inputs.chunk.start, inputs.chunk.end))

        def finish(self, binding, n):
            return 1, {n_: 1 for n_ in d.handoff_names([LINEAR] * LAYERS) if n_ not in ("position", "lane_live")}

        def abort(self, binding):
            seen.append(("abort",))

    drv = d.PrefillDriver(
        B(), d.SlotTable(4, CONTEXT, 2), layer_types=[LINEAR] * LAYERS, chunk=CHUNK, eos_token_id=EOS, ple=ToyRows()
    )
    ids = BASE[:700].tolist()
    drv.prefill_forward(ids, "a")
    assert seen[0] == ("begin", {}) and seen[1] == (
        "chunk",
        0,
        256,
    )  # start 0: the backend is called exactly as before (no new argument)
    drv.release("a")
    seen.clear()
    marks = []
    drv.prefill_forward(
        ids, "b", start=512, restore=lambda b: seen.append(("restore",)), on_chunk=lambda b, end: marks.append(end)
    )
    assert (
        seen[0][0] == "begin"
        and list(seen[0][1]["tail"]) == ids[510:512]
        and seen[1] == ("restore",)
        and seen[2] == ("chunk", 512, 700)
        and marks == [700]
    )
    drv.release("b")
    for bad in (700, 640 + 1, 1000, -128):
        with expect_error(ValueError, "resume position"):
            drv.prefill_forward(ids, "c", start=bad)
    with expect_error(ValueError, "cannot resume"):
        drv.prefill_forward(ids, "c", start=256, vision=type("V", (), {"n": 700})())
    assert drv.slots.bound == {}


def test_sp4ops_begin_request_seeds_the_ngram_tail():
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.tests.test_sp4_persist_no_device import fake_io, ops_with

    ops, b = ops_with(fake_io(), []), SimpleNamespace(user=1)
    ops._eos = 7
    ops.begin_request(b)
    assert ops._tail.tolist() == [7, 7]  # a fresh request: EOS history
    ops.begin_request(b, tail=np.array([3, 4]))
    assert ops._tail.tolist() == [3, 4]  # a resumed one: the two prompt tokens before the resume point
    ops.begin_request(b, tail=np.array([5]))
    assert ops._tail.tolist() == [7, 5]
    ops.begin_request(b, tail=np.array([1, 2, 3]))
    assert ops._tail.tolist() == [2, 3]
    ops.begin_request(b)
    assert ops._tail.tolist() == [7, 7]  # and the next fresh request does not inherit it
