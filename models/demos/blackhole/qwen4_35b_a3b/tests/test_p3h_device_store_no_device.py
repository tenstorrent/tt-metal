# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (P3h-4a): ``DeviceRecordStore`` on the toy SP4 numerics of ``test_p3h_resume_no_device`` with torch twins of ``ttnn.copy`` / ``zeros_like`` / ``deallocate``: the SAME hit == cold gate as the host store, plus the
device-specific rules (every slot allocated once by ``prepare``, snapshots copy and never alias, a restore writes into the carries the request already holds, the PLE window it hands over is a request temporary and the
zero window it replaces is freed).  ``mutants_p3h_v8.py`` breaks each rule once.  The ttnn calls themselves (``copy`` dtype / layout validation) are the mock-device test's and the ttsim rung's."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests import test_sp4_no_device as t4
from models.demos.blackhole.qwen4_35b_a3b.tests.test_p3h_resume_no_device import (
    BASE,
    CASES,
    GRID,
    SALT,
    Env,
    expected_resume,
    same,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.records import DeviceRecordStore
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache

K = t4.K


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class Calls:
    """The torch twins of the three device calls, with a log."""

    def __init__(self):
        self.copies, self.clones, self.frees = [], [], []

    def copy(self, src, dst):
        assert src.shape == dst.shape and src is not dst
        self.copies.append((id(src), id(dst)))
        dst.copy_(src)

    def clone(self, t):
        self.clones.append(id(t))
        return torch.zeros_like(t)

    def free(self, t):
        self.frees.append(id(t))


class DevEnv(Env):
    """An ``Env`` whose cache runs on a ``DeviceRecordStore``: one warmup prefill (no cache), ``prepare``, then the cache is built over the store."""

    def __init__(self, arena=8, seed=0):
        super().__init__(cache=False, seed=seed)
        self.calls = Calls()
        self.rec = DeviceRecordStore(self.be, arena, copy=self.calls.copy, clone=self.calls.clone, free=self.calls.free)
        self.prefill(BASE[:300], lane=3, rid="warm")
        self.release("warm")
        self.rec.prepare()
        self.cache = PrefixCache(self.kv, SALT, arena_slots=arena, store=self.rec, grid=GRID, ladder=())


def primed(n_prime):
    env = DevEnv()
    env.prefill(BASE[:n_prime], lane=0, rid="prime")
    env.release("prime")
    return env


def request(n, shared):
    ids = BASE[:n].copy()
    if shared < n:
        ids[shared:] = np.where(ids[shared:] == 1, 2, 1)
    return ids


@pytest.mark.parametrize("n_prime, n, shared", CASES)
def test_device_store_hit_equals_cold(n_prime, n, shared):
    ids = request(n, shared)
    env = primed(n_prime)
    res, h = env.prefill(ids, lane=1)
    cold = Env(cache=False)
    cres, _ = cold.prefill(ids, lane=1)
    assert h.start == expected_resume(n_prime, n, shared) > 0
    assert res.first_token == cres.first_token and same(env.store, cold.store)
    assert env.ran == [r for r in cold.ran if r[0] >= h.start]
    ref = t4.reference(env.m, ids)
    assert res.first_token == ref[1] and all(
        torch.allclose(env.store[("r_head_tap", k)], ref[0], atol=1e-9) for k in range(K)
    )


def test_prepare_allocates_every_slot_once_and_serving_allocates_nothing_but_the_window():
    env = DevEnv(arena=5)
    layers = sum(len([t for c in st.carries for t in ([] if c is None else [c])]) for st in env.be.states)
    views = len(env.be.states)
    assert (
        len(env.rec.slots) == 5 and len(env.calls.clones) == 5 * (layers + views) + views
    )  # every carry + every PLE window per slot, + the windows of the warm restore
    assert (
        len(env.calls.copies) > 0 and len(env.calls.frees) == views
    )  # prepare ran one snapshot + restore (the programs compile there)
    n0, f0 = len(env.calls.clones), len(env.calls.frees)
    env.prefill(BASE[:1000], lane=0, rid="a")  # cold: snapshots at 256 / 512 / 768
    env.release("a")
    assert len(env.calls.clones) == n0  # snapshots allocate nothing
    env.prefill(BASE[:1000], lane=1, rid="b")  # hit: one restore
    assert len(env.calls.clones) == n0 + views  # exactly the window of each view
    assert len(env.calls.frees) == f0 + views  # ... and the zero window it replaced is given back


def test_prepare_is_once_and_needs_a_prefill_and_a_slot_needs_prepare(expect_error):
    env = DevEnv()
    with expect_error(RuntimeError, "already prepared"):
        env.rec.prepare()
    fresh = Env(cache=False)
    store = DeviceRecordStore(fresh.be, 2, copy=lambda s, d: None, clone=torch.clone, free=lambda t: None)
    with expect_error(RuntimeError, "run one prefill first"):
        store.prepare()
    fresh.prefill(BASE[:300], lane=0, rid="x")
    with expect_error(RuntimeError, "prepare\\(\\) was not called"):
        store.snapshot(None, 0)
    with expect_error(RuntimeError, "prepare\\(\\) was not called"):
        store.restore(None, 0)


def flat(env, slot):
    return [t for v in env.rec.slots[slot] for lst in v[0] for t in lst] + [
        v[1] for v in env.rec.slots[slot] if v[1] is not None
    ]


def test_a_snapshot_is_a_copy_and_no_two_slots_share_a_tensor():
    env = DevEnv(arena=3)
    env.prefill(BASE[:600], lane=0, rid="a")  # finished: the backend still holds its carries
    live = [c for st in env.be.states for c in st.carries if c is not None]
    env.rec.snapshot(None, 1)
    before = [t.clone() for t in flat(env, 1)]
    assert any(t.abs().sum() > 0 for t in before)  # a real state, not zeros
    for c in live:
        c.add_(1.0)  # the next chunk mutates the carries in place
    assert all(torch.equal(a, b) for a, b in zip(before, flat(env, 1)))
    every = [id(t) for slot in range(3) for t in flat(env, slot)]
    assert len(set(every)) == len(every) and not {id(c) for c in live} & set(every)


def test_a_restore_writes_into_the_carries_the_request_holds_and_hands_over_a_private_window():
    env = primed(1000)
    env.be.begin(SimpleNamespace(user=1))  # the fresh carries a resumed request starts from
    held = [c for st in env.be.states for c in st.carries]
    slot = next(iter(env.cache.arena.bound.values()))
    env.rec.restore(None, slot)
    assert all(
        a is b for a, b in zip(held, [c for st in env.be.states for c in st.carries])
    )  # the very tensors (the layer cores hold them)
    want = [t for v in env.rec.slots[slot] for lst in v[0] for t in lst]
    assert want and all(torch.equal(h, w) for h, w in zip([c for c in held if c is not None], want))
    for st, (_, ple) in zip(env.be.states, env.rec.slots[slot]):
        assert ple is not None and st.ple_carry is not ple and torch.equal(st.ple_carry, ple)
        snap = ple.clone()
        st.ple_carry.add_(5.0)
        assert torch.equal(ple, snap)  # the request's window is not the record's bytes


def test_restoring_a_record_of_another_view_count_is_refused(expect_error):
    env = primed(1000)
    env.rec.slots[0] = env.rec.slots[0][:-1]
    with expect_error(ValueError, "views restored into"):
        env.rec.restore(None, 0)


def test_a_restore_into_a_pooled_backend_refills_the_pooled_ple_carry_in_place_and_never_frees_it():
    """D-628 (tau run w2v4_tau1m_1212_2249Z): the restore replaced the PLE carry by a clone and freed the old one = the POOLED tensor, and the next request's reset_state copied into freed memory (TT_FATAL Input Tensor is not allocated)."""
    calls = Calls()
    pooled, rec_ple = torch.zeros(1, 4, 9, 8), torch.arange(288.0).reshape(1, 4, 9, 8)
    st = SimpleNamespace(carries=[], ple_carry=pooled)
    be = SimpleNamespace(states=[st], pool=[object()])
    store = DeviceRecordStore(be, 1, copy=calls.copy, clone=calls.clone, free=calls.free)
    store.slots = [[([], rec_ple)]]
    store.restore(None, 0)
    assert st.ple_carry is pooled and torch.equal(pooled, rec_ple)
    assert not calls.frees and not calls.clones
    be.pool = None  # the unpooled path is unchanged: a private clone replaces the zero window, which is freed
    st.ple_carry = torch.zeros(1, 4, 9, 8)
    old = st.ple_carry
    store.restore(None, 0)
    assert st.ple_carry is not old and calls.frees == [id(old)] and torch.equal(st.ple_carry, rec_ple)
