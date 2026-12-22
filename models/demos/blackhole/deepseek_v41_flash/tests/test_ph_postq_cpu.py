# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of DSV41_PH_POSTQ (tt/p_apc.py ApcBackend: a final chunk's APC commit deferred to the next decode round's shadow), on
test_p_apc_cpu's fake model / fake P (no device, no ttnn import):

  * off: the commit runs inside the call, as before;
  * on (mode 3): the call returns with the commit queued (nothing published, the tap still armed); the shadow pass runs it; the
    records are the ones the inline commit writes, and a turn-2 hit resumed from them equals the same turn computed cold;
  * every later P entry point (begin, chunk, park / unpark, drop = release; the driver's preunpark / rebuild_tick) runs a pending commit first; the shadow item is then a no-op;
  * mode 1 defers only an eager final chunk (no trace replay in the chunk), mode 2 also a final chunk of a size below P's largest.

    PYTHONPATH=<stub ttnn dir>:<tree> python -m pytest --noconftest -p no:cacheprovider -q tests/test_ph_postq_cpu.py
"""

import types

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests.test_p_apc_cpu import (  # noqa: F401 (fk: fixture)
    COLS,
    U,
    _abort,
    _all_refs_zero,
    _mk,
    _request,
    _toks,
    carry_val,
    fk,
)


@pytest.fixture
def q(monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS
    from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags as PF

    monkeypatch.delenv("DSV41_PH_LIVE_DIR", raising=False)
    PF._CUR.clear()
    yield AS.reset(cap_ms=8.0, guard_ms=0.5, must_in_budget=False, on=True)
    AS.reset(on=False)
    PF._CUR.clear()


def _turn1(fk, monkeypatch, mode):
    monkeypatch.setenv("DSV41_PH_POSTQ", mode)
    m, pa, p, be = _mk(fk)
    t1 = _toks(1, 7000)
    assert pa.hook.plan_hit("r1", t1, len(t1)) == (0, -1)
    _request(be, m, 0, "r1", t1, 0)
    return m, pa, p, be, t1


def test_off_commits_inline(fk, q, monkeypatch):
    m, pa, p, be, _ = _turn1(fk, monkeypatch, "0")
    assert pa.idx.stats()["commits"] == 13 and pa.stats["halo_records"] == 2
    assert ("disarm", 0) in p.calls and len(q) == 0
    _abort(be, m, 0)
    _all_refs_zero(pa)


def test_deferred_commit_runs_in_the_shadow_and_resume_equals_cold(fk, q, monkeypatch):
    m, pa, p, be, t1 = _turn1(fk, monkeypatch, "3")
    # the non-final chunk [0, 5120) committed inline; the final chunk's commit is queued: its blocks are not published yet
    assert pa.idx.stats()["commits"] == 10 and pa.stats["halo_records"] == 1
    assert ("arm", 0, 6656) in p.calls and ("disarm", 0) not in p.calls
    assert len(q) == 1 and q.pending("ph_postq")
    q.run()  # (the next decode round's shadow)
    assert len(q) == 0 and be.postq_stats == {"deferred": 1, "ran_shadow": 1, "ran_flush": 0}
    assert pa.idx.stats()["commits"] == 13 and pa.stats["halo_records"] == 2 and pa.stats["taps"] == 1
    assert ("disarm", 0) in p.calls and not p.out
    _abort(be, m, 0)
    _all_refs_zero(pa)
    for ix in m.index_owner.values():
        for c in range(COLS):
            ix.k_cache.d[(0, c)][:] = -5.0
    t2 = np.concatenate([t1, _toks(2, 1500)])
    hit, row = pa.hook.plan_hit("r2", t2, len(t2))
    assert hit == 6656 and row == 0
    user = pa.idx.reservation("r2").user
    _request(be, m, user, "r2", t2, hit)
    q.run()
    cold = 2
    _request(be, m, cold, "r2c", t2, 0)
    q.run()
    for L, ix in m.index_owner.items():
        n = len(t2) // ix.ratio
        a, b = ix.entries(user % U, user // U, n), ix.entries(cold % U, cold // U, n)
        assert torch.equal(a, b), f"layer {L}: resumed keys != cold keys"
    for L in pa.parts["A"]:
        assert torch.equal(p.halos[L].d[(user // U, 3)][user % U, 0], carry_val(L, hit, t2)), L
    _abort(be, m, user)
    _abort(be, m, cold)
    _all_refs_zero(pa)


@pytest.mark.parametrize("entry", ["drop", "begin", "flush"])
def test_later_p_work_runs_the_pending_commit_first(fk, q, monkeypatch, entry):
    m, pa, p, be, t1 = _turn1(fk, monkeypatch, "3")
    assert pa.idx.stats()["commits"] == 10
    if entry == "drop":
        _abort(be, m, 0)  # (release_request before any decode round: the commit runs before the pages go)
    elif entry == "begin":
        be.begin(1, "other", 0, 3000, False)
    else:
        be.flush_postq()  # (pone_driver: preunpark / rebuild_tick call it before going to the inner backend)
    assert pa.idx.stats()["commits"] == 13 and ("disarm", 0) in p.calls
    assert be.postq_stats["ran_flush"] == 1
    q.run()  # (the queued item finds nothing: a no-op)
    assert be.postq_stats["ran_shadow"] == 0 and pa.idx.stats()["commits"] == 13
    if entry != "drop":
        _abort(be, m, 0)
    if entry == "begin":
        _abort(be, m, 1)
    _all_refs_zero(pa)


def _fake_traces(p, replays_per_chunk):
    """a trace set on the fake P runtime whose replay count grows by ``replays_per_chunk`` each chunk (0: every chunk eager)"""
    st = {"replayed": 0}
    p.p = types.SimpleNamespace(runtime=types.SimpleNamespace(ptraces=types.SimpleNamespace(stats=st)))
    orig = p.chunk

    def chunk(*a, **k):
        st["replayed"] += replays_per_chunk
        return orig(*a, **k)

    p.chunk = chunk


@pytest.mark.parametrize("mode,replays,size_total,deferred", [
    ("1", 0, 7000, True),  # eager final 5120-size chunk
    ("1", 1, 7000, False),  # traced final 5120-size chunk
    ("1", 1, 1500, False),  # traced final 2048-size chunk
    ("2", 1, 1500, True),  # traced final below the largest size
    ("2", 1, 10240, False),  # traced final 5120-size chunk
    ("3", 1, 7000, True),
])  # fmt: skip
def test_modes(fk, q, monkeypatch, mode, replays, size_total, deferred):
    monkeypatch.setenv("DSV41_PH_POSTQ", mode)
    m, pa, p, be = _mk(fk)
    _fake_traces(p, replays)
    t = _toks(5, size_total)
    _request(be, m, 0, "m", t, 0)
    assert (len(q) == 1) == deferred
    q.run()
    assert not be.__dict__.get("_postq")
    _abort(be, m, 0)
    _all_refs_zero(pa)
