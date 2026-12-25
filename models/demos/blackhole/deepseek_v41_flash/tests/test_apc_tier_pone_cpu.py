# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the tier hit through ``PoneApc.begin`` / ``ApcBackend`` (the production path, DSV41_PONE_APC=1) on test_p_apc_cpu's fake model and data-carrying fake ttnn, with the tier's own
fake device (``test_apc_tier_cpu.Dev`` / ``DevIO``). The latents / keys P restores come from that harness' emulated stores (not checked against the tier's bytes here: that is
test_apc_tier_cpu.py); what is checked is the contract of ``begin`` (effective start, plan, A-10 re-plan from a shorter hit, release on failure) and the index after it.

Run like test_apc_tier_cpu.py."""

import importlib.util
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PT = _load("p_apc_tests_for_tier", "test_p_apc_cpu.py")
TT = _load("apc_tier_tests_for_pone", "test_apc_tier_cpu.py")
fk = PT.fk  # the fixture (fake ttnn, store kernels emulated)
C = 512


def _tier(m, pa, dev_tmp=None):
    dev = TT.Dev()
    io = TT.DevIO(dev, pa.idx)
    tier = TT.T.make_tier(TT.tcfg(), mem_available=1 << 40)
    pa.attach_tier(tier, io)
    pub = []
    orig = pa.idx.finish_chunk
    state = {"restoring": False}
    orig_restore = pa.tier_restore

    def fc(cp):
        ok = orig(cp)
        if ok and not state["restoring"]:
            pub.append(cp)
        return ok

    def tr(*a, **k):
        state["restoring"] = True
        try:
            return orig_restore(*a, **k)
        finally:
            state["restoring"] = False

    ev = pa.idx._evict_block

    def evict(ri, blk, why="lru"):
        dev.poison_block(ri, blk)
        return ev(ri, blk, why)

    pa.idx.finish_chunk, pa.tier_restore, pa.idx._evict_block = fc, tr, evict

    def settle():
        for cp in pub:
            blk = cp._blk
            dev.compute(blk.row, blk, pages=not cp.dup, halos=False)
            for k, s, mine in (("a", blk.halo_a, cp.halo_a), ("b", blk.halo_b, cp.halo_b)):
                if s >= 0 and s == mine:
                    dev.halos[(blk.row, k, s)] = TT.pat(k, blk.key, TT.HB)
        pub.clear()
        pa.idx.tier_flush()

    return tier, dev, io, settle


def _blocks(pa, t, n):
    from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP

    return AP.chain_digests(t, top=n)


@pytest.fixture
def sizes_env(monkeypatch):
    # (the pone fixture's halo A of 16 slots, key blocks 64; the tier's blocks / halo records are the fake sizes of test_apc_tier_cpu)
    monkeypatch.setenv("DSV41_TIER_MIN_GAIN", "1024")


def test_begin_honours_a_tier_hit_and_the_next_request_is_local(fk, monkeypatch, sizes_env):
    m, pa, p, be = PT._mk(fk)
    tier, dev, io, settle = _tier(m, pa)
    t1 = PT._toks(90, 6000)
    PT._request(be, m, 0, "t1", t1, 0)
    settle()
    PT._abort(be, m, 0)
    pa.idx.reset(tiers=False)  # nothing on the device, everything in the tier
    t2 = np.concatenate([t1, PT._toks(91, 1500)])
    hit, row = pa.hook.plan_hit("x", t2, len(t2))
    plan = pa.idx.reservation("x")
    assert hit == 5632 and plan.tier
    user = plan.user
    assert be.begin(user, "x", hit, len(t2), False) == hit  # honoured: the restore landed
    assert pa.tstats["hits"] == 1 and pa.tstats["tokens"] == hit and pa.idx.stats()["tier_done"] == 1
    for lo, hi, size in PT._plan_chunks(hit, len(t2)):
        be.chunk(user, t2, lo, hi, size, hi == len(t2), None, False)
    PT._abort(be, m, user)
    PT._all_refs_zero(pa)
    hit2, _ = pa.hook.plan_hit("y", t2, len(t2))
    assert hit2 >= hit and not pa.idx.reservation("y").tier  # a plain device hit now
    pa.hook.cancel("y")
    PT._all_refs_zero(pa)
    tier.close()


def test_begin_returns_the_shorter_hit_when_the_restore_stops_early(fk, monkeypatch, sizes_env):
    m, pa, p, be = PT._mk(fk)
    tier, dev, io, settle = _tier(m, pa)
    t1 = PT._toks(92, 6000)
    PT._request(be, m, 0, "t1", t1, 0)
    settle()
    PT._abort(be, m, 0)
    ds = _blocks(pa, t1, 5632)
    # keep the first blocks (with their halos) on the device, the rest only in the tier
    row = pa.idx._rows[0]
    while len(row.blocks) > 3:
        assert pa.idx._evict_lru_block(0)
    t2 = np.concatenate([t1, PT._toks(93, 1500)])
    hit, _ = pa.hook.plan_hit("x", t2, len(t2))
    plan = pa.idx.reservation("x")
    assert plan.tier and hit > 3 * C
    io.fail.add(("write_block", ds[6]))
    got = be.begin(plan.user, "x", hit, len(t2), False)
    assert got < hit and got >= 0  # (A-10: the driver re-plans [got, hit))
    for lo, hi, size in PT._plan_chunks(got, len(t2)):
        be.chunk(plan.user, t2, lo, hi, size, hi == len(t2), None, False)
    PT._abort(be, m, plan.user)
    PT._all_refs_zero(pa)
    tier.close()


def test_begin_computes_from_zero_when_nothing_of_the_tier_hit_is_usable(fk, monkeypatch, sizes_env):
    m, pa, p, be = PT._mk(fk)
    tier, dev, io, settle = _tier(m, pa)
    t1 = PT._toks(94, 6000)
    PT._request(be, m, 0, "t1", t1, 0)
    settle()
    PT._abort(be, m, 0)
    pa.idx.reset(tiers=False)
    t2 = np.concatenate([t1, PT._toks(95, 1500)])
    hit, _ = pa.hook.plan_hit("x", t2, len(t2))
    plan = pa.idx.reservation("x")
    io.fail.add(("write_block", _blocks(pa, t1, 512)[0]))
    assert be.begin(plan.user, "x", hit, len(t2), False) == 0
    assert pa.tstats["failed"] == 1
    for lo, hi, size in PT._plan_chunks(0, len(t2)):
        be.chunk(plan.user, t2, lo, hi, size, hi == len(t2), None, False)
    PT._abort(be, m, plan.user)
    PT._all_refs_zero(pa)
    tier.close()


def test_stats_line_with_and_without_the_tier(fk, monkeypatch, sizes_env):
    m, pa, p, be = PT._mk(fk)
    assert "tier" not in pa.line()
    tier, dev, io, settle = _tier(m, pa)
    assert "; tier: hits 0" in pa.line() and "retention_shortfall" in pa.line()
    tier.close()
