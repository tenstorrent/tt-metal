# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the e4m3 form of A12 (D-551, D-621) ``ttnn/draft_zero_e4m3.py``: the MTP draft layer's pages of a lane are zeroed at admission through W2 ``kv_quant_rows`` with a persistent zero source, per-device id vectors of the real
``kv_ids.write_ids`` (owner pair: the real pool rows, non-owner pair: page 0), on FOUR simulated devices with a Python fake of W2 that applies its contract (``tests/draft_zero_e4m3_fakes.py``: bytes of ``kv_quant_ref``).
Proves: the zero id set, the id vectors, the calls per admission, the bytes (zero set = cold row, K-split ones block 0x38, nothing else changes but the scratch page 0), the stale-draft-row case (A's H6 hypothesis), and that 11 mutants
of the writer / the fake kernel are caught.  Cannot prove: that the REAL kernel does the W2 contract (ttsim rungs R1-R5 of ``tests/perf/qsa/sim_kvq_rows_rungs.py``), SPMD on chips, program-cache behaviour (mock / silicon)."""

import inspect
import math

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests import draft_zero_e4m3_fakes as fx
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero as dz_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero_e4m3 as e4
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as kqr
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as wp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard, sp4_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, ZERO, draft_page

CAUGHT = (AssertionError, ValueError, RuntimeError)
PLAIN_AND_KSPLIT = pytest.mark.parametrize("ksplit", [False, True], ids=["plain", "ksplit"])


# ------------------------------------------------------------------------------------------------------------------------ the scenario
def scenario(mp, ksplit, lane=1, mutate=None, tokens=7000, seeds=(1, 2)):
    """A busy pool: every lane holds pages, all bytes of every device junk (0xA5 / 0x7F rows), ``lane`` shares its first two pages with the other lane of its pair (a prefix-cache hit) and is admitted with the zero."""
    rig = fx.Rig(mp, ksplit=ksplit, seeds=seeds)
    if mutate:
        mutate(mp, rig)
    pg = rig.pg
    for other in range(4):
        if other != lane:
            pg.reserve(other, 300)
    pair, user = pg.where(lane)
    pool = pg.pools[pair]
    shared = [int(p) for p in pool.table[1 - user, :2]]
    pool.table[user, :2], pool.mapped[user] = shared, 2
    new = pg.reserve(lane, tokens)
    before = rig.snapshot()
    rig.dz.zero_lane(lane, new)
    return rig, before, new, shared, lane


def check(rig, before, new, shared, lane):
    pair, user = rig.pg.where(lane)
    own = rig.owner_devices(lane)
    zero_rows = rig.zero_rows(lane, new)
    # (1) bytes: the zero set is the cold row (K-split: ones block 0x38, the rest 0x00), nothing else changed (page 0 aside)
    fx.assert_effect(rig, before, zero_rows, own)
    assert not set(new) & set(shared) and len(new) > 2
    for d in range(4):  # shared pages, the zero page: byte-equal on every device
        for page in (*shared, ZERO):
            r = fx.rows_of_pages([page])
            assert np.array_equal(rig.pool.per_dev[d][r], before[d][r]), f"device {d}: page {page} changed"
    # (2) the calls: ceil(rows / 4096) + 1 (the draft page), tp 4096 only, the persistent source, the pair-local lane
    calls = rig.w2.calls
    rows = len(new) * PAGE
    want_t = [4096] * (rows // 4096) + ([rows % 4096] if rows % 4096 else []) + [PAGE]
    assert [c.t_real for c in calls] == want_t and len(calls) == math.ceil(rows / 4096) + 1
    assert {(c.tp, c.c) for c in calls} == {(4096, rig.c)}, "the program key (tp, C) set"
    assert all(c.source is rig.dz.zero_src for c in calls), "every call reads the persistent zero source"
    assert all(c.pool is rig.pool for c in calls), "every call writes the draft chain's pool"
    assert all(c.lane == user for c in calls), "the lane argument is the pair-local lane"
    # (3) the id vectors, re-derived from the page table (never from kv_ids)
    table = rig.pg.pools[pair].table
    real_rows = [
        int(table[user, (p0 + i) // PAGE]) * PAGE + (p0 + i) % PAGE
        for p0 in range(len(shared) * PAGE, (len(shared) + len(new)) * PAGE, 4096)
        for i in range(min(4096, (len(shared) + len(new)) * PAGE - p0))
    ]
    got_real = []
    for k, c in enumerate(calls):
        for d in range(4):
            v = c.ids[d]
            assert v.dtype == np.int64 and v.shape == (4096,)
            if d in own:
                assert np.array_equal(v, c.ids[min(own)]), "the two owner devices carry the same ids"
                assert (v[c.t_real :] // PAGE == 0).all(), "owner pad rows are not on page 0"
                assert (v[: c.t_real] // PAGE > 0).all()
                if d == min(own):
                    got_real += v[: c.t_real].tolist()
            else:
                assert (v // PAGE == 0).all(), f"call {k}: non-owner device {d} has an id off page 0"
    assert got_real == real_rows + fx.rows_of_pages([draft_page(user)]).tolist()  # exactly the zero set, in order, once
    assert set(got_real) == set(zero_rows.tolist())
    # (4) the ids tensors are per call and freed; the zero source never is
    assert all(u in rig.io.freed for u in rig.io.shard_uploads) and len(rig.io.shard_uploads) == len(calls)
    assert not any(x is rig.dz.zero_src for x in rig.io.freed)


# ------------------------------------------------------------------------------------------------------------------------ dispatch, attach
def test_the_pool_format_of_the_draft_chain_picks_the_writer(monkeypatch):
    rig = fx.Rig(monkeypatch)
    assert type(rig.dz) is e4.DraftZeroE4M3 and isinstance(rig.dz, dz_mod.DraftZero)
    chain = rig.model.draft.layer.mix.chain
    bf16 = fx.SimpleNamespace(kv=None, kv_cols=8, s=fx.SimpleNamespace(head_dim=4, ctx=1024))
    for layout_attrs in ({}, {"layout": fx.kl.KvLayout("bf16")}):  # no layout: a chain that predates P2
        draft = fx.SimpleNamespace(
            kind="qsa", mix=fx.SimpleNamespace(chain=fx.SimpleNamespace(**vars(bf16), **layout_attrs))
        )
        model = fx.SimpleNamespace(layers=[], draft=fx.SimpleNamespace(layer=draft), paged=None)
        dz = dz_mod.DraftZero(model, fx.FakeIO(), lanes_per_pair=2)
        assert type(dz) is dz_mod.DraftZero
    assert chain.layout.fmt == "e4m3"


def test_the_zero_source_is_one_persistent_tensor_allocated_at_attach_and_never_again(monkeypatch):
    rig = fx.Rig(monkeypatch, ksplit=True)
    assert rig.io.reps == [
        ((1, 1, 4096, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    ]  # K-split: the SOURCE row is still [V | K]
    assert rig.dz.zero_src.shape == (1, 1, 4096, 512) and not rig.dz.zero_src.per_dev[0].any()
    assert rig.dz.warm() == 0 and rig.io._const == {} and len(rig.io.reps) == 1  # nothing to create: no flag rows
    for lane, tokens in ((0, 5000), (2, 300), (3, 9000), (1, 700)):
        rig.pg.release(lane)
        rig.admit(lane, tokens)
    assert len(rig.io.reps) == 1 and all(c.source is rig.dz.zero_src for c in rig.w2.calls)
    assert not rig.dz.zero_src.per_dev[0].any()  # never written
    assert dz_mod.CHUNK == e4.CHUNK == wp.MAX_TP == 4096


def test_the_chunk_is_the_serving_prefill_chunk():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad

    assert "chunk=4096" in inspect.getsource(ad.Qwen4MTPForCausalLM._build)


# ------------------------------------------------------------------------------------------------------------------------ the zero set, the ids, the calls, the bytes
@PLAIN_AND_KSPLIT
@pytest.mark.parametrize("lane", [0, 1, 2, 3])
@pytest.mark.parametrize("seeds", [(0, 1), (7, 3)])
def test_zero_set_ids_calls_and_bytes(monkeypatch, ksplit, lane, seeds):
    check(*scenario(monkeypatch, ksplit, lane, seeds=seeds))


@PLAIN_AND_KSPLIT
def test_the_cold_row_is_what_the_oracle_says(ksplit):
    row = fx.cold_row(ksplit)
    assert row.shape == (576 if ksplit else 512,) and row.dtype == np.uint8
    want = np.zeros(row.shape, np.uint8)
    if ksplit:
        want[256:288] = 0x38  # the ones block; [544, 576) is the pad: 0
    assert np.array_equal(row, want)


@PLAIN_AND_KSPLIT
def test_the_fake_kernel_rows_are_the_oracles_quant_row_for_random_sources(ksplit):
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((40, 512)) * rng.choice([0.01, 1.0, 400.0], size=(40, 1))).astype(np.float32)
    bits = kq.f32_to_bf16_bits(x)
    src = fx.MT(
        [torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).reshape(1, 1, 40, 512)],
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
    )
    rows = fx.W2().rows(src, 576 if ksplit else 512)
    for i in range(40):
        assert np.array_equal(rows[i], kq.quant_row(bits[i, :256], bits[i, 256:], ksplit))


@pytest.mark.parametrize("tokens", [100, 130, 700, 4000, 4096 - 4, 4200, 8190])
def test_calls_per_admission_is_ceil_rows_over_4096_plus_the_draft_page(monkeypatch, tokens):
    rig = fx.Rig(monkeypatch)
    new = rig.admit(2, tokens)
    rows = len(new) * PAGE
    assert [c.t_real for c in rig.w2.calls] == [4096] * (rows // 4096) + ([rows % 4096] if rows % 4096 else []) + [PAGE]
    assert rig.dz.calls == len(rig.w2.calls) == math.ceil(rows / 4096) + 1
    assert rig.dz.rows_zeroed == rows + PAGE and {c.tp for c in rig.w2.calls} == {4096}


def test_a_grow_zeroes_only_the_added_pages_and_an_empty_reserve_only_the_draft_page(monkeypatch):
    rig = fx.Rig(monkeypatch)
    lane, own = 1, {0, 1}
    new1 = rig.admit(lane, 300)
    for d in own:  # the prompt rows of the first reservation
        rig.pool.per_dev[d][fx.rows_of_pages(new1)] = 0x11
    before = rig.snapshot()
    new2 = rig.admit(lane, 900)
    assert new2 and not set(new1) & set(new2)
    fx.assert_effect(rig, before, rig.zero_rows(lane, new2), own)
    assert rig.pg.reserve(lane, 900) == []
    before, n = rig.snapshot(), len(rig.w2.calls)
    rig.dz.zero_lane(lane, [])
    assert len(rig.w2.calls) == n + 1 and rig.w2.calls[-1].t_real == PAGE
    fx.assert_effect(rig, before, rig.zero_rows(lane, []), own)


def test_new_pages_that_are_not_the_end_of_the_lane_are_refused_before_any_call(monkeypatch, expect_error):
    rig = fx.Rig(monkeypatch)
    new = rig.pg.reserve(0, 700)
    before = rig.snapshot()
    for bad in ([999], new[:-1], new + [new[0]]):
        with expect_error(RuntimeError, "not the end of"):
            rig.dz.zero_lane(0, bad)
    assert rig.w2.calls == [] and all(np.array_equal(a, b) for a, b in zip(rig.pool.per_dev, before))


def test_owner_pair_one_is_the_other_devices(monkeypatch):
    """Lane 3 is pair 1's: devices 2, 3 are the owners; devices 0, 1 only ever see page 0."""
    rig, before, new, shared, lane = scenario(monkeypatch, True, lane=3)
    assert rig.owner_devices(3) == {2, 3}
    check(rig, before, new, shared, lane)
    for d in (0, 1):
        assert all((c.ids[d] // PAGE == 0).all() for c in rig.w2.calls)
        assert np.array_equal(rig.pool.per_dev[d][PAGE:], before[d][PAGE:])


# ------------------------------------------------------------------------------------------------------------------------ the stale draft rows (A's H6 hypothesis)
@PLAIN_AND_KSPLIT
def test_stale_draft_rows_of_a_previous_tenant_are_zero_after_the_admission_and_survive_without_it(monkeypatch, ksplit):
    """Tenant A of lane 1 leaves junk (0xA5 and 0x7F rows) in its pages and in the lane's draft scratch page; A releases, tenant B is admitted on the SAME lane and gets the recycled pages.  Without the hook B's draft rows are A's
    junk (negative control); with it every draft row of B reads cold and nobody else's bytes moved."""
    rig = fx.Rig(monkeypatch, ksplit=ksplit)
    lane, own = 1, {0, 1}
    for other in (0, 2, 3):
        rig.pg.reserve(other, 300)
    new_a = rig.pg.reserve(lane, 700)
    rig.pg.release(lane)
    new_b = rig.pg.reserve(lane, 700)
    assert set(new_b) == set(new_a)  # recycled pages
    rows = rig.zero_rows(lane, new_b)
    cold = fx.cold_row(ksplit)
    for d in own:  # negative control: no zero admission = A's bytes, every row stale
        stale = rig.pool.per_dev[d][rows]
        assert (stale != cold).any(axis=1).all() and {0xA5, 0x7F} <= set(np.unique(stale).tolist())
    before = rig.snapshot()
    rig.dz.zero_lane(lane, new_b)
    for d in own:
        assert (rig.pool.per_dev[d][rows] == cold).all(), "a draft row of the new tenant is not cold"
    fx.assert_effect(rig, before, rows, own)
    for other in (0, 2, 3):  # the other lanes' pages, with their junk, as they were
        pair, user = rig.pg.where(other)
        pool = rig.pg.pools[pair]
        theirs = fx.rows_of_pages(pool.table[user, : pool.mapped[user]].tolist())
        assert len(theirs) and all(np.array_equal(rig.pool.per_dev[d][theirs], before[d][theirs]) for d in range(4))
    r1 = fx.rows_of_pages([ZERO])
    assert all(np.array_equal(rig.pool.per_dev[d][r1], before[d][r1]) for d in range(4))  # page 1


# ------------------------------------------------------------------------------------------------------------------------ mutants
def _wrap_range(mp, edit):
    orig = e4.DraftZeroE4M3._zero_range

    def mutant(self, rm, own, user, first, last):
        a = edit(rm, own, user, first, last)
        return orig(self, rm, own, *a) if a is not None else 0

    mp.setattr(e4.DraftZeroE4M3, "_zero_range", mutant)


MUTANTS = {
    "zero_all_mapped_pages_incl_shared": lambda mp, rig: _wrap_range(
        mp, lambda rm, own, user, f, l: (user, 0, l) if isinstance(rm, PagedRows) else (user, f, l)
    ),
    "skip_the_draft_page": lambda mp, rig: _wrap_range(
        mp, lambda rm, own, user, f, l: None if isinstance(rm, dz_mod.DraftPageRows) else (user, f, l)
    ),
    "last_page_of_the_range_missed": lambda mp, rig: _wrap_range(
        mp, lambda rm, own, user, f, l: (user, f, l - PAGE) if isinstance(rm, PagedRows) else (user, f, l)
    ),
    "zero_the_other_lane": lambda mp, rig: _wrap_range(
        mp, lambda rm, own, user, f, l: (0, f, l) if isinstance(rm, PagedRows) else (user, f, l)
    ),
    "draft_page_is_the_zero_page": lambda mp, rig: mp.setattr(
        dz_mod.DraftPageRows, "rows", lambda self, user, pos: ZERO * PAGE + np.asarray(pos)
    ),
    "draft_page_of_user_0": lambda mp, rig: mp.setattr(
        dz_mod.DraftPageRows, "rows", lambda self, user, pos: draft_page(0) * PAGE + np.asarray(pos)
    ),
    "owner_ids_on_the_non_owner_pair": lambda mp, rig: mp.setattr(
        e4.DraftZeroE4M3, "_mask", lambda self, pair: [True] * 4
    ),
    "owner_pair_inverted": lambda mp, rig: mp.setattr(
        e4.DraftZeroE4M3, "_mask", lambda self, pair, o=e4.DraftZeroE4M3._mask: o(self, 1 - pair)
    ),
    "chunk_is_not_the_serving_chunk": lambda mp, rig: mp.setattr(e4, "CHUNK", 2048),
    "source_is_not_zero": lambda mp, rig: setattr(
        rig.dz,
        "zero_src",
        fx.MT([torch.ones(1, 1, 4096, 512, dtype=torch.bfloat16)] * 4, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ),
    "lane_arg_is_not_the_pair_local_lane": lambda mp, rig: mp.setattr(
        kqr, "kv_quant_rows", lambda s, i, p, *, t_real, lane=0, **kw: rig.w2(s, i, p, t_real=t_real, lane=0, **kw)
    ),
    "kernel_without_the_ksplit_ones_block": lambda mp, rig: setattr(rig.w2, "skip_ones", True),
}


@PLAIN_AND_KSPLIT
def test_the_battery_passes_unmutated(monkeypatch, ksplit):
    check(*scenario(monkeypatch, ksplit))


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_is_caught(monkeypatch, expect_error, name):
    with expect_error(CAUGHT, "."):
        check(*scenario(monkeypatch, True, mutate=MUTANTS[name]))


@pytest.mark.parametrize("name", [n for n in sorted(MUTANTS) if n != "kernel_without_the_ksplit_ones_block"])
def test_the_plain_pool_catches_the_same_mutants(monkeypatch, expect_error, name):
    with expect_error(CAUGHT, "."):
        check(*scenario(monkeypatch, False, mutate=MUTANTS[name]))


# ------------------------------------------------------------------------------------------------------------------------ refusals
def test_a_static_slab_has_no_e4m3_form(monkeypatch, expect_error):
    rig = fx.Rig(monkeypatch)
    rig.model.paged = None
    with expect_error(ValueError, "needs the paged pool"):
        dz_mod.DraftZero(rig.model, rig.io, lanes_per_pair=2)


def test_the_w2_prefill_gate_is_respected(monkeypatch, expect_error):
    rig = fx.Rig(monkeypatch)
    monkeypatch.setitem(kv_pool.READY, "prefill", False)
    with expect_error(NotImplementedError, "no prefill writer"):
        dz_mod.DraftZero(rig.model, rig.io, lanes_per_pair=2)


def test_no_owner_flags_is_refused_never_guessed(monkeypatch, expect_error):
    rig = fx.Rig(monkeypatch)
    monkeypatch.setenv(sp4_dev.QSA_MASK_ENV, "0")
    with expect_error(ValueError, "owner flags"):
        rig.dz.warm()
    new = rig.pg.reserve(0, 300)
    with expect_error(ValueError, "owner flags"):
        rig.dz.zero_lane(0, new)
    assert rig.w2.calls == []


def test_a_pool_that_is_not_a_w2_row_is_refused(monkeypatch, expect_error):
    rig = fx.Rig(monkeypatch)
    rig.model.draft.layer.mix.chain.kv_cols = 544
    with expect_error(ValueError, "not a W2 pool row"):
        dz_mod.DraftZero(rig.model, rig.io, lanes_per_pair=2)
    rig.model.draft.layer.mix.chain.kv_cols = 512
    rig.model.draft.layer.mix.chain.layout = fx.kl.KvLayout("bf16")
    with expect_error(ValueError, "on a bf16 pool"):
        e4.DraftZeroE4M3(rig.model, rig.io)


def test_a_zero_source_allocated_after_a_trace_capture_is_reported(monkeypatch, expect_error):
    rig = fx.Rig(monkeypatch)
    rig.io.captured = lambda: True
    monkeypatch.setattr(persist_guard, "LATE", [])
    dz_mod.DraftZero(rig.model, rig.io, lanes_per_pair=2)
    assert [w for w, _ in persist_guard.LATE] == ["DraftZeroE4M3.zero_src"]
    monkeypatch.setenv(persist_guard.STRICT_ENV, "1")
    with expect_error(RuntimeError, "AFTER a decode trace"):
        dz_mod.DraftZero(rig.model, rig.io, lanes_per_pair=2)
