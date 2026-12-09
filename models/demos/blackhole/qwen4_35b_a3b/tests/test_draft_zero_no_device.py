# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: A12 (D-551) device-side zero of the MTP draft chain's pages at admission (``ttnn/draft_zero.py``) on torch-backed fakes of the few ttnn ops P1's chunk writer uses, FOUR simulated devices (one pool per device, the owner-flag
rows per device): the zero set is exactly ``PagedKV.reserve``'s return + the lane's draft scratch page (never a shared page, page 0 / 1, another lane, the non-owner pair's devices), the K-split ones block survives, the op keys are
the two chunk shapes whatever n and the page ids, the static slab form, the refusals, and the flag rows are the keys ``LayerPF`` creates.  The fakes do not model NaN (see the brief: the blend is exact for finite rows only)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero as dz_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import StaticRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, draft_page

WD, HD = 8, 4  # toy plain row [V | K]
CTX = 1024 + 128
H = POOL_USERS = 2  # adapter lanes 0, 1 = pair 0; 2, 3 = pair 1
CHIPS = (0, 1, 2, 3)


class Calls(list):
    """slice_write (begin, end) list + the program-key-relevant shapes of the other ops."""

    slices, gathers, sources = (), (), ()


@pytest.fixture
def fake_ttnn(monkeypatch):
    calls = Calls()
    calls.slices, calls.gathers, calls.sources = [], [], []

    def slice_(x, b, e, memory_config=None):
        calls.slices.append((tuple(x.shape), tuple(b), tuple(e)))
        return x[tuple(slice(i, j) for i, j in zip(b, e))].clone()

    monkeypatch.setattr(ttnn, "slice", slice_)

    def slice_write(src, dst, b, e, st):
        calls.append((tuple(b), tuple(e)))
        dst[tuple(slice(i, j) for i, j in zip(b, e))] = src

    monkeypatch.setattr(ttnn.experimental, "slice_write", slice_write)
    monkeypatch.setattr(ttnn, "to_layout", lambda x, lay, memory_config=None: x)
    monkeypatch.setattr(ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(ttnn, "multiply", lambda a, b, memory_config=None: a * b)
    monkeypatch.setattr(ttnn, "add", lambda a, b, memory_config=None: a + b)
    monkeypatch.setattr(ttnn, "reshape", lambda x, shape: x.reshape(shape))

    def from_torch(t, **kw):
        if t.dtype == torch.bfloat16 and t.dim() == 4:  # a zero source ([1, 1, t, wd]); the ids are int64 [1, n]
            calls.sources.append(tuple(t.shape))
        return t.clone()

    monkeypatch.setattr(ttnn, "from_torch", from_torch)

    def embedding(ids, w, layout=None, memory_config=None):
        calls.gathers.append(ids.numel())
        return w[0, 0][ids.long()]

    monkeypatch.setattr(ttnn, "embedding", embedding)
    return calls


class FakeIO:
    """``MeshIO``'s surface the zero uses: the mesh, the chips, the persistent flag rows (here: the row of the CURRENT simulated device ``d``)."""

    mesh = None

    def __init__(self, chips=CHIPS):
        self.chips, self._const, self.d = tuple(chips), {}, 0

    def scalar_row(self, values, key=None, width=2048):
        self._const[(key if key is not None else tuple(values), width)] = None
        return torch.full((1, 1, 1, width), float(values[self.d])).bfloat16()


def poison(shape, seed):
    return (
        torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).bfloat16() + 3
    )  # finite, practically never 0


class Rig:
    """``DraftZero`` over four simulated devices: ``run`` zeroes lane ``lane`` on every device (the SPMD program), each with its own pool and flag row."""

    def __init__(self, paged=True, ctx=CTX, wd=WD, hd=HD, seeds=(1, 2), chips=CHIPS, lpp=None):
        self.ctx, self.wd, self.hd = ctx, wd, hd
        self.pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=ctx, shuffle_seeds=seeds) if paged else None
        shape = (1, 1, self.pg.n_pages * PAGE, wd) if paged else (1, POOL_USERS, ctx, wd)
        self.pools = [poison(shape, 10 + d) for d in range(len(chips))]
        s = SimpleNamespace(rm=self.pg.rowmaps[0] if paged else StaticRows(ctx), head_dim=hd, ctx=ctx)
        self.chain = SimpleNamespace(kv=None, kv_cols=wd, s=s)
        trunk = SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=SimpleNamespace(kv_cols=wd, s=s)))
        draft = SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=self.chain))
        self.model = SimpleNamespace(layers=[trunk], draft=SimpleNamespace(layer=draft), paged=self.pg)
        self.io = FakeIO(chips)
        self.dz = dz_mod.DraftZero(self.model, self.io, lanes_per_pair=None if paged else (lpp or POOL_USERS))

    def run(self, lane, new=None):
        for d in range(len(self.pools)):
            self.io.d, self.chain.kv = d, self.pools[d]
            n = self.dz.zero_lane(lane, new)
        return n

    def snapshot(self):
        return [p.clone() for p in self.pools]

    def cold_row(self):
        row = torch.zeros(self.wd, dtype=torch.bfloat16)
        if self.wd != 2 * self.hd:
            row[self.hd : ksp.K_COL] = 1.0
        return row


def rows_of_pages(pages):
    return np.concatenate([p * PAGE + np.arange(PAGE) for p in pages]) if len(pages) else np.zeros(0, dtype=np.int64)


def assert_only_rows_changed(rig, before, rows, owner_devices, cold=None):
    """Every owner device: ``rows`` hold the cold row, every other row is bit-equal to before; every other device: the whole pool is bit-equal."""
    cold = rig.cold_row() if cold is None else cold
    mask = torch.zeros(before[0].shape[2], dtype=torch.bool)
    mask[torch.from_numpy(np.asarray(rows, dtype=np.int64))] = True
    for d, (a, b) in enumerate(zip(rig.pools, before)):
        if d in owner_devices:
            assert torch.equal(
                a[0, 0][mask], cold.expand(int(mask.sum()), -1)
            ), f"device {d}: rows are not the cold row"
            assert torch.equal(a[0, 0][~mask], b[0, 0][~mask]), f"device {d}: a row outside the zero set changed"
        else:
            assert torch.equal(a, b), f"device {d} (the non-owner pair) changed"


# ------------------------------------------------------------------------------------------------------------------------ the chunk plan
def test_the_flag_is_off_by_default_and_on_only_for_1(monkeypatch):
    monkeypatch.delenv(dz_mod.ENV, raising=False)
    assert not dz_mod.enabled()
    for v, want in (("0", False), ("1", True), ("true", False), ("", False)):
        monkeypatch.setenv(dz_mod.ENV, v)
        assert dz_mod.enabled() is want


def test_the_chunk_is_the_serving_prefill_chunk():
    import inspect

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad

    assert dz_mod.CHUNK == 4096 and "chunk=4096" in inspect.getsource(ad.Qwen4MTPForCausalLM._build)
    assert ad.DRAFT_ZERO_ENV == dz_mod.ENV == "QWEN4_DRAFT_ZERO"


@pytest.mark.parametrize("chunk", [512, 4096])
def test_plan_covers_the_range_exactly_with_the_two_shapes_only(chunk):
    for first in (0, PAGE, 5 * PAGE, 3 * chunk):
        for pages in range(0, 70):
            last = first + pages * PAGE
            calls = dz_mod.plan(first, last, chunk)
            hit = np.zeros(last - first, dtype=np.int64)
            for p0, t in calls:
                assert t in (chunk, PAGE) and p0 % PAGE == 0
                assert first <= p0 and p0 + t <= last, f"call ({p0}, {t}) leaves [{first}, {last})"
                hit[p0 - first : p0 - first + t] += 1
            assert (hit >= 1).all(), f"rows of [{first}, {last}) not covered"
            n = last - first
            assert len(calls) == (-(-n // chunk) if n >= chunk else pages)
            assert sum(t for _, t in calls) == n or n >= chunk  # an overlap exists only with a final chunk


def test_plan_refuses_a_range_that_is_not_whole_pages(expect_error):
    for first, last in ((1, PAGE), (0, PAGE + 1), (PAGE, 0), (-PAGE, PAGE)):
        with expect_error(ValueError, "whole number"):
            dz_mod.plan(first, last)


def test_the_draft_page_row_map_is_the_pool_scratch_page(fake_ttnn):
    rig = Rig()
    rm = rig.pg.rowmaps[0]
    dp = dz_mod.DraftPageRows(POOL_USERS)
    for u in range(POOL_USERS):
        assert (dp.rows(u, np.arange(PAGE - 1)) == rm.scratch(u, rm.ctx - PAGE + np.arange(PAGE - 1))).all()
        assert dp.segments(u, 0, PAGE) == [(0, PAGE, draft_page(u) * PAGE)]
        assert dp.rows(u, np.arange(PAGE)).min() >= 2 * PAGE  # never the scratch or the zero page
    assert dp.paged is True


def test_the_draft_page_row_map_refuses_what_is_not_the_whole_page(expect_error):
    dp = dz_mod.DraftPageRows(POOL_USERS)
    for fn in (
        lambda: dp.rows(0, np.array([PAGE])),
        lambda: dp.rows(0, np.array([-1])),
        lambda: dp.rows(POOL_USERS, np.arange(PAGE)),
        lambda: dp.segments(0, 0, 64),
        lambda: dp.segments(0, 128, PAGE),
        lambda: dp.segments(-1, 0, PAGE),
    ):
        with expect_error(ValueError):
            fn()


# ------------------------------------------------------------------------------------------------------------------------ the zero set
@pytest.mark.parametrize("lane", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", [0, 7])
def test_zero_set_is_the_reserve_return_plus_the_draft_page(fake_ttnn, lane, seed):
    rig = Rig(seeds=(seed, seed + 1))
    pair, user = rig.pg.where(lane)
    for other in range(4):  # the other lanes hold pages too (their rows must stay)
        if other != lane:
            rig.pg.reserve(other, 300)
    new = rig.pg.reserve(lane, 700)
    before = rig.snapshot()
    n = rig.run(lane, new)
    rows = np.concatenate([rows_of_pages(new), rows_of_pages([draft_page(user)])])
    assert n == (len(new) + 1) * PAGE and len(new) == 6
    assert_only_rows_changed(rig, before, rows, owner_devices={2 * pair, 2 * pair + 1})
    zero_set = {int(r) // PAGE for r in rows}
    assert not zero_set & {0, 1}  # the scratch and the zero page
    assert zero_set - {draft_page(user)} == set(new)


def test_a_grow_zeroes_only_the_newly_added_pages(fake_ttnn):
    rig = Rig()
    lane = 1
    pair, user = rig.pg.where(lane)
    own = {2 * pair, 2 * pair + 1}
    new1 = rig.pg.reserve(lane, 300)
    rig.run(lane, new1)
    for d in own:  # the prompt rows of the first reservation
        rig.pools[d][0, 0][torch.from_numpy(rows_of_pages(new1))] = 5.0
    new2 = rig.pg.reserve(lane, 900)
    assert new2 and not set(new1) & set(new2)
    before = rig.snapshot()
    rig.run(lane, new2)
    assert_only_rows_changed(rig, before, np.concatenate([rows_of_pages(new2), rows_of_pages([draft_page(user)])]), own)
    assert rig.pg.reserve(lane, 900) == []  # an idempotent re-reserve returns nothing: only the draft page is zeroed
    before = rig.snapshot()
    assert rig.run(lane, []) == PAGE
    assert_only_rows_changed(rig, before, rows_of_pages([draft_page(user)]), own)


def test_shared_prefix_pages_are_never_zeroed(fake_ttnn):
    """A cache hit maps the donor's pages as the first logical pages of the new lane; ``reserve`` then returns only the pages after them."""
    rig = Rig()
    donor, taker = 0, 1
    rig.pg.reserve(donor, 300)
    pool = rig.pg.pools[0]
    shared = [int(p) for p in pool.table[donor, :2]]
    pool.table[1, :2], pool.mapped[1] = shared, 2  # the shared prefix (what a prefix-cache attach does to the table)
    new = rig.pg.reserve(taker, 900)
    assert len(new) == 6 and not set(new) & set(shared)
    before = rig.snapshot()
    rig.run(taker, new)
    rows = np.concatenate([rows_of_pages(new), rows_of_pages([draft_page(1)])])
    assert_only_rows_changed(rig, before, rows, {0, 1})
    for d in (0, 1):  # ... and the donor's pages are as they were
        assert torch.equal(
            rig.pools[d][0, 0][torch.from_numpy(rows_of_pages(shared))],
            before[d][0, 0][torch.from_numpy(rows_of_pages(shared))],
        )


@pytest.mark.parametrize("context", [256, 1024, 8192, 16000])
def test_the_adapters_reservation_is_the_whole_slot_the_driver_reserves_again(context):
    """The zero covers what the adapter's ``reserve`` returns; ``PrefillDriver.prefill_forward`` reserves ``slot_rows`` = context + 128 rows right after and must map nothing more (a page mapped later would not be zeroed)."""
    pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=context + 128)
    new = pg.reserve(0, context)
    assert len(new) == (context + 128) // PAGE
    assert pg.reserve(0, context + 128) == []


def test_new_pages_that_are_not_the_end_of_the_lane_are_refused(fake_ttnn, expect_error):
    rig = Rig()
    new = rig.pg.reserve(0, 700)
    before = rig.snapshot()
    for bad in ([999], new[:-1], new + [new[0]]):
        with expect_error(RuntimeError, "not the end of"):
            rig.run(0, bad)
    assert all(torch.equal(a, b) for a, b in zip(rig.pools, before))  # nothing was written


def test_owner_devices_get_the_zero_and_the_other_pair_reads_back_what_it_holds(fake_ttnn):
    rig = Rig()
    new = rig.pg.reserve(3, 700)  # pair 1: devices 2, 3 own the lane
    before = rig.snapshot()
    rig.run(3, new)
    for d in (0, 1):
        assert torch.equal(rig.pools[d], before[d])
    for d in (2, 3):
        assert not torch.equal(rig.pools[d], before[d])
    # every device ran the SAME op sequence (one SPMD program): same calls on the four devices
    per_dev = len(fake_ttnn) // 4
    assert len(fake_ttnn) == 4 * per_dev and all(
        fake_ttnn[i * per_dev : (i + 1) * per_dev] == fake_ttnn[:per_dev] for i in range(4)
    )


def test_the_ksplit_ones_block_survives_the_zero(fake_ttnn):
    wd, hd = ksp.KV_WIDTH, ksp.HD
    rig = Rig(wd=wd, hd=hd)
    new = rig.pg.reserve(2, 300)
    before = rig.snapshot()
    rig.run(2, new)
    rows = np.concatenate([rows_of_pages(new), rows_of_pages([draft_page(0)])])
    cold = rig.cold_row()
    assert cold[hd : ksp.K_COL].eq(1.0).all() and not cold[:hd].any() and not cold[ksp.K_COL :].any()
    assert_only_rows_changed(rig, before, rows, {2, 3}, cold)
    assert fake_ttnn.sources and all(s[3] == wd for s in fake_ttnn.sources)


def test_a_row_of_the_wrong_width_is_refused(fake_ttnn, expect_error):
    with expect_error(ValueError, "neither"):
        Rig(wd=WD + 2)


# ------------------------------------------------------------------------------------------------------------------------ program keys
def keys_of(calls):
    """What keys a program: the gathers' id counts, every slice's (input shape, begin, end), every slice_write's piece rows (the row is a runtime arg), the source shapes."""
    return (
        sorted(set(calls.gathers)),
        sorted(set(calls.slices)),
        sorted({(b[0], b[1], b[3], e[0], e[1], e[2] - b[2], e[3]) for b, e in calls}),
        sorted(set(calls.sources)),
    )


def test_the_same_request_on_other_pages_gives_identical_op_keys(fake_ttnn, monkeypatch):
    monkeypatch.setattr(dz_mod, "CHUNK", 512)
    seen = []
    for seeds in ((0, 1), (3, 4), (9, 2)):
        rig = Rig(ctx=2048 + 128, seeds=seeds)
        new = rig.pg.reserve(1, 1400)
        fake_ttnn.slices.clear(), fake_ttnn.gathers.clear(), fake_ttnn.sources.clear(), fake_ttnn.clear()
        rig.run(1, new)
        seen.append(keys_of(fake_ttnn))
    assert (
        seen[0] == seen[1] == seen[2] and seen[0][0] == [PAGE, 512] and seen[0][1]
    )  # chunk gathers and 128-row slices of the chunk were exercised


@pytest.mark.parametrize("tokens", [100, 130, 700, 1000, 4200, 5000, 8190])
def test_every_op_key_is_one_of_the_two_chunk_shapes_whatever_n(fake_ttnn, tokens):
    """Real 4096 chunk: n >= 4096 rows is chunk calls (ids 4096), shorter is 128-row page calls; the only slices are 128-row pieces of a 4096-row chunk; no key holds n or a page id."""
    rig = Rig(ctx=8192 + 128)
    new = rig.pg.reserve(2, tokens)
    rig.run(2, new)
    gathers, slices, writes, sources = keys_of(fake_ttnn)
    assert set(gathers) <= {4096, PAGE} and set(sources) <= {(1, 1, 4096, WD), (1, 1, PAGE, WD)}
    for shape, b, e in slices:
        assert shape == (1, 1, 4096, WD) and e[2] - b[2] == PAGE and b[2] % PAGE == 0  # (j, 128) pieces of a chunk
    assert {w[5] for w in writes} == {PAGE} and len(
        {w[2] for w in writes}
    ) == 1  # one slice_write piece length, one column start
    # the whole key set is bounded by the chunk geometry: <= 2 gathers, 2 sources, 32 slices, 1 slice_write
    assert len(gathers) <= 2 and len(sources) <= 2 and len(slices) <= 4096 // PAGE and len(writes) == 1


def test_the_key_set_does_not_grow_with_n_after_the_first_request(fake_ttnn):
    rig = Rig(ctx=8192 + 128)
    union = None
    for lane, tokens in ((0, 8190), (1, 5000), (2, 130), (3, 4200), (0, 300)):
        fake_ttnn.slices.clear(), fake_ttnn.gathers.clear(), fake_ttnn.sources.clear(), fake_ttnn.clear()
        if tokens == 300:
            rig.pg.release(0)
        new = rig.pg.reserve(lane, tokens)
        rig.run(lane, new)
        k = keys_of(fake_ttnn)
        if union is None:
            union = [set(x) for x in k]
        else:
            assert all(set(x) <= u for x, u in zip(k, union)), f"lane {lane} n {tokens} added an op key"


# ------------------------------------------------------------------------------------------------------------------------ the chunk overlap
def test_chunks_with_an_overlapping_final_chunk_zero_exactly_the_range(fake_ttnn, monkeypatch):
    monkeypatch.setattr(dz_mod, "CHUNK", 512)
    rig = Rig(ctx=2048 + 128)
    for lane in range(4):
        rig.pg.reserve(lane, 300)
    new = rig.pg.reserve(1, 1500)  # 8 more pages: not a multiple of the 4-page chunk -> a final overlapping chunk
    before = rig.snapshot()
    rig.run(1, new)
    rows = np.concatenate([rows_of_pages(new), rows_of_pages([draft_page(1)])])
    assert_only_rows_changed(rig, before, rows, {0, 1})
    assert fake_ttnn.gathers.count(512) >= 2 and PAGE in fake_ttnn.gathers


# ------------------------------------------------------------------------------------------------------------------------ static slab
def test_static_form_zeroes_the_lanes_whole_slot_on_its_pair_only(fake_ttnn, monkeypatch):
    monkeypatch.setattr(dz_mod, "CHUNK", 512)
    rig = Rig(paged=False)
    lane = 3  # pair 1, slot 1
    before = rig.snapshot()
    n = rig.run(lane)
    assert n == CTX
    cold = rig.cold_row()
    for d in range(4):
        if d in (2, 3):
            assert torch.equal(rig.pools[d][0, 1], cold.expand(CTX, -1))  # the whole slot
            assert torch.equal(rig.pools[d][0, 0], before[d][0, 0])  # the other slot of the pair
        else:
            assert torch.equal(rig.pools[d], before[d])
    # static op keys: slices of the slab at (slot, p0) for the fixed chunk grid (independent of any n)
    assert {(b[1], e[1] - b[1]) for b, e in fake_ttnn} == {(1, 1)}  # slot 1, one slot


def test_static_form_with_the_default_chunk_is_one_page_call_per_page(fake_ttnn):
    rig = Rig(paged=False)
    rig.run(0)
    assert fake_ttnn.gathers == [] and len(fake_ttnn) == 4 * (CTX // PAGE)  # 4 devices x one slice_write per page


def test_static_form_needs_its_lane_split(fake_ttnn, expect_error):
    rig = Rig(paged=False)
    rig.dz.lpp = None
    with expect_error(ValueError, "lanes_per_pair"):
        rig.run(0)


def test_a_paged_chain_with_no_paged_model_is_the_wiring_mismatch_p1_refuses(fake_ttnn, expect_error):
    rig = Rig(paged=True)
    rig.dz.paged = None
    rig.dz.lpp = 2
    with expect_error(RuntimeError, "pool is paged"):
        rig.run(0)


# ------------------------------------------------------------------------------------------------------------------------ refusals
def test_a_paged_pool_without_the_owner_flag_blend_is_refused(fake_ttnn, monkeypatch, expect_error):
    monkeypatch.setenv(sp4_dev.QSA_MASK_ENV, "0")
    rig = Rig()
    new = rig.pg.reserve(0, 300)
    with expect_error(ValueError, "owner-flag blend"):
        rig.run(0, new)


def test_a_static_two_pair_mesh_without_flags_is_refused_but_one_pair_writes_everywhere(
    fake_ttnn, monkeypatch, expect_error
):
    monkeypatch.setenv(sp4_dev.QSA_MASK_ENV, "0")
    rig = Rig(paged=False)
    with expect_error(ValueError, "owner-flag blend"):
        rig.run(0)
    monkeypatch.delenv(sp4_dev.QSA_MASK_ENV)
    one = Rig(paged=False, chips=(0, 1))  # a single QSA pair: every device is an owner, no mask
    assert one.dz._mask(0) is None
    one.run(1)
    for p in one.pools:
        assert torch.equal(p[0, 1], one.cold_row().expand(CTX, -1))


# ------------------------------------------------------------------------------------------------------------------------ flag rows
@pytest.mark.parametrize("wd, hd", [(WD, HD), (ksp.KV_WIDTH, ksp.HD), (512, 256)])
def test_warm_creates_the_rows_layerpf_keys_and_nothing_new_when_they_exist(fake_ttnn, wd, hd):
    rig = Rig(wd=wd, hd=hd)
    lp = object.__new__(sp4_dev.LayerPF)
    lp.io_getter = lambda: rig.io
    # the trunk's rows, created the way ``LayerPF.warm_consts`` does: ``qp.chain.kv_cols`` width, both pairs
    for pair in (0, 1):
        flags = sp4_dev.qsa_own_flags("auto", CHIPS, pair)
        lp._flag_rows(flags, wd)
    trunk_keys = set(rig.io._const)
    assert len(trunk_keys) == 4
    assert rig.dz.warm() == 0 and set(rig.io._const) == trunk_keys  # the draft chain finds the trunk's rows
    fresh = Rig(wd=wd, hd=hd)
    assert fresh.dz.warm() == 4 and set(fresh.io._const) == trunk_keys  # and builds the very same keys itself


def test_warm_refuses_a_pool_it_cannot_mask(fake_ttnn, monkeypatch, expect_error):
    monkeypatch.setenv(sp4_dev.QSA_MASK_ENV, "0")
    with expect_error(ValueError, "owner-flag blend"):
        Rig().dz.warm()


# ------------------------------------------------------------------------------------------------------------------------ source tensor
def test_every_call_uploads_its_own_source_and_the_host_copy_is_never_changed(fake_ttnn):
    rig = Rig(ctx=2048 + 128)
    new = rig.pg.reserve(0, 1200)
    rig.run(0, new)
    assert len(fake_ttnn.sources) == 4 * (len(new) + 1)  # one source per call per device, none shared across calls
    h = rig.dz._host
    assert set(h) <= {PAGE, 4096} and all(not x.any() for x in h.values())  # plain rows: all zero, never written
