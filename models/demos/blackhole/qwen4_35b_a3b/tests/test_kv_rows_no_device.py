# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: KV row addressing of the QSA decode host feeds (``kv_rows``, P1 of LONG_CONTEXT_PLAN.md 4.3).

* the default (``StaticRows``) is today's ``user * ctx + pos`` slab, byte for byte (the unchanged feed tests are the bit gate; here the formulas);
* a paged row map (identity-like or permuted page ids) gives the SAME tables as the static slab once every KV row id is translated back to (lane, logical position): ``fill`` / ``mt_row`` / ``mt_start`` of
  ``host`` / ``host_lanes`` / ``host_lanes_draft`` / ``LaneTables`` (with and without K-split), and the whole selection (remapped ids + base 0 == static ids + ``user * ctx``);
* the scratch rules: parked / dead pool lanes write distinct rows of the scratch page, the zero row is never written, MTP draft rows are per-lane, nothing a live lane owns is ever a write target of another lane.
"""

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import SUPPORTED, LaneTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_layout import KvLayout
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows, StaticRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH, ZERO, PairPool, reserved_pages

CTX = 4224  # 33 pages
SENT = qs.SENT
KV, ZER, DRAFT, PARK = 0, 1, 2, 3


def shape(users, ctx=CTX, rowmap=None, pad_to=0):
    return qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, ctx, pad_to, rowmap)


def rope(ctx=CTX):
    g = torch.Generator().manual_seed(1)
    return torch.randn(ctx, 64, generator=g), torch.randn(ctx, 64, generator=g)


def paged_pool(users, ctx=CTX, seed=None, tokens=None, extra=40):
    """A pair pool of ``users`` lanes, every lane mapped to ``tokens`` tokens (default all of ctx) from a free list shuffled by ``seed`` (None: allocation order)."""
    pool = PairPool(reserved_pages(users) + users * (ctx // PAGE) + extra, users, ctx // PAGE, reserved_pages(users))
    if seed is not None:
        np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(users):
        pool.reserve(lane, ctx if tokens is None else tokens)
    return pool


def classify(rm, rows, ctx=CTX):
    """KV row ids -> (kind, lane, offset): the logical meaning of a row, independent of the layout."""
    rows = np.asarray(rows, dtype=np.int64)
    kind, lane, off = np.zeros_like(rows), np.zeros_like(rows), np.zeros_like(rows)
    if not rm.paged:
        lane, off = rows // ctx, rows % ctx
        zero = (lane == 0) & (off == ctx - 1)
        draft = (off >= ctx - 1 - qs.SCRATCH_ROWS) & ~zero
        kind[zero], kind[draft] = ZER, DRAFT
        off = np.where(draft, off - (ctx - PAGE), np.where(zero, 0, off))
        return kind, lane, off
    pool = rm.pool
    owner = {}
    for u in range(pool.lanes):
        for lp in range(pool.mapped[u]):
            owner[int(pool.table[u, lp])] = (u, lp)
    for i, r in np.ndenumerate(rows):
        pg, o = int(r) // PAGE, int(r) % PAGE
        if pg == ZERO:
            kind[i] = ZER
        elif pg == SCRATCH:
            kind[i], off[i] = PARK, o
        elif pg < reserved_pages(pool.lanes):
            kind[i], lane[i], off[i] = DRAFT, pg - 2, o
        else:
            lane[i], lp = owner[pg]
            off[i] = lp * PAGE + o
    return kind, lane, off


def split_rows(tab):
    return tab[0].reshape(-1).to(torch.int64).numpy()


def row_tables(h, nlive_pool):
    """The three KV-row tables of a feed dict as int64 vectors."""
    return {n: split_rows(h[n]) for n in ("mt_row", "mt_start", "fill")}


def assert_same_logical(srm, prm, hs, hp, live_rows):
    """Static feed ``hs`` and paged feed ``hp`` carry the same logical rows; every other table is bit-identical."""
    assert set(hs) == set(hp)
    for name in hs:
        if name in ("mt_row", "mt_start", "fill"):
            continue
        assert torch.equal(
            ttnn.to_torch(ttnn.from_torch(*[hs[name][0]], dtype=hs[name][1], layout=hs[name][2])),
            ttnn.to_torch(ttnn.from_torch(*[hp[name][0]], dtype=hp[name][1], layout=hp[name][2])),
        ), name
    fs, fp = split_rows(hs["fill"]), split_rows(hp["fill"])
    keep = split_rows(hs["keep_bits"])
    assert ((fs == SENT) == (fp == SENT)).all() and (
        fs[keep != 0] == fp[keep != 0]
    ).all()  # holes / the 0 filler of selected columns are the same
    m = (fs != SENT) & (keep == 0)  # the real rows: tail tokens and the dead-lane zero row
    ks, kp = classify(srm, fs[m]), classify(prm, fp[m])
    assert all((a == b).all() for a, b in zip(ks, kp))
    for name in [n for n in ("mt_row", "mt_start") if n in hs]:
        a, b = split_rows(hs[name]), split_rows(hp[name])
        live = np.zeros(len(a), dtype=bool)
        live[live_rows] = True
        ka, kb = classify(srm, a[live]), classify(prm, b[live])
        assert all((x == y).all() for x, y in zip(ka, kb))  # mt_start: the row of position (P & ~31) of the lane's slab
        if name == "mt_row":
            assert (classify(prm, b[~live])[0][a[~live] != 0] != KV).all()  # dead rows never write data


def test_default_rowmap_is_the_static_slab():
    s = shape(4)
    rm = s.rm
    assert isinstance(rm, StaticRows) and not rm.paged and s.rm is rm and shape(4) == shape(4, rowmap=PagedRows)
    u, p = np.arange(4)[:, None], np.arange(0, CTX - 1, 301)[None, :]
    assert (rm.rows(u, p) == u * CTX + p).all() and (rm.write_rows(u, p, u < 2) == u * CTX + p).all()
    assert rm.zero == CTX - 1 and rm.slab_park == CTX - 32 and (rm.scratch(2, CTX - 5) == 2 * CTX + CTX - 5).all()
    assert (rm.block_base(u) == u * CTX).all()
    offs = qs.block_offsets_host(shape(4), 3, 2)  # the formula before the row map existed
    ref = torch.zeros(32, 2048, dtype=torch.int64)
    for lane in range(8):
        ref[3 + lane] = (lane // 2) * CTX + torch.arange(4).repeat(512)
    assert torch.equal(offs, ref)


def test_paged_rowmap_validates_its_pool(expect_error):
    with expect_error(ValueError, "reserves 6 pages"):
        PagedRows(PairPool(400, 4, CTX // PAGE), CTX)  # reserved = 1
    with expect_error(ValueError, "multiple of 128"):
        PagedRows(paged_pool(2), CTX - 64)
    rm = PagedRows(paged_pool(2, tokens=300), CTX)
    with expect_error(ValueError, "lane 1 position 384 is on an unmapped page"):
        rm.rows(1, 384)  # 300 tokens = pages 0..2
    assert int(rm.rows(1, 383)) // PAGE >= reserved_pages(2) and (rm.block_base([0, 1]) == 0).all()
    with expect_error(ValueError, "draft scratch rows live in"):
        rm.scratch(0, 100)


@pytest.mark.parametrize("seed", [None, 5])
@pytest.mark.parametrize("users,live,rpu", [(4, 3, 1), (4, 4, 2), (8, 5, 2)])
def test_feeds_are_the_static_feeds_up_to_the_row_map(users, live, rpu, seed):
    cos, sin = rope()
    pool = paged_pool(users, seed=seed)
    srm, prm = StaticRows(CTX), PagedRows(pool, CTX)
    si_s = qs.StepInputs(shape(users, rowmap=srm), 0, cos, sin, live, rpu)
    si_p = qs.StepInputs(shape(users, rowmap=prm), 0, cos, sin, live, rpu)
    nlive = live * rpu
    rng = np.random.default_rng(users * 10 + rpu)
    for pos in (0, 3, 4, 127, 128, 2047, 2051, 4000):
        lp = [int(min(pos + (k % rpu) + int(rng.integers(0, 3)), CTX - 2)) for k in range(nlive)]
        if rpu == 1:
            assert_same_logical(srm, prm, si_s.host(pos), si_p.host(pos), list(range(nlive)))
        assert_same_logical(srm, prm, si_s.host_lanes(lp), si_p.host_lanes(lp), list(range(nlive)))
        if pos < 4000 and rpu * 2 <= qs.SCRATCH_ROWS:
            for d in (1, 2):
                hs, hp = si_s.host_lanes_draft(lp, d), si_p.host_lanes_draft(lp, d)
                assert_same_logical(srm, prm, hs, hp, list(range(nlive)))
                kinds = classify(prm, split_rows(hp["mt_row"])[:nlive])
                assert (kinds[0] == DRAFT).all()  # the draft row of every live lane is in ITS OWN draft page
                assert (kinds[1] == np.arange(nlive) // rpu).all()


@pytest.mark.parametrize("seed", [None, 11])
@pytest.mark.parametrize("users,live,rpu", [(4, 4, 2), (8, 6, 2), (8, 8, 1)])
def test_lane_tables_paged_equal_static_and_equal_host_lanes(users, live, rpu, seed):
    cos, sin = rope()
    pool = paged_pool(users, seed=seed)
    srm, prm = StaticRows(CTX), PagedRows(pool, CTX)
    si_s = qs.StepInputs(shape(users, rowmap=srm), 0, cos, sin, live, rpu)
    si_p = qs.StepInputs(shape(users, rowmap=prm), 0, cos, sin, live, rpu)
    nlive = live * rpu
    fast_s, fast_p = LaneTables(si_s, SUPPORTED), LaneTables(si_p, SUPPORTED)
    rng = np.random.default_rng(3)
    for _ in range(6):
        lp = rng.integers(0, CTX - 2, nlive).tolist()
        hp = fast_p(lp)
        assert_same_logical(srm, prm, fast_s(lp), hp, list(range(nlive)))
        ref = si_p.host_lanes(lp)  # the python reference of the SAME paged map: LaneTables stays bit exact with it
        for name in hp:
            assert torch.equal(
                ttnn.to_torch(ttnn.from_torch(hp[name][0], dtype=hp[name][1], layout=hp[name][2])),
                ttnn.to_torch(ttnn.from_torch(ref[name][0], dtype=ref[name][1], layout=ref[name][2])),
            ), name


@pytest.mark.parametrize("k", [2, 8])
def test_ksplit_tables_paged(k):
    users, live, rpu = 2, 2, 2
    pad = 2112
    cos, sin = rope()
    pool = paged_pool(users)
    srm, prm = StaticRows(CTX), PagedRows(pool, CTX)
    ks = ksp.KSplit(lanes=live * rpu, k=k)
    si_s = qs.StepInputs(shape(users, rowmap=srm, pad_to=pad), 0, cos, sin, live, rpu)
    si_p = qs.StepInputs(shape(users, rowmap=prm, pad_to=pad), 0, cos, sin, live, rpu)
    lp = [10, 11, 2050, 3000]
    hs, hp = LaneTables(si_s, SUPPORTED, ks=ks)(lp), LaneTables(si_p, SUPPORTED, ks=ks)(lp)
    for h, rm in ((hs, srm), (hp, prm)):
        kv, fv = split_rows(h["keep_bits"]), split_rows(h["fill"])
        assert (classify(rm, fv[(fv != SENT) & (kv == 0)])[0] != PARK).all()
    ks_s, ks_p = split_rows(hs["fill"]), split_rows(hp["fill"])
    kk = split_rows(hs["keep_bits"])
    assert ((ks_s == SENT) == (ks_p == SENT)).all() and (kk == split_rows(hp["keep_bits"])).all()
    m = (ks_s != SENT) & (kk == 0)
    assert all((a == b).all() for a, b in zip(classify(srm, ks_s[m]), classify(prm, ks_p[m])))
    # the python reference path (host_lanes -> split_tables with the map's zero row) agrees with the vectorised one
    ref = qs.QsaChipStock.ksplit_host(type("C", (), {"ks": ks, "row0": 0, "s": si_p.s})(), si_p.host_lanes(lp))
    assert torch.equal(ref["fill"][0].to(torch.int64), hp["fill"][0].to(torch.int64))
    assert (
        ksp.split_offsets(CTX, [0, 0, 1, 1], ks, rm=prm) == torch.arange(4).repeat(ks.body_cols // 4)
    ).all()  # base 0
    assert (ksp.split_offsets(CTX, [0, 0, 1, 1], ks)[ks.k * 2] == CTX + torch.arange(4).repeat(ks.body_cols // 4)).all()


@pytest.mark.parametrize("seed", [None, 2, 9])
def test_selection_through_the_block_map_is_the_static_selection(seed):
    """ids -> physical blocks (the per-layer gather) with base 0  ==  static ids with base ``user * ctx``: the same logical KV rows are selected for every lane, masked / tail columns untouched."""
    users, live, rpu = 4, 4, 2
    cos, sin = rope()
    pool = paged_pool(users, seed=seed)
    srm, prm = StaticRows(CTX), PagedRows(pool, CTX)
    s_s, s_p = shape(users, rowmap=srm), shape(users, rowmap=prm)
    si_s, si_p = qs.StepInputs(s_s, 0, cos, sin, live, rpu), qs.StepInputs(s_p, 0, cos, sin, live, rpu)
    off_s, off_p = qs.block_offsets_host(s_s, 0, rpu), qs.block_offsets_host(s_p, 0, rpu)
    rng = np.random.default_rng(seed or 0)
    width = s_p.block_rows  # the index row width of the top-k ids
    for lp in ([5, 6, 900, 901, 2050, 2051, 4000, 4001], [1030] * 8):
        hs, hp = si_s.host_lanes(lp), si_p.host_lanes(lp)
        ids = np.zeros((32, 512), dtype=np.int64)
        for r, p in enumerate(lp):
            cb = (p + 1) // 4
            ids[r, : min(cb, 512)] = rng.permutation(cb)[: min(cb, 512)]
            ids[r, min(cb, 512) :] = rng.integers(
                0, width, 512 - min(cb, 512)
            )  # masked columns: any id, even in the window tile
        users_of_row = [r // rpu if r < live * rpu else -1 for r in range(32)]
        pid = prm.remap_ids(ids, users_of_row, width)

        def select(i, off, h):
            keep, fill = split_rows(h["keep_bits"]).reshape(32, -1), split_rows(h["fill"]).reshape(32, -1)
            exp = (i << 2).repeat(4, axis=1) + off.numpy()
            tmpl = np.concatenate([exp, np.full((32, keep.shape[1] - 2048), SENT)], axis=1)
            return (tmpl & keep) | fill

        sel_s, sel_p = select(ids, off_s, hs), select(pid, off_p, hp)
        rows = slice(0, live * rpu)
        assert ((sel_s[rows] == SENT) == (sel_p[rows] == SENT)).all()
        m = sel_s[rows] != SENT
        a, b = classify(srm, sel_s[rows][m]), classify(prm, sel_p[rows][m])
        assert all((x == y).all() for x, y in zip(a, b)) and (b[0] == KV).all() | (b[0] == ZER).all()


def test_dead_and_parked_lanes_write_distinct_scratch_rows_and_never_the_zero_row():
    users, live, rpu = 8, 3, 2
    cos, sin = rope()
    pool = paged_pool(users, tokens=1000, seed=4)
    prm = PagedRows(pool, CTX)
    si = qs.StepInputs(shape(users, rowmap=prm), 0, cos, sin, live, rpu)
    lp = [10, 11, 500, 501, 999, 998]
    rows = {
        n: split_rows(h)
        for n, h in (
            ("host_lanes", si.host_lanes(lp)["mt_row"]),
            ("draft1", si.host_lanes_draft(lp, 1)["mt_row"]),
            ("draft2", si.host_lanes_draft(lp, 2)["mt_row"]),
        )
    }
    pool_lanes = users * rpu
    for name, mt in rows.items():
        mt = mt[:pool_lanes]
        k, lane, off = classify(prm, mt)
        assert (k != ZER).all(), name  # nothing writes the zero page
        dead = np.arange(pool_lanes) >= live * rpu
        if name == "host_lanes":
            assert (k[dead] == PARK).all() and len(
                set(mt[dead].tolist())
            ) == dead.sum() // rpu  # one distinct scratch row per dead user (its rows share it)
            assert (k[~dead] == KV).all()
        else:
            assert (k[~dead] == DRAFT).all() and (lane[~dead] == np.arange(pool_lanes)[~dead] // rpu).all()
        assert len(set(mt[~dead].tolist())) == (~dead).sum()  # no two live lanes write one row
    # the draft rows of the two passes of one lane differ, of two lanes never coincide
    d1, d2 = rows["draft1"][: live * rpu], rows["draft2"][: live * rpu]
    assert len(set(d1.tolist()) | set(d2.tolist())) == 2 * live * rpu
    # dead selection rows point at the zero row: ZERO page, last row, never in a live write set
    fill = split_rows(si.host_lanes(lp)["fill"]).reshape(32, -1)
    assert (fill[live * rpu :, 0] == prm.zero).all() and prm.zero // PAGE == ZERO and prm.zero % PAGE == PAGE - 1
    assert not np.isin(prm.zero, np.concatenate(list(rows.values()))).any()


def test_a_released_lane_parks_and_pages_are_never_shared_between_lanes():
    users = 4
    pool = paged_pool(users, tokens=900, seed=8)
    prm = PagedRows(pool, CTX)
    cos, sin = rope()
    si = qs.StepInputs(shape(users, rowmap=prm), 0, cos, sin, 4, 1)
    owned = [set(pool.table[u, : pool.mapped[u]].tolist()) for u in range(users)]
    assert all(not (owned[a] & owned[b]) for a in range(users) for b in range(a)) and all(
        min(o) >= reserved_pages(users) for o in owned
    )  # reserved pages (park, zero, draft) are never handed out
    pool.release(2)
    si2 = qs.StepInputs(shape(users, rowmap=prm), 0, cos, sin, 2, 1)  # lanes 2, 3 dead now
    mt = split_rows(si2.host_lanes([5, 6])["mt_row"])[:users]
    assert classify(prm, mt)[0].tolist() == [KV, KV, PARK, PARK] and len(set(mt.tolist())) == users


@pytest.mark.parametrize("k", [None, 2])
def test_load_history_and_dummy_row_paged_equal_static(monkeypatch, k):
    """``QsaChipStock.load_history`` into a paged flat pool == into the static slab (every user's rows, the ones column of the K-split pool, the all-zero dummy row)."""
    cap = {}
    monkeypatch.setattr(ttnn, "from_torch", lambda t, **kw: t)
    monkeypatch.setattr(
        ttnn, "copy_host_to_device_tensor", lambda h, dst: cap.__setitem__("kv" if h.shape[-1] != 128 else "idx", h)
    )
    users, hist, hd = 3, 300, 256
    g = torch.Generator().manual_seed(5)
    keys = torch.randn(users, 1, hist, hd, generator=g).bfloat16()
    vals = torch.randn(users, 1, hist, hd, generator=g).bfloat16()
    raw = torch.randn(users, hist // 4, 128, generator=g).bfloat16()
    out = {}
    for name, rm in (("static", StaticRows(CTX)), ("paged", PagedRows(paged_pool(users, seed=7, tokens=hist), CTX))):
        c = object.__new__(qs.QsaChipStock)
        c.s, c.ks = shape(users, rowmap=rm), (ksp.KSplit(lanes=users, k=k) if k else None)
        c.layout = KvLayout("bf16", bool(k))  # P2: the chain's pool geometry
        c.kv_cols, c.kv, c.idx = c.layout.row_cols, None, None
        c.load_history(keys, vals, raw)
        out[name] = cap["kv"].clone()
    st, pg = out["static"], out["paged"]
    rm = PagedRows(paged_pool(users, seed=7, tokens=hist), CTX)
    for u in range(users):
        assert torch.equal(pg[0, 0, torch.from_numpy(rm.rows(u, np.arange(hist)))], st[0, u, :hist])
    if k:  # the ones columns are 1 on every row except the dummy row, which is all zero
        ones = pg.reshape(-1, pg.shape[-1])[:, hd : ksp.K_COL]
        z = rm.zero
        assert (
            (ones[z] == 0).all()
            and (ones[np.arange(len(ones)) != z] == 1).all()
            and not pg.reshape(-1, pg.shape[-1])[z].any()
        )
    else:
        assert not pg.reshape(-1, pg.shape[-1])[rm.zero].any()
