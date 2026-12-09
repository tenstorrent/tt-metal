# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, P5 fold (D-480 agent D): the host side of the selection kernels' page-table lookup (``QSA_PT`` in selection_row_pipe.cpp / selection_row_ks.cpp).

* ``fold_map`` (the host reference of the kernel math) equals P1's gather form (``PagedRows.remap_ids``) for every id of the index row, including the never-written window tile and dead rows;
* the clamp contract (an id past the table reads the LAST entry; SENT = 0xFFFFFFFF never leaves the table) and the table geometry per tier (``fold_pages``);
* the device table's host image (``BlockMapTable.host_table`` with ``fold``): int32 page rows, the scratch page everywhere a pool lane does not own a row, the fp32 block map untouched with the fold off;
* the wiring: the env rules, the chain refuses a selection that cannot map ids (composed select_row, base selection_row.cpp), ``_remap_ids`` is a no-op for the fold, ``_wire_paged`` refuses an unfused chain and passes ``fold``;
* the kernel wrappers' argument checks (page table dtype / layout / width) and the byte arithmetic of the fold (L1 per core, DRAM per call) that the plan quotes."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2 as mv
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import (
    BLOCKS,
    PairPool,
    fold_map,
    fold_pages,
    reserved_pages,
)

CTX, LANES, RPU, ROW0 = 4224, 4, 2, 0
WIDTH = CTX // 4 + 32  # QsaShape.block_rows
SENT = 0xFFFFFFFF
TIERS = {
    16000: 4064,
    32768: 8256,
    131072: 32832,
    262144: 65600,
    524288: 131136,
    1048576: 262208,
}  # (tier + 128) // 4 + 32


def pool(seed=1, tokens=(4000, 900, 130, 0)):
    p = PairPool(reserved_pages(LANES) + LANES * (CTX // 128) + 6, LANES, CTX // 128, reserved_pages(LANES))
    np.random.default_rng(seed).shuffle(p.free)
    for lane, n in enumerate(tokens):
        p.reserve(lane, n)
    return p


def test_fold_pages_per_tier_is_one_entry_per_page_padded_to_64_bytes():
    got = {t: fold_pages(w) for t, w in TIERS.items()}
    assert got == {16000: 128, 32768: 272, 131072: 1040, 262144: 2064, 524288: 4112, 1048576: 8208}
    for t, w in TIERS.items():
        assert w == (t + 128) // 4 + 32  # QsaShape.block_rows
        assert fold_pages(w) % 16 == 0 and fold_pages(w) * BLOCKS >= w > (fold_pages(w) - 16) * BLOCKS - BLOCKS * 16
    # the table row is 32 KB at 1M against the 1 MB fp32 block map row P1 mirrors per core
    assert fold_pages(TIERS[1048576]) * 4 == 32832 and TIERS[1048576] * 4 == 1048832


def test_fold_map_equals_the_gather_form_for_every_id_of_the_row_dead_rows_and_the_window_tile():
    p = pool()
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows

    rm, pages = PagedRows(p, CTX), fold_pages(WIDTH)
    users = [r // RPU if r < LANES * RPU else -1 for r in range(32)]
    table = np.zeros((32, pages), dtype=np.int64)  # the scratch page everywhere a pool lane does not own the row
    for r, u in enumerate(users):
        if u >= 0:
            table[r] = p.page_row(u, pages)
    ids = np.tile(np.arange(WIDTH), (32, 1))  # every id of the row incl. [CTX // 4, WIDTH) = the window tile
    assert (fold_map(table, ids) == rm.remap_ids(ids, users, WIDTH)).all()
    assert fold_map(table, ids).max() < (p.n_pages) * BLOCKS  # a physical block of the pool


def test_fold_map_clamp_contract_an_id_past_the_table_reads_the_last_entry_and_sent_is_safe():
    t = np.array([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]], dtype=np.int64)
    ids = np.array([[0, 31, 32, 16 * 32 - 1, 16 * 32, 16 * 32 + 5, SENT, 0x80000000]])
    want = np.array([[10 * 32, 10 * 32 + 31, 11 * 32, 25 * 32 + 31, 25 * 32, 25 * 32 + 5, 25 * 32 + 31, 25 * 32]])
    assert (
        fold_map(t, ids) == want
    ).all()  # the clamp is "last entry", the low 5 bits (the block in the page) are always the id's
    neg = np.array(
        [[-1, -32, -33]], dtype=np.int32
    )  # uint32 ids read through an int32 view: 0xFFFFFFFF / 0xFFFFFFE0 / 0xFFFFFFDF all clamp to the last entry
    assert (fold_map(t, neg) == np.array([[25 * 32 + 31, 25 * 32, 25 * 32 + 31]])).all()
    with pytest.raises(ValueError, match="page row width"):  # allow-pytest.raises: match= on a wrapper message
        pool().page_row(0, 10)  # a table narrower than the lane's logical pages
    r = pool().page_row(0, 128)
    assert (
        r.shape == (128,) and (r[33:] == 0).all() and (r[:32] >= reserved_pages(LANES)).all()
    )  # 4000 tokens = 32 pages; the rest is the scratch page


def bare_table(paged, pairs=(0, 1), fold=True):
    bm = object.__new__(pk.BlockMapTable)
    bm.paged, bm.row0, bm.rpu, bm.width, bm.pairs, bm.fold = paged, ROW0, RPU, WIDTH, list(pairs), fold
    return bm


def test_host_table_of_the_fold_is_the_page_row_image_and_the_default_is_untouched():
    paged = pk.PagedKV(h=2, pool_users=LANES, ctx=CTX, shuffle_seeds=(3, 4))
    for lane in range(2):
        paged.reserve(lane, 1000 + 700 * lane)
        paged.reserve(2 + lane, 900 + 500 * lane)
    pages = fold_pages(WIDTH)
    t0, t1 = bare_table(paged).host_tables()
    assert (
        t0.shape == (1, 1, 32, pages) and str(t0.dtype) == "torch.int32" and not (t0 == t1).all()
    )  # the pairs hold different pages
    for pair, t in enumerate((t0, t1)):
        pl = paged.pools[pair]
        for k in range(LANES * RPU):
            assert (t[0, 0, ROW0 + k].numpy() == pl.page_row(k // RPU, pages)).all()
        assert not t[0, 0, LANES * RPU :].any()  # rows outside the pool: the scratch page
    d0, _ = bare_table(paged, fold=False).host_tables()  # the gather form: fp32 block map, as in P1
    assert str(d0.dtype) == "torch.float32" and d0.shape == (1, 1, 32, WIDTH)
    assert bare_table(paged).dtype is pk.ttnn.uint32 and bare_table(paged, fold=False).dtype is pk.ttnn.float32


def test_env_rules_fold_needs_the_paged_pool(monkeypatch, expect_error):
    monkeypatch.delenv(pk.FOLD_ENV, raising=False)
    monkeypatch.setenv(pk.ENV, "1")
    assert pk.fold_enabled() is False  # default off
    monkeypatch.setenv(pk.FOLD_ENV, "1")
    assert pk.fold_enabled() is True
    monkeypatch.setenv(pk.ENV, "0")
    with expect_error(ValueError, "needs QWEN4_PAGED_KV=1"):
        pk.fold_enabled()


def chain_with(fold, paged=True):
    c = object.__new__(qs.QsaChipStock)
    c.s = NS(rm=NS(paged=paged))
    c._paged = NS(fold=fold, table="PT", remap=lambda ids: pytest.fail("the fold has no remap op")) if paged else None
    c.t = {"ids": object()}
    return c


def test_fold_chain_keeps_the_ids_logical_and_refuses_the_selections_that_cannot_map_them(expect_error):
    c = chain_with(True)
    ids = c.t["ids"]
    c._remap_ids(fold_ok=True)  # the fused selection maps them: nothing to do here
    assert c.t["ids"] is ids
    with expect_error(RuntimeError, "cannot map ids through the page table"):
        c._remap_ids()  # the composed select_row (stock op chain) would add a block base to LOGICAL ids
    with expect_error(RuntimeError, "paged fold"):
        pk.BlockMapTable.remap(bare_table(pk.PagedKV(h=2, pool_users=LANES, ctx=CTX)), ids)


def test_the_fused_selection_hands_the_page_table_to_the_kernel_only_under_the_fold():
    calls = []
    fake = NS(
        selection_row=lambda *a, **kw: calls.append(("row", kw)) or "sparse",
        selection_row_ks=lambda *a, **kw: calls.append(("ks", kw)) or "sparse",
    )
    I = {"keep_bits": "keep", "fill": "fill"}
    for fold, ks in ((True, None), (True, NS(k=8)), (False, None), (False, NS(k=8))):
        c = object.__new__(qs.QsaChipStock)
        c._paged, c.ks, c.ks_offsets, c.row0, c.nl, c.sentinel_pad1, c.block_offsets, c.sel_pipe = (
            NS(fold=fold, table="PT"), ks, "offs", 0, 4, "sent", "boffs", True,
        )  # fmt: skip
        assert c._selection_row(fake, "ids", I) == "sparse"
        kind, kw = calls[-1]
        assert kind == ("ks" if ks else "row") and kw["page_table"] == ("PT" if fold else None)
    c._paged = None  # the static slab: no table at all
    c._selection_row(fake, "ids", I)
    assert calls[-1][1]["page_table"] is None and len(calls) == 5


def test_wire_paged_passes_fold_and_refuses_an_unfused_chain(monkeypatch, expect_error):
    pg = pk.PagedKV(h=2, pool_users=LANES, ctx=CTX)
    made = []

    class Table:  # records the construction (the device allocation is the mock / sim test's job)
        def __init__(self, *a, **kw):
            made.append(kw)
            pg.table = self

    monkeypatch.setattr(mv, "BlockMapTable", Table)

    def model(sel_pipe, ks):
        qsa = NS(
            kind="qsa",
            row0=ROW0,
            rpu=RPU,
            shape=NS(block_rows=WIDTH),
            paged=pg,
            chain=NS(paged=None, sel_pipe=sel_pipe, ks=ks, freeze_paged=lambda: None),
        )
        m = object.__new__(mv.MtpV2Model)
        m.paged, m.layers, m.draft, m.pairs, m.h, m.mesh = (
            pg,
            [NS(kind="qsa", mix=qsa)],
            NS(layer=NS(kind="gdn")),
            (0, 0, 1, 1),
            2,
            "mesh",
        )
        m.v2 = NS(pd="pd")
        return m

    monkeypatch.setenv(pk.ENV, "1")
    monkeypatch.setenv(pk.FOLD_ENV, "1")
    with expect_error(ValueError, "needs the fused selection"):
        model(False, None)._wire_paged()
    assert not made
    model(True, None)._wire_paged()
    model(False, NS(k=8))._wire_paged()
    assert [k["fold"] for k in made] == [True, True]
    monkeypatch.setenv(pk.FOLD_ENV, "0")
    model(False, None)._wire_paged()  # the gather form never looked at the selection kernel
    assert made[-1]["fold"] is False


def test_wrappers_check_the_page_table_and_the_base_kernel_has_no_fold(expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

    ttnn = qsa_q4.qb.ttnn
    ok = NS(shape=(1, 1, 32, 128), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    assert qsa_q4._check_page_table(ttnn, ok, 32) == 128
    for bad, why in (
        (
            NS(shape=(1, 1, 32, 120), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "multiple of 16",
        ),  # a 64 B group would cross the row end
        (NS(shape=(1, 1, 16, 128), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), "page table must be"),
        (
            NS(shape=(1, 1, 32, 128), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "page table must be",
        ),  # the fp32 block map is not the page table
        (NS(shape=(1, 1, 32, 128), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT), "page table must be"),
    ):
        with expect_error(ValueError, why):
            qsa_q4._check_page_table(ttnn, bad, 32)
    ids = NS(shape=(1, 1, 32, 512), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=lambda: None)
    sentinel = NS(shape=(1, 1, 1, 32), dtype=ttnn.uint32)
    with expect_error(ValueError, "selection_row_pipe.cpp only"):
        qsa_q4.selection_row(
            ids,
            sentinel,
            NS(shape=(1, 1, 1, 2048)),
            NS(shape=(1, 1, 32, 2080)),
            NS(shape=(1, 1, 32, 2080)),
            page_table=ok,
        )


def test_fold_byte_arithmetic_l1_per_core_and_dram_per_call_stay_flat_in_the_tier():
    # selection_row_pipe: CB 49152 B (2 halves x 24576) against 32768 B; selection_row_ks: region = 1024 + 16 x width per half (2 halves)
    for k, lanes in ((8, 4), (16, 2), (2, 4), (32, 1)):
        width = 2048 // k + 64
        region = -(-(1024 + 8 * width + 8 * width) // 64) * 64
        assert 2 * region <= 2 * (1024 + 16 * 1088 + 64)  # k = 2 (width 1088) is the widest: 36 KB per core
    reads_pipe = 4 * 32 * 64  # per half-core: <= 4 rows x 32 ids x 64 B = 8 KB, whatever the tier
    assert reads_pipe == 8192
    fp32_row = {t: w * 4 for t, w in TIERS.items()}  # the gather form's table row, mirrored per core
    assert fp32_row[16000] == 16256 and fp32_row[1048576] == 1048832
