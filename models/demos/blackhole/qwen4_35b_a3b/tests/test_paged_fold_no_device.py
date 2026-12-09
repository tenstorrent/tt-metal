# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, P5 fold (D-480 agent D): the host side of the selection kernels' page-table lookup (``QSA_PT`` in selection_row_pipe.cpp / selection_row_ks.cpp).

* ``fold_map`` (the host reference of the kernel math) equals P1's gather form (``PagedRows.remap_ids``) for every id of the index row, including the never-written window tile and dead rows;
* the clamp contract (an id past the table reads the LAST entry; SENT = 0xFFFFFFFF never leaves the table) and the table geometry per tier (``fold_pages``);
* the device table's host image (``BlockMapTable.host_table`` with ``fold``): int32 page rows, the scratch page everywhere a pool lane does not own a row, the fp32 block map untouched with the fold off;
* the wiring: the env rules, the chain refuses a selection that cannot map ids (composed select_row, base selection_row.cpp), ``_remap_ids`` is a no-op for the fold, ``_wire_paged`` refuses an unfused chain and passes ``fold``;
* the kernel wrappers' argument checks (page table dtype / layout / width / DRAM / pages > 0 / covers the index row) and the PINNED program shape of the fold (circular-buffer bytes, runtime-argument positions, defines: the numbers the kernels index, cross-read from the kernel sources; audit F2 / F4);
* the option-time refusal of QWEN4_PAGED_FOLD=1 without QWEN4_PAGED_KV=1 (audit F3)."""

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
        c.s = NS(block_rows=WIDTH)
        assert c._selection_row(fake, "ids", I) == "sparse"
        kind, kw = calls[-1]
        assert kind == ("ks" if ks else "row") and kw["page_table"] == ("PT" if fold else None)
        assert kw["block_rows"] == WIDTH  # the wrapper checks the table covers the index row (audit F4)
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


def table_stub(ttnn, pages=128, rows=32, dtype=None, layout=None, buffer_type=None, memory_layout=None):
    return NS(
        shape=(1, 1, rows, pages),
        dtype=dtype or ttnn.uint32,
        layout=layout or ttnn.ROW_MAJOR_LAYOUT,
        memory_config=lambda: NS(
            buffer_type=buffer_type or ttnn.BufferType.DRAM,
            memory_layout=memory_layout or ttnn.TensorMemoryLayout.INTERLEAVED,
        ),
        buffer_address=lambda: 0x4000,
    )


def test_wrappers_check_the_page_table_and_the_base_kernel_has_no_fold(expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

    ttnn = qsa_q4.qb.ttnn
    ok = table_stub(ttnn)
    assert qsa_q4._check_page_table(ttnn, ok, 32, WIDTH) == 128
    assert qsa_q4._check_page_table(ttnn, ok, 32, 128 * 32) == 128  # exactly covers the row
    for bad, why, rows, width in (
        (table_stub(ttnn, pages=120), "multiple of 16", 32, WIDTH),  # a 64 B group would cross the row end
        (table_stub(ttnn, pages=0), "multiple of 16", 32, WIDTH),  # audit F4: pages == 0 underflows pt_pages - 1
        (table_stub(ttnn, rows=16), "page table must be", 32, WIDTH),
        (
            table_stub(ttnn, dtype=ttnn.float32),
            "page table must be",
            32,
            WIDTH,
        ),  # the fp32 block map is not the page table
        (table_stub(ttnn, layout=ttnn.TILE_LAYOUT), "page table must be", 32, WIDTH),
        (
            ok,
            "fewer than the index row",
            32,
            128 * 32 + 1,
        ),  # audit F4: a narrower table would clamp VALID ids to its last entry
        (ok, "fewer than the index row", 32, None),  # block_rows is required with a table
        (
            table_stub(ttnn, buffer_type=ttnn.BufferType.L1),
            "INTERLEAVED DRAM",
            32,
            WIDTH,
        ),  # the 64 B alignment argument is DRAM
        (table_stub(ttnn, memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED), "INTERLEAVED DRAM", 32, WIDTH),
    ):
        with expect_error(ValueError, why):
            qsa_q4._check_page_table(ttnn, bad, rows, width)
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


class Recorder:
    """The wrappers with the program plumbing replaced by recorders: what the kernels will be built with (CB bytes, runtime args, defines)."""

    def __init__(self, monkeypatch):
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

        self.q4, self.cbs, self.kernels = qsa_q4, [], []
        self.ttnn = qsa_q4.qb.ttnn
        self.mesh = NS(compute_with_storage_grid_size=lambda: NS(x=13, y=10))
        monkeypatch.setattr(fp, "allocate", lambda *a, **kw: NS(buffer_address=lambda: 0x9000))
        monkeypatch.setattr(fp, "accessor_args", lambda t: [])
        monkeypatch.setattr(
            fp, "cb_descriptor", lambda i, dt, page_bytes, pages, cores: self.cbs.append(page_bytes * pages) or "cb"
        )
        monkeypatch.setattr(fp, "program_descriptor", lambda kernels, cbs=(), semaphores=(): "pd")
        monkeypatch.setattr(fp, "run_program", lambda io, pd, **kw: NS(io=io))
        for name in ("reader_kernel", "writer_kernel"):
            monkeypatch.setattr(
                fp,
                name,
                lambda src, cores, cta, rta, defines=(), named=(), _n=name: self.kernels.append(
                    (_n, src, list(defines), rta)
                )
                or "k",
            )

    def t(self, shape, address):
        ttnn = self.ttnn
        return NS(
            shape=shape,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=lambda: self.mesh,
            buffer_address=lambda: address,
        )

    def rt(self):  # runtime args of the first core of each of the two kernels
        return [k[3][0][1] for k in self.kernels]


def kernel_text(name):
    from pathlib import Path

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

    return (Path(qsa_q4.__file__).parent / "kernels" / name).read_text()


def run_pipe(rec, fold):
    t, ttnn = rec.t, rec.ttnn
    pt = table_stub(ttnn) if fold else None
    rec.q4.selection_row(
        t((1, 1, 32, 512), 0x1000),
        t((1, 1, 1, 32), 0x1100),
        t((1, 1, 1, 2048), 0x1200),
        t((1, 1, 32, 2080), 0x1300),
        t((1, 1, 32, 2080), 0x1400),
        live=(0, 16),
        pipelined=True,
        page_table=pt,
        block_rows=WIDTH,
    )
    return pt


def test_pipe_wrapper_pins_the_cb_the_args_and_the_defines_the_fold_kernel_indexes(monkeypatch):
    import re

    # audit F2: the fold kernel's L1 layout assumes half_bytes 24576 per RISC half = a CB of 2 x 24576 (the default 2 x 16384); recomputing the number in the test is not a pin, the wrapper's value is
    for fold, cb, n_args in ((True, 49152, 17), (False, 32768, 15)):
        rec = Recorder(monkeypatch)
        pt = run_pipe(rec, fold)
        assert rec.cbs == [cb]
        assert [k[0] for k in rec.kernels] == ["reader_kernel", "writer_kernel"]
        assert all(
            k[1].endswith("selection_row_pipe.cpp") and k[2] == ([("QSA_PT", "1")] if fold else []) for k in rec.kernels
        )
        for a in rec.rt():
            assert (
                len(a) == n_args and a[6] == 32 and a[11:13] == [0, 16] and a[14] == 32
            )  # rows, live range, sentinel columns
            if fold:
                assert a[15] == pt.buffer_address() == 0x4000 and a[16] == 128  # the kernel's get_arg_val(15) / (16)
        assert [a[13] for a in rec.rt()] == [0, 1]  # half
    src = kernel_text("selection_row_pipe.cpp")
    assert (
        re.search(r"#ifdef QSA_PT\s*\n\s*constexpr uint32_t half_bytes = (\d+);", src).group(1) == "24576"
        and 2 * 24576 == 49152
    )
    assert (
        "get_arg_val<uint32_t>(15)" in src
        and "get_arg_val<uint32_t>(16)" in src
        and "get_arg_val<uint32_t>(17)" not in src
    )
    assert (
        "constexpr uint32_t pt_off = 13056" in src and 13056 + (3 * 32 + 31) * 64 + 64 <= 24576
    )  # the last pt slot ends inside the half


def test_ks_wrapper_pins_the_region_the_cb_and_the_args_for_every_valid_k(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp

    for k in (2, 4, 8, 16, 32):
        lanes = min(4, 64 // k)
        ks = ksp.KSplit(k, lanes)
        width = 2048 // k + 64
        assert ks.cols == width
        for fold in (True, False):
            rec = Recorder(monkeypatch)
            t, ttnn = rec.t, rec.ttnn
            pt = table_stub(ttnn) if fold else None
            rec.q4.selection_row_ks(
                t((1, 1, 32, 512), 0x1000),
                t((1, 1, ks.rows, ks.body_cols), 0x1100),
                t((1, 1, ks.rows, ks.cols), 0x1200),
                t((1, 1, ks.rows, ks.cols), 0x1300),
                row0=4,
                ks=ks,
                page_table=pt,
                block_rows=WIDTH,
            )
            want_region = (
                -(-(1024 + 8 * width + (8 * width if fold else 0)) // 64) * 64
            )  # ids 1024 | 4 x width / 2 words | (fold) width / 8 slots x 64 B
            assert rec.cbs == [2 * want_region]  # one region per RISC half
            assert all(
                k_[1].endswith("selection_row_ks.cpp") and k_[2] == ([("QSA_PT", "1")] if fold else [])
                for k_ in rec.kernels
            )
            for a in rec.rt():
                assert a[12] == want_region and a[10] == width and len(a) == (15 if fold else 13)
                if fold:
                    assert a[13] == 0x4000 and a[14] == 128  # get_arg_val(13) / (14)
            assert (
                want_region <= 1024 + 16 * width
            )  # the fold region stays inside the bound the plan quotes (36 KB per core at k = 2)
    src = kernel_text("selection_row_ks.cpp")
    assert (
        "get_arg_val<uint32_t>(13)" in src
        and "get_arg_val<uint32_t>(14)" in src
        and "get_arg_val<uint32_t>(15)" not in src
    )
    assert (
        "ids_region + 4 * half_cols * 4" in src
    )  # the pt slots start after ids | offsets | keep | fill | out (the region's arithmetic above)
    fp32_row = {
        t: w * 4 for t, w in TIERS.items()
    }  # the gather form's table row, mirrored per core: 1 MB at 1M against the fold's 32 KB
    assert fp32_row[16000] == 16256 and fp32_row[1048576] == 1048832


def test_fold_env_without_the_paged_pool_refuses_at_option_time(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M

    monkeypatch.delenv(pk.ENV, raising=False)
    monkeypatch.setenv(pk.FOLD_ENV, "1")
    with expect_error(
        ValueError, "needs QWEN4_PAGED_KV=1"
    ):  # audit F3: not a silently inert flag serving the static slab
        M.ModelOptions()
    monkeypatch.setenv(pk.ENV, "0")
    with expect_error(ValueError, "needs QWEN4_PAGED_KV=1"):
        M.ModelOptions()
    monkeypatch.delenv(pk.FOLD_ENV)
    assert M.ModelOptions().paged is None  # both off: the default options
