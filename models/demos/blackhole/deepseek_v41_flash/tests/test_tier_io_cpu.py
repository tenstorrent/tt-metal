# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of tt/tier_io.py (PoneTierIO, lane T4 of 0.30.1): the layout maths against the repo's own row maps (``PageLayout``, ``KeyBlockGeom``), and the whole class on a numpy mesh
(every chip of a 4 x 8 mesh its own bytes; gather / raw copy / upload / download as the kernels define them) with the production sizes (829,440 B a block, 2.5 MiB a halo record).

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/deepseek_v41_flash/tests/test_tier_io_cpu.py -q -p no:cacheprovider --confcutdir=models/demos/blackhole/deepseek_v41_flash/tests
"""
import types

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA
from models.demos.blackhole.deepseek_v41_flash.tt import tier_io as TIO
from models.demos.blackhole.deepseek_v41_flash.tt import tier_store as TS

ROWS, COLS = 4, 8
NPAGES = 24  # pool pages
PAGE_ROWS = 320
K = 6  # key slots
KH = 5  # halo slots
OWNERS = {2: 4, 8: 4, 14: 4, 20: 8}  # pages per key slot (ratio 2: 1 tile row = 4 tiles; ratio 1: 2 tile rows)
SKIP = TIO.SKIP


class T:
    """a mesh tensor: one numpy array per chip"""

    def __init__(self, shape, width, dtype=np.uint8):
        self.shape = shape
        self.arr = {
            (r, c): np.zeros((int(np.prod(shape[:-1])), width), dtype=dtype) for r in range(ROWS) for c in range(COLS)
        }


class FakeOps:
    """the TtnnOps contract on numpy"""

    def __init__(self):
        self.rows, self.cols = ROWS, COLS
        self.calls = []

    def stage(self, rows, width):
        return T([1, 1, rows, width], width)

    def ids(self, nt):
        t = T([ROWS, 1, nt], nt, np.uint32)
        for a in t.arr.values():
            a[:] = SKIP
        return t

    def set_ids(self, dev_ids, row, vals):
        for (r, c), a in dev_ids.arr.items():
            a[:] = SKIP
            if r == row:
                a[0, : len(vals)] = vals
        return object()

    def gather(self, pool, ids, out, n, c0, row_b):
        assert pool.arr[(0, 0)].shape[1] == row_b == out.shape[-1]
        assert c0 % 16 == 0 and c0 + n <= ids.shape[-1]
        self.calls.append(("gather", n, c0))
        for k, a in pool.arr.items():
            i_ = ids.arr[k][0]
            for i in range(n):
                if i_[c0 + i] != SKIP:
                    out.arr[k][c0 + i] = a[i_[c0 + i]]

    def copy(self, dst, src, ids, n, c0, dst_page_b=None, row_b=None):
        self.calls.append(("copy", n, c0))
        assert dst.arr[(0, 0)].shape[1] == src.shape[-1]
        for k, a in dst.arr.items():
            i_ = ids.arr[k][0]
            for i in range(n):
                if i_[c0 + i] != SKIP:
                    a[i_[c0 + i]] = src.arr[k][c0 + i]

    def download(self, stage, row, col, nrows=None):
        a = stage.arr[(row, col)].copy()
        return a if nrows is None else a[:nrows]

    def upload(self, stage, arr, shard_cols=False):
        w = stage.shape[-1]
        a = np.ascontiguousarray(arr).reshape(-1, w)
        for (r, c), x in stage.arr.items():
            if shard_cols:
                n = x.shape[0]
                x[:] = a[c * n : (c + 1) * n]
            else:
                assert a.shape == x.shape, (a.shape, x.shape)
                x[:] = a
        return object()

    def sync(self):
        pass


def make_apc(seed=0):
    rng = np.random.default_rng(seed)
    ops = FakeOps()
    pool = T([1, 1, NPAGES * PAGE_ROWS, 512], 512)
    ks = types.SimpleNamespace(geom={L: types.SimpleNamespace(NP=n) for L, n in OWNERS.items()}, store={})
    for L, n in OWNERS.items():
        ks.store[L] = T([K * n, 1], TIO.BFP8_TILE)  # K slots x NP tile pages of 1088 B (a page = one numpy row)
    hs = types.SimpleNamespace(layers={"A": tuple(range(20)), "B": tuple(range(20, 40))}, store={})
    for p in "AB":
        hs.store[p] = T([KH * 20, 1, 128, 512], TIO.HALO_ROW_B)
    for t in [pool] + list(ks.store.values()) + list(hs.store.values()):
        for r in range(ROWS):
            base = rng.integers(0, 256, t.arr[(r, 0)].shape, dtype=np.uint8)
            for c in range(COLS):
                shared = t is pool or any(
                    t is h for h in hs.store.values()
                )  # (pool and halos: replicated over the 8 chips of a row; keys: column-sharded)
                t.arr[(r, c)][:] = base if shared else rng.integers(0, 256, base.shape, dtype=np.uint8)
    model = types.SimpleNamespace(md=None, rows=ROWS, cols=COLS, pool=types.SimpleNamespace(pool=pool))
    apc = types.SimpleNamespace(model=model, ks=ks, hs=hs, log=lambda *_: None)
    io = TIO.PoneTierIO(apc, ops=ops, log=lambda *_: None)
    return io, apc, ops, pool


@pytest.fixture
def made():
    return make_apc()


def test_payload_sizes_are_the_tier_constants(made):
    io, apc, ops, pool = made
    io.build()
    assert io.lay.block_bytes == TS.BLOCK_PAYLOAD_BYTES == 829440
    assert io.lay.lat_bytes == 4 * 163840
    assert io.lay.key_bytes == 174080 and io.lay.key_col_bytes == 21760
    assert io.lay.halo_bytes == {"A": TS.HALO_PAYLOAD_BYTES, "B": TS.HALO_PAYLOAD_BYTES}
    assert io.bytes_per_chip() < 16 * 2**20  # the staging budget of DESIGN 3.4 (2 x 8 MiB)


def test_latent_rows_are_the_pool_rows_of_the_pages_in_latent_row_pairs(made):
    io, *_ = made
    io.build()
    pages = [7, 3, 19, 11]
    ids = io.lay.latent_ids(pages).astype(np.int64)
    assert len(ids) == len(set(ids)) == 1280
    # the same set of pool rows as the d2d xrow's pairs (rel7 PageLayout.phys_rows over the block's pages), every row once
    ps, _ = PA.latent_row_pairs(torch.tensor(pages), torch.tensor(pages), 512)
    assert sorted(ps.tolist()) == sorted(ids.tolist())
    # page j of the block = rows [j * 320, (j + 1) * 320) of the payload = pool rows of pages[j]
    for j, p in enumerate(pages):
        assert ids[j * 320 : (j + 1) * 320].tolist() == list(range(p * 320, (p + 1) * 320))


def test_key_geometry_matches_keyblockgeom():
    for ratio, np_ in ((2, 4), (1, 8)):
        g = PA.KeyBlockGeom(ratio, True, 32 * (512 // ratio // 8 // 32) * 4, 8)
        assert g.NP == np_ and g.block_bytes == np_ * 1088


def test_block_round_trip_every_chip_and_every_byte(made):
    io, apc, ops, pool = made
    io.build()
    rng = np.random.default_rng(1)
    locs = {}
    saved = {}
    for i, (row, pages, slot, ha, hb) in enumerate(
        [(0, (1, 2, 3, 4), 0, 0, 1), (2, (23, 5, 9, 10), 5, 4, 3), (3, (6, 7, 8, 0), 2, -1, -1)]
    ):
        locs[f"d{i}"] = AP.TierLoc(row, pages, slot, ha, hb)
    io.set_locs(locs)
    bufs = {}
    for d in locs:
        b = bytearray(829440)
        assert io.read_block(d, memoryview(b)) is True
        bufs[d] = b
    # the bytes are what the device holds: pool rows of chip 0 of the row, then every column's tile pages
    for d, l in locs.items():
        a = np.frombuffer(bufs[d], np.uint8)
        want = np.concatenate([pool.arr[(l.row, 0)][p * 320 : (p + 1) * 320].reshape(-1) for p in l.pages])
        assert np.array_equal(a[: 4 * 163840], want)
        o = 4 * 163840
        for c in range(COLS):  # [column][owner]
            for L, n in sorted(OWNERS.items()):
                seg = apc.ks.store[L].arr[(l.row, c)][l.key_slot * n : (l.key_slot + 1) * n].reshape(-1)
                assert np.array_equal(a[o : o + len(seg)], seg), (d, c, L)
                o += len(seg)
        assert o == 829440
    before = {k: v.copy() for k, v in pool.arr.items()}
    kb = {L: {k: v.copy() for k, v in t.arr.items()} for L, t in apc.ks.store.items()}
    # wipe the destination (pages, key slots), then restore into the SAME places and into NEW ones
    new = {
        "d0": AP.TierLoc(0, (10, 11, 12, 13), 3, -1, -1),
        "d1": locs["d1"],
        "d2": AP.TierLoc(3, (14, 15, 16, 17), 4, -1, -1),
    }
    for d, l in locs.items():
        for p in l.pages:
            for c in range(COLS):
                pool.arr[(l.row, c)][p * 320 : (p + 1) * 320] = 0
        for L, n in OWNERS.items():
            for c in range(COLS):
                apc.ks.store[L].arr[(l.row, c)][l.key_slot * n : (l.key_slot + 1) * n] = 0
    snap = {k: v.copy() for k, v in pool.arr.items()}
    snapk = {L: {k: v.copy() for k, v in t.arr.items()} for L, t in apc.ks.store.items()}
    io.set_locs(new)
    for d in locs:
        assert io.write_block(d, memoryview(bytes(bufs[d])), None) is True
    for d, l in new.items():
        for c in range(COLS):  # latents land on EVERY chip of the row from the one chip that was read
            for j, p in enumerate(l.pages):
                src_p = locs[d].pages[j]
                assert np.array_equal(
                    pool.arr[(l.row, c)][p * 320 : (p + 1) * 320], before[(l.row, 0)][src_p * 320 : (src_p + 1) * 320]
                )
        for L, n in OWNERS.items():
            for c in range(COLS):  # keys: each column its own bytes
                assert np.array_equal(
                    apc.ks.store[L].arr[(l.row, c)][l.key_slot * n : (l.key_slot + 1) * n],
                    kb[L][(locs[d].row, c)][locs[d].key_slot * n : (locs[d].key_slot + 1) * n],
                ), (d, L, c)
    # nothing else moved: a row never named, and every page / slot not named
    named_pages = {(l.row, p) for l in new.values() for p in l.pages}
    for (r, c), a in pool.arr.items():
        for p in range(NPAGES):
            if (r, p) not in named_pages:
                assert np.array_equal(a[p * 320 : (p + 1) * 320], snap[(r, c)][p * 320 : (p + 1) * 320]), (r, c, p)
    named_slots = {(l.row, l.key_slot) for l in new.values()}
    for L, n in OWNERS.items():
        for (r, c), a in apc.ks.store[L].arr.items():
            for s in range(K):
                if (r, s) not in named_slots:
                    assert np.array_equal(a[s * n : (s + 1) * n], snapk[L][(r, c)][s * n : (s + 1) * n])


def test_halo_round_trip_part_a_and_b(made):
    io, apc, ops, pool = made
    io.build()
    l = AP.TierLoc(1, (), -1, 2, 4)
    io.set_locs({"h": l})
    for kind, slot, part in (("a", 2, "A"), ("b", 4, "B")):
        buf = bytearray(TS.HALO_PAYLOAD_BYTES)
        assert io.read_halo(kind, "h", memoryview(buf))
        st = apc.hs.store[part]
        assert bytes(buf) == st.arr[(1, 0)][slot * 2560 : (slot + 1) * 2560].tobytes()
        saved = {k: v.copy() for k, v in st.arr.items()}
        for c in range(COLS):
            st.arr[(1, c)][slot * 2560 : (slot + 1) * 2560] = 0
        assert io.write_halo(kind, "h", memoryview(bytes(buf)), None)
        for k, v in st.arr.items():
            assert np.array_equal(v, saved[k]), (kind, k)  # restored on every chip, nothing else touched


def test_wrong_sizes_and_missing_slots_fail_without_touching_the_device(made):
    io, apc, ops, pool = made
    io.build()
    io.set_locs({"x": AP.TierLoc(0, (1, 2, 3, 4), -1, -1, -1), "y": AP.TierLoc(0, (1, 2), 0, -1, -1)})
    assert io.read_block("x", memoryview(bytearray(829440))) is False  # no key slot
    assert io.read_block("y", memoryview(bytearray(829440))) is False  # not 4 pages
    try:
        io.read_block("x", memoryview(bytearray(100)))
        raise AssertionError("a buffer of the wrong size must be refused")
    except ValueError:
        pass
    assert io.read_halo("a", "x", memoryview(bytearray(TS.HALO_PAYLOAD_BYTES))) is False  # no halo slot
    ncall = len(ops.calls)
    assert io.write_block("x", memoryview(bytes(829440)), None) is False
    assert len(ops.calls) == ncall


def test_unbuilt_io_raises_so_the_tier_counts_a_miss(made):
    io, *_ = made
    io.set_locs({"x": AP.TierLoc(0, (1, 2, 3, 4), 0, -1, -1)})
    try:
        io.read_block("x", memoryview(bytearray(829440)))
        raise AssertionError("an unbuilt IO must refuse")
    except RuntimeError:
        pass


def test_tier_store_demote_and_restore_through_the_io(made):
    """the real TierStore driving PoneTierIO: demote a block and its halo records, wipe the device bytes, restore into other pages / slots, the bytes equal"""
    io, apc, ops, pool = made
    io.build()
    cfg = TS.TierConfig(
        enabled=True, block_payload_bytes=829440, halo_payload_bytes=TS.HALO_PAYLOAD_BYTES, host_block_slots=8, host_halo_slots=4,
        host_retention_h=1.0, ssd_retention_h=2.0, ssd_delay_s=0.0, ssd_min_free_gib=0.0, ssd_gib=0.0, fingerprint="fp-io", io_threads=1,
        tick_s=0.05, expire_every_s=0.0, pin_cap=8,
    )  # fmt: skip
    tier = TS.make_tier(cfg, mem_available=1 << 40)
    assert tier is not None
    try:
        src = AP.TierLoc(1, (4, 5, 6, 7), 2, 3, 1)
        io.set_locs({"dg": src})
        assert tier.demote_block(io, "dg", parent=None, idx=0, tip=True)
        assert tier.demote_halo(io, "a", "dg") and tier.demote_halo(io, "b", "dg", b_zone=0)
        ref_pool = {
            c: np.concatenate([pool.arr[(1, c)][p * 320 : (p + 1) * 320] for p in src.pages]) for c in range(COLS)
        }
        ref_keys = {
            (L, c): apc.ks.store[L].arr[(1, c)][2 * n : 3 * n].copy() for L, n in OWNERS.items() for c in range(COLS)
        }
        ref_a = apc.hs.store["A"].arr[(1, 0)][3 * 2560 : 4 * 2560].copy()
        ref_b = apc.hs.store["B"].arr[(1, 0)][1 * 2560 : 2 * 2560].copy()
        dst = AP.TierLoc(1, (20, 21, 22, 23), 5, 0, 4)
        io.set_locs({"dg": dst})
        plan = TS.RestorePlan(hit_tokens=512, hit_blocks=1, fetch=[("k", "dg"), ("a", "dg"), ("b", "dg")],
                              tiers={("k", "dg"): "host", ("a", "dg"): "host", ("b", "dg"): "host"}, epoch=tier.epoch if hasattr(tier, "epoch") else 0)  # fmt: skip
        res = tier.restore(io, plan, timeout=5.0)
        assert res.ok and res.blocks == 1 and res.halos == 2, res
        for c in range(COLS):
            got = np.concatenate([pool.arr[(1, c)][p * 320 : (p + 1) * 320] for p in dst.pages])
            assert np.array_equal(got, ref_pool[c])
        for (L, c), v in ref_keys.items():
            n = OWNERS[L]
            assert np.array_equal(apc.ks.store[L].arr[(1, c)][5 * n : 6 * n], v)
        assert np.array_equal(apc.hs.store["A"].arr[(1, 5)][0:2560], ref_a)
        assert np.array_equal(apc.hs.store["B"].arr[(1, 7)][4 * 2560 : 5 * 2560], ref_b)
    finally:
        tier.close()


def test_make_tier_io_wires_the_io_and_refuses_a_non_fp8_pool():
    import ttnn

    logs = []
    pool = types.SimpleNamespace(dtype=ttnn.bfloat16, pool=None)
    fake = types.SimpleNamespace(model=types.SimpleNamespace(pool=pool), ks=None, hs=None, tio=None, log=logs.append)
    assert PA.PoneApc.make_tier_io(fake) is None and fake.tio is None and "not fp8" in logs[-1]
    fake.model.pool = types.SimpleNamespace(dtype=ttnn.fp8_e4m3, pool=None)
    io = PA.PoneApc.make_tier_io(
        fake
    )  # (stores not built yet: build() comes with PoneApc.build, before the first capture)
    assert isinstance(io, TIO.PoneTierIO) and fake.tio is io and not io.built
