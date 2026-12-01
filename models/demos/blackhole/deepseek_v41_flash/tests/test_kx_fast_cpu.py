# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host test of the fast key hand-off (DSV41_KX_FAST=1, tt/dsv41_model.py ``_kx_fast``): the destination ids of the raw tile copies, emulated page by page on numpy
"devices" (one per mesh row x column), give the same decode key slab / head slab entries as the piece-wise export (``_export_user_keys_cs`` aligned branch: entry e of
decode user u_dst <- FIFO virtual slot off + e, local row (off + e) // cols on column e % cols), only on the selected mesh rows, nothing else touched; and the dispatch.

    pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_kx_fast_cpu.py
"""

import numpy as np
import pytest

SKIP = 0xFFFFFFFF


def _M():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.deepseek_v41_flash.tt.dsv41_model import Model

    return Model


def pages(a):
    """TILE page order of [B, 1, R, 128] -> [B * R/32 * 4, 32, 32] (page = (b * R/32 + tr) * 4 + tc)"""
    B, _, R, C = a.shape
    return a.reshape(B, R // 32, 32, C // 32, 32).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32).copy()


def unpages(p, B, R, C=128):
    return p.reshape(B, R // 32, C // 32, 32, 32).transpose(0, 1, 3, 2, 4).reshape(B, 1, R, C)


def raw_copy(dst_p, src_p, ids, N, c0):
    """row_copy_raw_v2 with ROW_B == DST_B (one tile page per id): dst[ids[c0 + i]] = src[c0 + i], ids SKIP = leave"""
    for i in range(N):
        d = int(ids[c0 + i])
        if d != SKIP:
            dst_p[d] = src_p[c0 + i]


@pytest.mark.parametrize("n", [1, 31, 32, 100, 4095, 6000])
@pytest.mark.parametrize("rows_sel,u_dst", [([1], 2), ([0, 3], 0), ([2], 3)])
def test_sharded_slab_ids_equal_old_export(n, rows_sel, u_dst):
    M = _M()
    rows, cols, UD = 4, 8, 4
    Cc8, Tl = 64, 64 + 1024  # FIFO per column: [scratch Cc8 | history] + 32 pad rows
    TLp, NL = Tl + 32, 800  # decode slab local rows
    Cc = Cc8 * cols
    rng = np.random.default_rng(n)
    fifo = rng.standard_normal((rows, cols, 1, 1, TLp, 128)).astype(np.float32)  # [mesh row, column] chips, Up = 1
    slab = rng.standard_normal((rows, cols, UD, 1, NL, 128)).astype(np.float32)
    # old export (aligned, single-trace): entry e < n of user u_dst on the selected rows <- FIFO virtual slot Cc + e = column e % cols, local row (Cc + e) // cols
    want = slab.copy()
    for r in rows_sel:
        for e in range(min(n, NL * cols)):
            want[r, e % cols, u_dst, 0, e // cols] = fifo[r, e % cols, 0, 0, (Cc + e) // cols]
    # fast: ids per mesh row, one raw copy per chip
    NT, c0 = TLp // 32 * 4, Cc8 // 32 * 4
    nl = -(-n // cols)
    nt = min(-(-nl // 32), NL // 32, (TLp - Cc8) // 32)
    ids = M.kx_fast_ids(rows, NT, c0, nt, u_dst * (NL // 32), rows_sel)
    got = slab.copy()
    for r in range(rows):
        for c in range(cols):
            dp = pages(got[r, c])
            raw_copy(dp, pages(fifo[r, c]), ids[r], NT - c0, c0)
            got[r, c] = unpages(dp, UD, NL)
    # entries < n: equal to the old export; every other (row, user) untouched; the user's rows past n only up to the next tile row (FIFO rows, never read)
    for r in range(rows):
        for c in range(cols):
            for u in range(UD):
                if r in rows_sel and u == u_dst:
                    m = (np.arange(NL) * cols + c) < n
                    assert np.array_equal(got[r, c, u, 0][m], want[r, c, u, 0][m])
                    assert np.array_equal(got[r, c, u, 0][nt * 32 :], slab[r, c, u, 0][nt * 32 :])
                else:
                    assert np.array_equal(got[r, c, u], slab[r, c, u])


@pytest.mark.parametrize("n", [5, 64, 1000, 3000])
def test_head_slab_ids_equal_old_export(n):
    M = _M()
    rows, cols, UD = 4, 8, 4
    Cc8, TLp = 32, 32 + 512 + 32
    NH = 544  # head entries (multiple of 32)
    HL = -(-(-(-NH // cols)) // 32) * 32
    rows_sel, u_dst = [2], 1
    rng = np.random.default_rng(n)
    fifo = rng.standard_normal((rows, cols, 1, 1, TLp, 128)).astype(np.float32)
    head = rng.standard_normal((rows, cols, UD, 1, NH, 128)).astype(np.float32)  # replicated over the columns
    head[:] = head[:, :1]
    want = head.copy()
    for r in rows_sel:
        for e in range(min(n, NH)):
            want[r, :, u_dst, 0, e] = fifo[r, e % cols, 0, 0, Cc8 + e // cols]
    # device ops emulated: slice [Cc8, Cc8 + HL) -> all_gather over columns [1, cols, HL, 128] -> permute (0, 2, 1, 3) -> reshape [1, 1, HL * cols, 128]
    NTh = HL * cols // 32 * 4
    nth = min(-(-min(n, NH) // 32), NH // 32)
    ids = M.kx_fast_ids(rows, NTh, 0, nth, u_dst * (NH // 32), rows_sel)
    got = head.copy()
    for r in range(rows):
        g = fifo[r, :, 0, 0, Cc8 : Cc8 + HL]  # [cols, HL, 128]
        tab = g.transpose(1, 0, 2).reshape(1, 1, HL * cols, 128)
        for c in range(cols):
            dp = pages(got[r, c])
            raw_copy(dp, pages(tab), ids[r], NTh, 0)
            got[r, c] = unpages(dp, UD, NH)
    for r in range(rows):
        for u in range(UD):
            if r in rows_sel and u == u_dst:
                k = min(n, NH)
                assert np.array_equal(got[r, :, u, 0, :k], want[r, :, u, 0, :k])
                assert np.array_equal(got[r, :, u, 0, nth * 32 :], head[r, :, u, 0, nth * 32 :])
            else:
                assert np.array_equal(got[r, :, u], head[r, :, u])


def test_warm_ids_write_nothing():
    M = _M()
    ids = M.kx_fast_ids(4, 64, 8, 0, 0, [1])
    assert (ids == SKIP).all()
    ids = M.kx_fast_ids(4, 64, 8, 5, 0, [])
    assert (ids == SKIP).all()


class _Sp:
    def __init__(self, ix):
        self.indexer, self.dyn_on = ix, True


class _Attn:
    def __init__(self, ix, ratio):
        self.ratio = ratio
        self.prefill = type("P", (), {"sparse": _Sp(ix)})()


def _model(monkeypatch, fast, ok=True):
    M = _M()
    m = M.__new__(M)
    m.U, m.rows, m.cols = 4, 4, 8
    m.use_indexer, m.prefill_sparse = True, True
    m.md = None
    ix = type("IX", (), {})()
    ix.key_owner, ix.sh, ix.KL, ix.KL_full = None, {"single": True, "Cc": 512, "Cc8": 64}, 1000, 8000
    dec = type("D", (), {"cs": True, "n_global": 65536})()
    m.dec_idx = {2: dec, 5: dec}
    m.index_owner = {2: dec}
    m.attns = {2: _Attn(ix, 2), 5: _Attn(ix, 2)}
    m.calls = []
    monkeypatch.setenv("DSV41_KX_FAST", "1" if fast else "0")
    monkeypatch.setenv("DSV41_KX_NOSYNC", "1")
    m._kx_fast_ok = lambda d, i: ok
    m._kx_fast = lambda d, i, s, u, r, n, cache: m.calls.append(("fast", s, u, r, n))
    m._export_dec_keys = lambda d, i, s, u, r, off, n: m.calls.append(("old", s, u, r, off, n))
    return m


@pytest.mark.parametrize("fast,ok,path", [(True, True, "fast"), (False, True, "old"), (True, False, "old")])
def test_dispatch(monkeypatch, fast, ok, path):
    m = _model(monkeypatch, fast, ok)
    # users 5 (row 1, u 1) and 13 (row 3, u 1), same prefill slot 0: one group (slot 0, user 1) with rows [1, 3]
    m._export_keys_users([5, 13], {5: 3000, 13: 2900}, 3072, lambda b: 0)
    assert len(m.calls) == 1  # (one key-owner layer; layer 5 aliases its slab)
    c = m.calls[0]
    assert c[0] == path and c[1:4] == (0, 1, [1, 3])
    assert c[-1] == 1504  # min(ceil32(3000 // 2), 3072 // 2, n_global)
    assert m.kx_paths[path] == 1
