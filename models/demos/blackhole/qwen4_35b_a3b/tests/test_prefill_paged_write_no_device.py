# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the paged prefill write / history read of ``QsaPrefill`` (P1) on torch-backed fakes of the few ttnn ops they use: per-page ``slice_write`` into the flat pool lands every row at ``table[page] * 128 + offset``
(identity and permuted tables) and nowhere else, the owner-flag blend leaves a non-owner pair's pool untouched, the history gather returns the lane's logical rows (zero past the mapped pages), and the static slab path
is the op sequence it was."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows, StaticRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

CTX, LANES, WD = 1024 + 128, 3, 8


class Calls(list):
    """slice_write (begin, end) list + the program-key-relevant shapes of the other ops (``slices``: (input shape, begin, end); ``gathers``: number of ids)."""

    slices, gathers = (), ()


@pytest.fixture
def fake_ttnn(monkeypatch):
    calls = Calls()
    calls.slices, calls.gathers = [], []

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
    monkeypatch.setattr(ttnn, "from_torch", lambda t, **kw: t)

    def embedding(ids, w, layout=None, memory_config=None):
        calls.gathers.append(ids.numel())
        return w[0, 0][ids.long()]

    monkeypatch.setattr(ttnn, "embedding", embedding)
    return calls


def prefill(rm, chain_rm=None):
    """A ``QsaPrefill`` whose chain (``s.rm``) has the pool layout of ``rm`` (paged iff ``rm``) unless ``chain_rm`` says otherwise (the wiring-mismatch tests)."""
    qp = object.__new__(qpf.QsaPrefill)
    qp.layout = SimpleNamespace(fmt="bf16")
    qp.rm, qp.write_mask, qp.dev, qp.kv_cols = rm, None, None, WD
    qp.s = SimpleNamespace(rm=(rm if rm is not None else StaticRows(CTX)) if chain_rm is None else chain_rm)
    return qp


def paged(seed, tokens=None):
    pool = PairPool(reserved_pages(LANES) + LANES * (CTX // PAGE) + 4, LANES, CTX // PAGE, reserved_pages(LANES))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(LANES):
        pool.reserve(lane, CTX if tokens is None else tokens)
    return PagedRows(pool, CTX), torch.zeros(1, 1, pool.n_pages * PAGE, WD, dtype=torch.bfloat16)


def rows_of(n, seed):
    return torch.randn(1, 1, n, WD, generator=torch.Generator().manual_seed(seed)).bfloat16()


@pytest.mark.parametrize("seed", [0, 1, 6])
def test_chunks_land_on_their_pages_and_nowhere_else(fake_ttnn, seed):
    rm, pool_kv = paged(seed)
    static_kv = torch.zeros(1, LANES, CTX, WD, dtype=torch.bfloat16)
    user = 1
    for p0, t, sd in (
        (0, 512, 1),
        (512, 300, 2),
        (812, 200, 3),
    ):  # a 1012-token prompt; the last chunk starts mid-page (44 rows in) and crosses a page boundary
        r = rows_of(t, sd)
        prefill(None)._write_kv(r, SimpleNamespace(kv=static_kv), user, p0, t, WD)
        n_before = len(fake_ttnn)
        prefill(rm)._write_kv(r, SimpleNamespace(kv=pool_kv), user, p0, t, WD)
        segs = rm.segments(user, p0, t)
        assert len(fake_ttnn) - n_before == len(segs) and sum(n for _, n, _ in segs) == t
        assert [j for j, _, _ in segs] == sorted(j for j, _, _ in segs) and all(n <= PAGE for _, n, _ in segs)
    pos = np.arange(1012)
    assert torch.equal(
        pool_kv[0, 0][torch.from_numpy(rm.rows(user, pos))], static_kv[0, user, :1012]
    )  # the lane's logical rows
    touched = torch.zeros(pool_kv.shape[2], dtype=torch.bool)
    touched[torch.from_numpy(rm.rows(user, pos))] = True
    assert not pool_kv[0, 0][
        ~touched
    ].any()  # the zero page, scratch page, draft pages and every other lane's pages are untouched


def test_non_owner_blend_leaves_the_pool_alone_and_owner_blend_writes(fake_ttnn):
    rm, pool_kv = paged(4)
    pool_kv += 3  # stale rows the non-owner pair holds
    before = pool_kv.clone()
    r = rows_of(300, 5)
    own, keep = torch.zeros(1, 1, 1, WD).bfloat16(), torch.ones(1, 1, 1, WD).bfloat16()
    qp = prefill(rm)
    qp.write_mask = {WD: (own, keep)}
    qp._write_kv(r, SimpleNamespace(kv=pool_kv), 0, 128, 300, WD)
    assert torch.equal(pool_kv, before)
    qp.write_mask = {WD: (keep, own)}
    qp._write_kv(r, SimpleNamespace(kv=pool_kv), 0, 128, 300, WD)
    assert torch.equal(pool_kv[0, 0][torch.from_numpy(rm.rows(0, np.arange(128, 428)))], r[0, 0])


def test_blend_read_back_keys_no_program_on_a_page_id(fake_ttnn):
    """The audit's persist_guard leak: ``ttnn.slice`` of the pool at the physical row keys one program per page.  The read-back is ONE row gather per chunk (ids are runtime values) and every remaining slice is of the
    CHUNK at a page position inside it: the same (lane, n) on differently shuffled pages gives the identical op keys."""
    keys, t = [], 812 + 200
    for seed in (0, 1, 6):
        rm, pool_kv = paged(seed)
        pool_kv += 3
        qp, keep, own = prefill(rm), torch.ones(1, 1, 1, WD).bfloat16(), torch.zeros(1, 1, 1, WD).bfloat16()
        qp.write_mask = {WD: (keep, own)}
        fake_ttnn.slices.clear(), fake_ttnn.gathers.clear(), fake_ttnn.clear()
        r = rows_of(t, 5)
        qp._write_kv(r, SimpleNamespace(kv=pool_kv), 0, 0, t, WD)
        assert all(shape[2] == t for shape, _, _ in fake_ttnn.slices)  # no slice of the pool
        assert fake_ttnn.gathers == [t]  # one read-back for the whole chunk
        assert torch.equal(pool_kv[0, 0][torch.from_numpy(rm.rows(0, np.arange(t)))], r[0, 0])
        keys.append(
            (list(fake_ttnn.slices), list(fake_ttnn.gathers), [(b[:2], b[3:], e[:2], e[3:]) for b, e in fake_ttnn])
        )
    assert keys[0] == keys[1] == keys[2]
    # the slice_write rows are runtime args; a different shuffle moves them but not the program shape (n)
    assert {e[2] - b[2] for b, e in fake_ttnn} <= set(range(1, PAGE + 1))


def test_history_gather_is_the_lanes_logical_rows_and_pads_with_the_zero_row(fake_ttnn):
    rm, pool_kv = paged(2, tokens=700)  # 6 pages mapped
    r = rows_of(700, 9)
    prefill(rm)._write_kv(r, SimpleNamespace(kv=pool_kv), 2, 0, 700, WD)
    pool_kv[0, 0, rm.zero] = 0
    lk = 1024  # padded history of the next chunk: pages 6, 7 are unmapped
    h = prefill(rm)._read_history(SimpleNamespace(kv=pool_kv), 2, lk)
    assert h.shape == (1, 1, lk, WD) and torch.equal(h[0, 0, :700], r[0, 0]) and not h[0, 0, 700:].any()
    static = torch.zeros(1, LANES, CTX, WD, dtype=torch.bfloat16)
    static[0, 2, :700] = r[0, 0]
    assert torch.equal(prefill(None)._read_history(SimpleNamespace(kv=static), 2, 640)[0, 0], r[0, 0][:640])


def test_static_write_is_one_slice_write_at_user_p0(fake_ttnn):
    kv = torch.zeros(1, LANES, CTX, WD, dtype=torch.bfloat16)
    prefill(None)._write_kv(rows_of(200, 1), SimpleNamespace(kv=kv), 2, 128, 200, WD)
    assert fake_ttnn == [((0, 2, 128, 0), (1, 3, 328, WD))]


def test_prefill_row_map_must_agree_with_the_chains_pool_layout(fake_ttnn, expect_error):
    """P1 audit R2 C1 (the one silent corruption of the call-site blind spots): a paged chain whose prefill has no row map (``LayerPF`` built without ``rowmaps``) would take the static branch and write the
    chunk over the park / zero / draft pages of the flat pool; a paged row map on a static chain writes rows no decode round reads.  Both refuse, in the write and in the history read.
    """
    rm, pool_kv = paged(0, tokens=300)
    ch = SimpleNamespace(kv=pool_kv)
    for qp in (prefill(None, chain_rm=rm), prefill(rm, chain_rm=StaticRows(CTX))):
        with expect_error(RuntimeError, "row map is"):
            qp._write_kv(rows_of(200, 1), ch, 1, 0, 200, WD)
        with expect_error(RuntimeError, "row map is"):
            qp._read_history(ch, 1, 128)
    assert not pool_kv.any() and not fake_ttnn  # nothing was written
    prefill(rm)._write_kv(rows_of(200, 1), ch, 1, 0, 200, WD)  # the consistent pairs still work (both branches)
    prefill(None)._write_kv(
        rows_of(200, 1), SimpleNamespace(kv=torch.zeros(1, LANES, CTX, WD, dtype=torch.bfloat16)), 1, 0, 200, WD
    )
