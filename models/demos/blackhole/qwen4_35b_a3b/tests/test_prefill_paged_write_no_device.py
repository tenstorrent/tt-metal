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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

CTX, LANES, WD = 1024 + 128, 3, 8


@pytest.fixture
def fake_ttnn(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ttnn, "slice", lambda x, b, e, memory_config=None: x[tuple(slice(i, j) for i, j in zip(b, e))].clone()
    )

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
    monkeypatch.setattr(ttnn, "embedding", lambda ids, w, layout=None, memory_config=None: w[0, 0][ids.long()])
    return calls


def prefill(rm):
    qp = object.__new__(qpf.QsaPrefill)
    qp.rm, qp.write_mask, qp.dev, qp.kv_cols = rm, None, None, WD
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
