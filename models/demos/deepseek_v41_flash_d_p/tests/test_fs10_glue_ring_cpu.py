# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (a recording fake of the ops; no device): the two P-side F-S10 fixes of wire's pb5 attribution (device programs built after
rel7's capture in the server), as program-key tests: the op signatures (op, input shapes, bounds, k) must not depend on the length.

1. TtCandidateIndexer._candidates_glue, short history (kv_len / 8 < ctopk; pb5 saw slice / typecast / pad at 1856 and 1984 blocks):
   CAND_SHORT_FIXED takes the long path's fixed shapes with valid_length = nbv (a runtime value); its one-time device check falls back
   to the padded path when the candidate sets differ.
2. WindowRing.put's slices (pb5: slice @ put at a resumed chunk's start, bounds [0, 128) / [64, 160) / [96, 160) / [0, 64)): every
   bound put can take on a [.., rows, 512] source is warmed once (warm_slices; 14 at 160 rows), so no put builds a new slice.
"""

import types

import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.tt import attention as A
from models.demos.deepseek_v41_flash_d_p.tt import indexer as I


class _T:
    """a fake device tensor: a shape (and the ids a fake to_torch returns)"""

    def __init__(self, shape, ids=None):
        self.shape, self.ids = tuple(shape), ids
        self.layout = "RM"


class _Rec:
    def __init__(self):
        self.calls = []

    def sig(self, op, *a):
        self.calls.append((op,) + tuple(a))


def _fake_ttnn(rec, ids_by_call=None):
    def slice_(x, a, b, *step, **kw):
        rec.sig("slice", x.shape, tuple(a), tuple(b))
        return _T([1, 1] + [b[2] - a[2], b[3] - a[3]])

    def pad(x, spec, value=None):
        rec.sig("pad", x.shape, tuple(map(tuple, spec)))
        out = _T([x.shape[0], x.shape[1], x.shape[2], x.shape[3] + spec[3][1]])
        out.valid = x.shape[3]  # (the -inf pad: what a fake top-k may select from)
        return out

    ns = types.SimpleNamespace(
        slice=slice_, pad=pad, bfloat16="bf16", ROW_MAJOR_LAYOUT="RM", TILE_LAYOUT="TILE", Shape=lambda s: tuple(s),
        allocate_tensor_on_device=lambda shape, *a, **k: _T(shape),
        get_device_tensors=lambda t: [t], to_torch=lambda t: t.ids, deallocate=lambda t: None,
        bringup=types.SimpleNamespace(slice_write=lambda *a, **k: rec.sig("slice_write", tuple(a[2]), tuple(a[3]))),
    )  # fmt: skip
    return ns


@pytest.fixture
def indexer(monkeypatch):
    rec = _Rec()
    monkeypatch.setattr(I, "ttnn", _fake_ttnn(rec))
    monkeypatch.setattr(I, "dealloc", lambda t: None)
    monkeypatch.setattr(I, "_same", lambda a, b: a is b)
    monkeypatch.setattr(I, "sub_cores", lambda *a: None)
    monkeypatch.setattr(
        I.cores, "typecast", lambda x, dt, memory_config=None: (rec.sig("typecast", x.shape), _T(x.shape))[1]
    )

    def topk(x, k, valid_length=None, **kw):
        rec.sig("topk", x.shape, k)  # (valid_length: a runtime value, not in the key)
        out = _T([1, 1, x.shape[2], k])
        n = min(k, getattr(x, "valid", x.shape[3]) if valid_length is None else valid_length)
        # (fakes what the check reads: the n finite ids in a random order, then the sentinel)
        out.ids = torch.stack([torch.cat([torch.randperm(n), torch.full((k - n,), 0xFFFFFFFF)]) for _ in range(2)])
        return out

    monkeypatch.setattr(I, "topk_large_indices", topk)
    monkeypatch.setattr(I.TtCandidateIndexer, "_SHORT_OK", [True])
    ix = object.__new__(I.TtCandidateIndexer)
    ix.block, ix.ctopk, ix.sq = 8, 2048, 160
    ix._bmax = {1044480: _T([1, 1, 160, 130560])}
    return ix, rec


def test_short_history_candidates_one_program_set(indexer):
    ix, rec = indexer
    sigs = {}
    for nbv in (
        1,
        100,
        1600,
        1856,
        1984,
        2047,
        2048,
        5000,
    ):  # (pb5: 1856 / 1984 built new programs; >= 2048: the long path)
        rec.calls.clear()
        ix._candidates_glue(nbv * 8, 1044480)
        sigs[nbv] = tuple(rec.calls)
    assert len(set(sigs.values())) == 1, sigs  # (the same ops, shapes and bounds at every length)
    assert sigs[1984] == (("typecast", (1, 1, 160, 130560)), ("topk", (1, 1, 160, 130560), 2048))


def test_short_history_padded_when_off_or_check_fails(indexer, monkeypatch):
    ix, rec = indexer
    monkeypatch.setenv("DS41_CAND_SHORT_FIXED", "0")
    ix._candidates_glue(1856 * 8, 1044480)
    assert ("slice", (1, 1, 160, 130560), (0, 0, 0, 0), (1, 1, 160, 1856)) in rec.calls  # (the padded path, as before)
    monkeypatch.setenv("DS41_CAND_SHORT_FIXED", "1")
    # the one-time device check: equal candidate SETS (any order) -> fixed path kept
    monkeypatch.setattr(I.TtCandidateIndexer, "_SHORT_OK", [None])
    ix._candidates_glue(1600 * 8, 1044480)
    assert I.TtCandidateIndexer._SHORT_OK[0] is True
    # sets differ -> False, the padded path's result returned, and the padded path from then on
    monkeypatch.setattr(I.TtCandidateIndexer, "_SHORT_OK", [None])
    orig = I.topk_large_indices

    def topk_bad(x, k, valid_length=None, **kw):
        out = orig(x, k, valid_length=valid_length)
        if valid_length is not None:
            out.ids = out.ids + 1  # (another set)
        return out

    monkeypatch.setattr(I, "topk_large_indices", topk_bad)
    rec.calls.clear()
    out = ix._candidates_glue(1600 * 8, 1044480)
    assert I.TtCandidateIndexer._SHORT_OK[0] is False and out.shape == (1, 1, 160, 2048)
    rec.calls.clear()
    ix._candidates_glue(1856 * 8, 1044480)
    assert rec.calls[0] == ("slice", (1, 1, 160, 130560), (0, 0, 0, 0), (1, 1, 160, 1856))


@pytest.fixture
def ring(monkeypatch):
    rec = _Rec()
    monkeypatch.setattr(A, "ttnn", _fake_ttnn(rec))
    monkeypatch.setattr(A, "dealloc", lambda t: None)
    monkeypatch.setattr(A.WindowRing, "_WARMED", set())
    r = object.__new__(A.WindowRing)
    r.mesh, r.width, r.grid, r.cores, r.t = None, 512, None, "cores", _T([1, 1, 192, 512])
    r.reset()
    return r, rec


def test_ring_slices_warmed_cover_every_put(ring):
    r, rec = ring
    assert len(A.WindowRing.slice_pieces(160)) == 14
    assert (
        r.warm_slices(160) == 14 + 20 and r.warm_slices(160) == 0
    )  # (once a process; + the 20 slice_writes, test_fs10_server_cpu)
    warmed = {c for c in rec.calls if c[0] == "slice"}
    assert len(warmed) == 14
    # pb5's four bounds are among them
    for a, b in ((0, 128), (64, 160), (96, 160), (0, 64)):
        assert ("slice", (1, 1, 160, 512), (0, 0, a, 0), (1, 1, b, 512)) in warmed
    # every put of a 160-row source (write_own's / the pin's), any 32-aligned position, any piece of the chip's rows, wraps included
    g = torch.Generator().manual_seed(0)
    for _ in range(3000):
        row0 = 32 * int(torch.randint(0, 5, (1,), generator=g))
        n = 32 * int(torch.randint(1, (160 - row0) // 32 + 1, (1,), generator=g))
        p0 = 32 * int(torch.randint(0, 40000, (1,), generator=g))
        rec.calls.clear()
        r.put(_T([1, 1, 160, 512]), row0, p0, n, p0 + n, 3)
        for c in rec.calls:
            if c[0] == "slice":
                assert c in warmed, (row0, p0, n, c)
