# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DS41F-0178 #1 DNIJ_RESTORE_PAGES, host side (no device): the page runs a chunk occupies, and that restore copies
exactly what capture recorded (same classes, same order, offsets adding up), every cache's version bumped once."""

import types

import pytest

from models.demos.deepseek_v3_d_p.tt.v41.dnij import restore_pages as rp


class _T:  # a tensor: dtype, shape
    def __init__(self, dtype, shape):
        self.dtype, self.shape = dtype, list(shape)


class _Slab:  # CacheSlab: tensor [slots x layers, 1, rows, width], (slot, layer row)
    def __init__(self, tensor, slot, row, layers):
        self.tensor, self.slot, self.row, self.layers = tensor, slot, row, layers

    @property
    def batch(self):
        return self.slot * self.layers + self.row

    @property
    def rows(self):
        return int(self.tensor.shape[-2])

    @property
    def width(self):
        return int(self.tensor.shape[-1])


def _cache(chunk, stripe, ratio, crows, slab=None, served=None):
    c = types.SimpleNamespace(geo=types.SimpleNamespace(chunk=chunk), stripe=stripe, ratio=ratio, crows=crows)
    c.k8, c.table, c.slab, c.fp8, c.served, c.mirrors, c.version = None, None, slab, served is not None, served, [], 0
    return c


def _state(slot, chunk=5120, chunks=4, sp=8, tp=4):
    """Four sources as serving (2, 8, 14 ratio 2 sharing one tensor; 20 ratio 1), 2 slots."""
    W = chunk // sp
    ckv2 = _T("bf16", [2 * 3, 1, chunks * (W // tp) // 2, 512])
    key2 = _T("u8", [2 * 3, 1, chunks * W // 2, 192])
    ckv1 = _T("bf16", [2, 1, chunks * (W // tp), 512])
    key1 = _T("u8", [2, 1, chunks * W, 192])
    comp = {}
    for row, i in enumerate((2, 8, 14)):
        ckv = _cache(chunk, W // tp, 2, chunks * (W // tp) // 2, slab=_Slab(ckv2, slot, row, 3))
        key = _cache(chunk, W, 2, chunks * W // 2, served=_Slab(key2, slot, row, 3))
        comp[i] = types.SimpleNamespace(ckv=ckv, index_k=key)
    comp[20] = types.SimpleNamespace(
        ckv=_cache(chunk, W // tp, 1, chunks * (W // tp), slab=_Slab(ckv1, slot, 0, 1)),
        index_k=_cache(chunk, W, 1, chunks * W, served=_Slab(key1, slot, 0, 1)),
    )
    return types.SimpleNamespace(compress=comp), types.SimpleNamespace(sources=[2, 8, 14, 20])


def test_runs_pages_same_rows_every_slot():
    st, rt = _state(slot=1)
    rs = rp.runs(rt, st, 2 * 5120, 3 * 5120)
    got = [(c.ratio, t.tensor.shape[-1], p0, n) for c, t, p0, n in rs]
    # ckv ratio 2 (TP-dedup): 80 rows a chunk a chip; chunk 2 -> local row 160; batch = slot 1 x 3 layers + row
    assert got[0] == (2, 512, (3 + 0) * 320 + 160, 80)
    assert got[1] == (2, 192, (3 + 0) * 1280 + 640, 320)  # served keys (SP-sharded): 320 rows a chunk
    assert got[6] == (1, 512, 1 * 640 + 320, 160)  # source 20, ratio 1
    assert got[7] == (1, 192, 1 * 2560 + 1280, 640)
    with pytest.raises(ValueError):
        rp.runs(rt, st, 100, 5220)  # not chunk-aligned


def test_capture_restore_round_trip(monkeypatch):
    calls = []
    fake_pc = types.SimpleNamespace(
        _geo=lambda t: (id(t),), page_copy_many=lambda segs: calls.append(list(segs)), _page_bytes=lambda t: 1
    )
    monkeypatch.setattr(rp, "_pc", lambda: fake_pc)
    made = []

    def alloc(shape, dtype, layout, device, mc):
        t = _T(dtype, shape)
        made.append(t)
        return t

    monkeypatch.setattr(rp.ttnn, "allocate_tensor_on_device", alloc, raising=False)
    monkeypatch.setattr(rp.ttnn, "Shape", lambda s: list(s), raising=False)
    for name in ("ROW_MAJOR_LAYOUT", "DRAM_MEMORY_CONFIG"):
        monkeypatch.setattr(rp.ttnn, name, name, raising=False)
    _T.device = lambda self: None
    st0, rt = _state(slot=0)
    recs = rp.capture(rt, st0, 5120, 10240)
    assert sorted(recs) == [("bf16", 512), ("u8", 192)]
    assert [int(r.shape[-2]) for r, _ in (recs[("bf16", 512)], recs[("u8", 192)])] == [3 * 80 + 160, 3 * 320 + 640]
    cap = [s for c in calls for s in c]
    calls.clear()
    st1, _ = _state(slot=1)
    n = rp.restore(rt, st1, 5120, 10240, {k: v[0] for k, v in recs.items()})
    res = [s for c in calls for s in c]
    assert n == len(calls) == 4  # one page_copy_many a destination tensor
    # the same pages back, each run's record offset as captured; the destination batch is slot 1's
    assert sorted((s[3], s[4]) for s in cap) == sorted((s[2], s[4]) for s in res)
    assert all(c.ckv.version == 1 and c.index_k.version == 1 for c in st1.compress.values())
