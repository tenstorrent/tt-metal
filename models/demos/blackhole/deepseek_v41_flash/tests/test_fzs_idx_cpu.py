# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of DSV41_FZ_SDPA_CANDPK and DSV41_FZ_SDPA_SEL3N (tt/indexer_colshard.py) against the recording mock of ttnn of
test_kfa_qks_cpu.py: flags off build the stock programs; CANDPK builds the split kernel with its gates (row bytes, cores); SEL3N hands
cs_sel3 the scored id range (n * cols) instead of the allocated one; and an emulation of the id-sort bitmap shows the output ids do not
depend on that range when every candidate id is below it.
Run: pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_fzs_idx_cpu.py
"""

import importlib.util
import os
import random
import sys
import types

import pytest

if "ttnn" not in sys.modules and importlib.util.find_spec("ttnn") is None:
    sys.modules["ttnn"] = types.ModuleType("ttnn")

from models.demos.blackhole.deepseek_v41_flash.tests.test_kfa_qks_cpu import _mock_ttnn  # noqa: E402

PKG = "models.demos.blackhole.deepseek_v41_flash.tt"


def _fresh(monkeypatch):
    m = _mock_ttnn(12, 10)
    m.uint8 = "uint8"
    for k in list(sys.modules):
        if k.startswith(PKG) or k == "ttnn":
            monkeypatch.delitem(sys.modules, k)
    monkeypatch.setitem(sys.modules, "ttnn", m)
    m.reshape = lambda t, s, p=None: m.Tensor(s, t.dtype, t.layout, t._dev, addr=t._addr)
    return m


def _cand_inputs(m, R, n, K=512):
    dev = m.Device()
    T = m.Tensor
    return (
        T([R, 1, 1, n], "bfloat16", "ROW_MAJOR_LAYOUT", dev),
        T([R, 1, 1, K], "uint32", "ROW_MAJOR_LAYOUT", dev),
        T([1, 1, 1, 16], "uint32", "ROW_MAJOR_LAYOUT", dev),
    )


@pytest.mark.parametrize("R,n,flag,want", [(8, 12512, "0", "cs_cand_pk.cpp"), (8, 12512, "1", "cs_cand_pk_fast.cpp"),
                                           (16, 62528, "1", "cs_cand_pk_fast.cpp"), (8, 131104 + 32, "1", "cs_cand_pk.cpp"),
                                           (48, 4096, "1", "cs_cand_pk.cpp")])  # fmt: skip
def test_candpk_gate(R, n, flag, want, monkeypatch):
    m = _fresh(monkeypatch)
    monkeypatch.setenv("DSV41_FZ_SDPA_CANDPK", flag)
    from models.demos.blackhole.deepseek_v41_flash.tt import indexer_colshard as ICS

    sc, lids, col = _cand_inputs(m, R, n)
    pk = ICS.cs_cand_pk(sc, lids, col, 8)
    io, prog = m.programs[-1]
    srcs = [os.path.basename(k.kernel_source) for k in prog.kernels]
    assert srcs == [want] and pk is io[-1] and list(pk.shape) == [R, 1, 1, 768]
    if want.endswith("fast.cpp"):
        k = prog.kernels[0]
        assert k.compile_time_args[5:9] == [512, 8, n, 3]
        cores = {(x, y) for r in k.core_ranges.ranges for y in range(r.a.y, r.b.y + 1) for x in range(r.a.x, r.b.x + 1)}
        assert len(cores) == 3 * R
        assert max(cb.total_size for cb in prog.cbs) == n * 2  # (the whole score row in L1)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_sel3n_range(flag, monkeypatch):
    m = _fresh(monkeypatch)
    monkeypatch.setenv("DSV41_FZ_SDPA_SEL3N", flag)
    monkeypatch.setenv("DSV41_IDX_CS_PUSH", "1")
    monkeypatch.setenv("DSV41_IDX_SEL3", "1")
    from models.demos.blackhole.deepseek_v41_flash.tt import idx_push
    from models.demos.blackhole.deepseek_v41_flash.tt import indexer_colshard as ICS

    seen = {}
    monkeypatch.setattr(idx_push, "get_push", lambda md, R, K: (lambda pk: None))
    monkeypatch.setattr(idx_push, "cs_sel3", lambda push, K, max_id: seen.setdefault("max_id", max_id))
    m.experimental = types.SimpleNamespace(
        topk_large_indices=lambda x, k, valid_length_tensor=None: m.Tensor(
            [1, 1, 8, k], "uint32", "ROW_MAJOR_LAYOUT", x._dev
        )
    )
    ix = types.SimpleNamespace(topk=512, cols=8, n_alloc=131104)
    R, n = 8, 12512
    sr = m.Tensor([R, 1, 1, n], "bfloat16", "ROW_MAJOR_LAYOUT", m.Device())
    consts = {"col_u32": m.Tensor([1, 1, 1, 16], "uint32", "ROW_MAJOR_LAYOUT", m.Device())}
    ICS.cs_merge_fast(ix, consts, sr, R, n, None)
    assert seen["max_id"] == (n if flag == "1" else 131104) * 8


def _bitmap_sort(ids, max_id, K=512):
    """the id stage of cs_sel3.cpp: two-level bitmap over ids < NW * 32, ascending, sentinel fill"""
    NW = (max_id + 32) // 32
    bm = set(i for i in ids if i < NW * 32)
    out = sorted(bm)
    return out + [0xFFFFFFFF] * (K - len(out))


def test_sel3n_bitmap_equivalence():
    rnd = random.Random(3)
    for _ in range(200):
        cols, n = 8, rnd.choice([2048, 6272, 12512, 31264])
        ids = rnd.sample(range(n * cols), 512 - rnd.choice([0, 0, 7, 100]))
        ids += [0xFFFFFFFF] * (512 - len(ids))
        assert _bitmap_sort(ids, n * cols) == _bitmap_sort(ids, 131104 * cols)
