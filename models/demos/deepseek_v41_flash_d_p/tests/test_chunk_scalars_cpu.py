# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn: a fake module stands in): the chunk scalars of pone perf-trace (tt/chunk_scalars.py): the word packing,
the chunk context, the stock-op value functions (== TtIndexer's host formulas), and ChunkScalars' allocation / write
discipline (declare at load, one h2d per scalar per chunk, refused after the captures, off by default)."""

import importlib.util
import os
import sys
import types

import pytest
import torch

_P = os.path.join(os.path.dirname(__file__), "..", "tt", "chunk_scalars.py")
_spec = importlib.util.spec_from_file_location("chunk_scalars", _P)
CS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CS)


def test_word_map_is_p_range_and_unique():
    idx = list(CS.P_WORDS.values())
    assert len(idx) == len(set(idx))
    assert all(0 <= i < CS.STORE_FIRST for i in idx) and CS.WORDS == 64 and CS.STORE_END == CS.WORDS


def test_pack_places_named_values_and_store_words():
    w = CS.pack({"start": 131072, "end": 136192, "chunk": 5120, "partial_len": 5120}, [7] * 32)
    assert len(w) == CS.WORDS
    assert w[CS.P_WORDS["start"]] == 131072 and w[CS.P_WORDS["end"]] == 136192 and w[CS.P_WORDS["chunk"]] == 5120
    assert w[CS.P_WORDS["partial_len"]] == 5120
    assert w[CS.STORE_FIRST : CS.STORE_END] == [7] * 32 and w[CS.STORE_END :] == [0] * (CS.WORDS - CS.STORE_END)
    assert w[CS.P_WORDS["slot"]] == 0


def test_pack_refuses_unknown_names_bad_values_and_bad_store_length(expect_error):
    with expect_error(KeyError, "not in the v0 word map"):
        CS.pack({"nope": 1})
    with expect_error(ValueError, "is not a uint32"):
        CS.pack({"start": -1})
    with expect_error(ValueError, "is not a uint32"):
        CS.pack({"start": 1 << 32})
    with expect_error(ValueError, "store words"):
        CS.pack({}, [0] * 31)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("PONE_P_TRACE", raising=False)
    assert not CS.on()
    assert CS.instance(object()) is None  # (no ttnn touched when off)
    monkeypatch.setenv("PONE_P_TRACE", "1")
    assert CS.on()


def test_ctx_and_derived_words():
    c = CS.ctx_of(133120, 5120)
    assert c == dict(start=133120, end=138240, run_end=138240, chunk=5120, slot=0)
    w = CS.words_of(c)
    assert w[CS.P_WORDS["start"]] == 133120 and w[CS.P_WORDS["end"]] == 138240
    assert w[CS.P_WORDS["wblock_k"]] == 0 and w[CS.P_WORDS["ring_off"]] == 133120 % 192
    assert w[CS.P_WORDS["partial_len"]] == 5120
    c = CS.ctx_of(1024, 5120, end=3000, slot=5)
    w = CS.words_of(c, extra={"run_end": 4000})
    assert w[CS.P_WORDS["wblock_k"]] == 32 and w[CS.P_WORDS["partial_len"]] == 1976 and w[CS.P_WORDS["slot"]] == 5
    assert w[CS.P_WORDS["run_end"]] == 4000
    for bad in [dict(start=16, chunk=1024), dict(start=0, chunk=1024, end=0), dict(start=0, chunk=1024, end=2048)]:
        with pytest.raises(ValueError):
            CS.ctx_of(**bad)


def _host_kv_len(start, chunk, ratio, t):
    """TtIndexer.scores' kv_len (tt/indexer.py), restated"""
    end = start + chunk
    return min(t, -(-(end // ratio) // 32) * 32)


@pytest.mark.parametrize("ratio", [1, 2, 4])
@pytest.mark.parametrize("chunk", [1024, 2048, 3072, 5120])
def test_indexer_value_functions_match_the_host_formulas(ratio, chunk):
    t = 1044480 // ratio
    for start in [0, chunk, 7 * chunk, 131072 // chunk * chunk, 512 * 37, 1044480 - chunk]:
        c = CS.ctx_of(start, chunk)
        kv = _host_kv_len(start, chunk, ratio, t)
        assert CS.ix_kv_len(ratio, t, chunk)(c) == kv
        assert CS.ix_bsel_blocks(ratio, t, chunk, 32)(c) == kv // 32
        if start % (32 * ratio) == 0:  # (the metadata path's domain: a tile-aligned key-row start)
            assert CS.ix_start_rows(ratio)(c) * ratio == start and CS.ix_start_rows(ratio)(c) % 32 == 0


class _FakeT:
    _next = [0x1000]

    def __init__(self, shape):
        self.shape = shape
        self.addr = _FakeT._next[0]
        _FakeT._next[0] += 0x100
        self.value = None

    def buffer_address(self):
        return self.addr


def _fake_ttnn(log):
    m = types.ModuleType("ttnn")
    m.uint32 = "uint32"
    m.ROW_MAJOR_LAYOUT = "rm"
    m.DRAM_MEMORY_CONFIG = "dram"
    m.PlacementReplicate = lambda: "rep"
    m.MeshMapperConfig = lambda placements: ("cfg", tuple(placements))
    m.create_mesh_mapper = lambda mesh, cfg: ("mapper", cfg)

    def from_torch(t, dtype, layout, mesh_mapper):
        assert t.dtype == torch.uint32 and dtype == "uint32" and layout == "rm"
        return ("host", t.to(torch.int64).tolist())

    def to_device(h, mesh, memory_config):
        log.append(("alloc", len(h[1][0])))
        return _FakeT((1, len(h[1][0])))

    def copy_host_to_device_tensor(h, t):
        log.append(("h2d", t.addr, h[1][0]))
        t.value = h[1][0]

    m.from_torch, m.to_device, m.copy_host_to_device_tensor = from_torch, to_device, copy_host_to_device_tensor
    return m


def test_chunk_scalars_allocation_and_writes(monkeypatch, expect_error):
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn(log))
    monkeypatch.setenv("PONE_P_TRACE", "1")
    mesh = object()
    cs = CS.instance(mesh)
    assert CS.instance(mesh) is cs and log == [("alloc", CS.WORDS)]
    a = cs.declare(("ix_start", 2), CS.ix_start_rows(2))
    b = cs.declare(("ix_kvlen", 2, 522240, 5120), CS.ix_kv_len(2, 522240, 5120))
    assert cs.declare(("ix_start", 2), CS.ix_start_rows(2)) is a  # (re-declare: the same tensor, no allocation)
    assert [e for e in log if e[0] == "alloc"] == [("alloc", CS.WORDS), ("alloc", 1), ("alloc", 1)]
    log.clear()
    words = cs.begin_chunk(10240, 5120)
    assert [e[0] for e in log] == ["h2d", "h2d", "h2d"]  # table + one per scalar, nothing allocated
    assert cs.table.value == words and words[0] == 10240
    assert a.value == [10240 // 2] and b.value == [_host_kv_len(10240, 5120, 2, 522240)]
    assert cs.ctx["start"] == 10240
    cs.frozen = True  # (the harness, after the P captures)
    with expect_error(RuntimeError, "declared after the P captures"):
        cs.declare(("ix_start", 4), CS.ix_start_rows(4))
    with expect_error(KeyError, "no value function"):
        cs.declare("nope")
    with expect_error(ValueError, "a value outside uint32"):
        cs.write_words([0] * (CS.WORDS - 1) + [1 << 32])
    CS._BY_MESH.clear()


def test_upkv_scalars_values_match_the_deviceScalars_path(monkeypatch):
    """compressor._put_into's metadata values: DeviceScalars (start // 32) x (32 // r) and ceil32(end) / 32 x (32 // r)"""
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn(log))
    monkeypatch.setenv("PONE_P_TRACE", "1")
    mesh = object()
    CS._BY_MESH.clear()
    cs = CS.instance(mesh)
    assert CS.upkv_scalars(mesh, 3, 2, 10240, 15360) is None  # (no chunk context yet: host path)
    cs.begin_chunk(10240, 5120, end=14000)
    assert CS.upkv_scalars(mesh, 3, 2, 10240, 15360) is None  # (another end: host path)
    for r in (1, 2, 4):
        slot, kv, valid = CS.upkv_scalars(mesh, 3, r, 10240, 14000)
        assert slot.value == [3]
        step = 32 // r
        assert kv.value == [(10240 // 32) * step if r > 1 else 10240]
        assert valid.value == [(-(-14000 // 32)) * step if r > 1 else 14000]
    cs.begin_chunk(15360, 5120)  # (the next chunk rewrites every declared scalar)
    slot, kv, valid = CS.upkv_scalars(mesh, 3, 2, 15360, 20480)
    assert kv.value == [7680] and valid.value == [10240] and slot.value == [3]
    CS._BY_MESH.clear()


def test_extension_words(monkeypatch, expect_error):
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn(log))
    monkeypatch.setenv("PONE_P_TRACE", "1")
    CS._BY_MESH.clear()
    cs = CS.instance(object())
    a = cs.words_for("ring_pieces", 12, lambda c: [c["start"] % 192] * 12)
    b = cs.words_for("snap", 2, lambda c: [c["end"], 7])
    assert a == CS.P_FREE and b == a + 12 and cs.words_for("ring_pieces", 12, None) == a
    with expect_error(ValueError, "do not fit"):
        cs.words_for("more", 11, lambda c: [1] * 11)  # (words 8-21 used: 11 more would pass 31)
    assert cs.words_for("fits", 10, lambda c: [2] * 10) == 22  # (8-31 still has 22-31)
    with expect_error(ValueError, "asked, 12 given"):
        cs.words_for("ring_pieces", 3, None)
    w = cs.begin_chunk(10240, 5120)
    assert w[a : a + 12] == [10240 % 192] * 12 and w[b : b + 2] == [15360, 7] and cs.table.value == w
    assert w[22:32] == [2] * 10
    assert w[CS.STORE_FIRST : CS.STORE_END] == [0] * 32  # (the store's words untouched)
    with expect_error(ValueError, "do not fit"):
        cs.words_for("big", CS.WORDS, None)
    cs.frozen = True
    with expect_error(RuntimeError, "after the P captures"):
        cs.words_for("late", 1, None)
    CS._BY_MESH.clear()


def test_multi_size_words_fit(monkeypatch):
    """M1 (PONE_P_SIZES): the size-dependent words are named per q_rows (attention: ring_pieces@q, snap_codes@q), so each size has
    its own; the largest set {5120 (q 160: ring pieces + snap codes), 3072 (q 96), 2048 (q 64), 1024 (q 32): snap codes} plus the
    shared carry slots fits P's named range (8-31)"""
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn([]))
    monkeypatch.setenv("PONE_P_TRACE", "1")
    CS._BY_MESH.clear()
    cs = CS.instance(object())
    got = [cs.words_for("ring_pieces@160", 12, lambda c: [0] * 12)]
    got += [cs.words_for(f"snap_codes@{q}", 2, lambda c: [0, 0]) for q in (160, 96, 64, 32)]
    got.append(cs.words_for("carry_slots", 2, CS.carry_slots))
    assert len(set(got)) == 6 and max(got) + 2 <= CS.STORE_FIRST
    CS._BY_MESH.clear()


def test_ring_pieces_and_snap_codes_match_the_recorded_values():
    """[M argdiff mock .46, relpf/pone/trace/runs/g0m_ad2]: chunk 5120 on 4x8 (32 chips, 160 rows a chip)"""
    c = CS.ctx_of(10240, 5120)
    assert CS.ring_pieces(c, 160, 32) == [128, 0, 32, 0, 32, 160] + [0] * 6
    c = CS.ctx_of(128000, 5120)
    assert CS.ring_pieces(c, 160, 32) == [128, 64, 32, 0, 96, 96, 96, 0, 64] + [0] * 3
    assert CS.snap_codes(CS.ctx_of(10240, 5120), 160)[0] == 2692767808
    assert CS.snap_codes(CS.ctx_of(5120, 5120), 160)[0] == 536912000
    assert CS.snap_codes(CS.ctx_of(128000, 5120), 160)[0] == 536912000
    assert CS.snap_codes(CS.ctx_of(128000, 5120), 160)[1] == 31 * 0x01010101
    # 1024 chunks (32 rows a chip): the last 128 rows on chips 28..31
    rrp, cp = CS.snap_codes(CS.ctx_of(4096, 1024), 32)
    assert [(cp >> (8 * b)) & 0xFF for b in range(4)] == [28, 29, 30, 31]
    # [M argdiff g0m_ad8, 1024 (replicated bf16 window: owners "local")]: rrp at 1024 / 2048 recorded 1614815232 / 2692767808
    assert CS.snap_codes(CS.ctx_of(1024, 1024), 32, owned=False) == [1614815232, 0xFEFEFEFE]
    assert CS.snap_codes(CS.ctx_of(2048, 1024), 32, owned=False)[0] == 2692767808
    # (1024: the last 192 rows span 6 chips, > RING_PIECES: the fused write is not this size's path; refused loudly)
    with pytest.raises(ValueError, match="ring pieces: 6 > 4"):
        CS.ring_pieces(CS.ctx_of(4096, 1024), 32, 32)


def test_carry_slots_read_the_same_rows_as_the_direct_slices():
    """attention._ring_carry: the direct path slices the ring at (start - 128) mod 192 (one or two slices by class);
    the indirect one reads two 64-row pages runs at carry_slots: same rows, in order, never across the wrap"""
    for start in range(128, 40 * 192, 64):
        a, b = CS.carry_slots(CS.ctx_of(start, 5120))
        assert a + 64 <= CS.RING and b + 64 <= CS.RING
        rows = [(a + i) for i in range(64)] + [(b + i) for i in range(64)]
        assert rows == [p % CS.RING for p in range(start - 128, start)]
    assert {tuple(CS.carry_slots(CS.ctx_of(s, 5120))) for s in (10240, 15360, 128000)} == {(128, 0), (64, 128), (0, 64)}


def test_pow2_ratio():
    assert CS.pow2_ratio(10240, 10240) == 0 and CS.pow2_ratio(10240, 5120) == 1 and CS.pow2_ratio(10240, 2560) == 2
    assert CS.pow2_ratio(0, 0) == 0 and CS.pow2_ratio(5120, 0) is None and CS.pow2_ratio(0, 64) is None
    assert CS.pow2_ratio(10240, 3413) is None and CS.pow2_ratio(15360, 5120) is None  # (x3: not a power of two)
    for S in (0, 1024, 5120, 131072):  # RoPE s0 = (start // 32) * wt, start = S / 2^k: (S >> (5 + k)) * wt
        for k in (0, 1, 2):
            start = S >> k
            assert CS.pow2_ratio(S, start) == (k if S else 0)
            assert ((S >> (5 + k)) * 16) == (start // 32) * 16


def test_indirect_values_with_kerns_ind(monkeypatch):
    """chunk_scalars.indirect_values + kern's tt/indirect.py (loaded as one package, a fake ttnn): words filled per chunk,
    Ind values only when the table holds exactly the call's host values"""
    import importlib

    tt_dir = os.path.join(os.path.dirname(__file__), "..", "tt")
    if not os.path.exists(os.path.join(tt_dir, "indirect.py")):
        pytest.skip("kern's tt/indirect.py not in this tree")
    pkg = types.ModuleType("ptt")
    pkg.__path__ = [tt_dir]
    monkeypatch.setitem(sys.modules, "ptt", pkg)
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn(log))
    CSP = importlib.import_module("ptt.chunk_scalars")
    IND = importlib.import_module("ptt.indirect")
    monkeypatch.setenv("PONE_P_TRACE", "1")
    mesh = object()
    cs = CSP.instance(mesh)
    assert IND.table(mesh) is cs.table  # (registered at construction)
    fn = lambda c: CSP.ring_pieces(c, 160, 32)  # noqa: E731
    monkeypatch.delenv("PONE_P_IND_FABRIC", raising=False)
    cs.begin_chunk(10240, 5120)
    assert CSP.indirect_values(mesh, "ring_pieces", fn, CSP.ring_pieces(cs.ctx, 160, 32)) is None  # (flag off)
    monkeypatch.setenv("PONE_P_IND_FABRIC", "1")
    host = CSP.ring_pieces(cs.ctx, 160, 32)
    assert CSP.indirect_values(mesh, "ring_pieces", fn, host) is None  # (first ask: registered, not yet written)
    cs.begin_chunk(128000, 5120)
    host = CSP.ring_pieces(cs.ctx, 160, 32)
    iv = CSP.indirect_values(mesh, "ring_pieces", fn, host)
    assert [v.value(cs.words) for v in iv] == host and iv[0].word == CSP.P_FREE
    assert CSP.indirect_values(mesh, "ring_pieces", fn, [0] * 12) is None  # (the table holds other values: direct)
    # a context a function refuses (snap codes of a partial chunk: the snapshot is not all this chunk's) fills zeros
    snap = lambda c: CSP.snap_codes(c, 32)  # noqa: E731
    assert CSP.indirect_values(mesh, "snap_codes", snap, [1, 2]) is None  # (registers the words)
    cs.begin_chunk(4096, 1024, end=4100)
    b = CSP.P_FREE + 12
    assert cs.words[b : b + 2] == [0, 0] and cs.words[0] == 4096
    CSP._BY_MESH.clear()


def test_attach_store_fills_words_32_63(monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn(log))
    monkeypatch.setenv("PONE_P_TRACE", "1")
    CS._BY_MESH.clear()
    cs = CS.instance(object())
    cs.attach_store(lambda c: [c["start"] // 2] + [7] * 31)
    w = cs.begin_chunk(10240, 5120)
    assert w[CS.STORE_FIRST] == 5120 and w[CS.STORE_FIRST + 1 : CS.STORE_END] == [7] * 31 and w[0] == 10240
    w = cs.begin_chunk(15360, 5120, store_words=[1] * 32)  # (explicit words win)
    assert w[CS.STORE_FIRST : CS.STORE_END] == [1] * 32
    cs.attach_store(None)
    assert cs.begin_chunk(20480, 5120)[CS.STORE_FIRST : CS.STORE_END] == [0] * 32
    CS._BY_MESH.clear()


def test_start_ind(monkeypatch):
    import importlib

    tt_dir = os.path.join(os.path.dirname(__file__), "..", "tt")
    if not os.path.exists(os.path.join(tt_dir, "indirect.py")):
        pytest.skip("kern's tt/indirect.py not in this tree")
    pkg = types.ModuleType("ptt2")
    pkg.__path__ = [tt_dir]
    monkeypatch.setitem(sys.modules, "ptt2", pkg)
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn([]))
    CSP = importlib.import_module("ptt2.chunk_scalars")
    mesh = object()
    monkeypatch.delenv("PONE_P_TRACE", raising=False)
    monkeypatch.delenv("PONE_P_INDIRECT", raising=False)
    assert CSP.start_ind(mesh, 10240, 5, 2, 640) is None  # (off)
    monkeypatch.setenv("PONE_P_TRACE", "1")
    cs = CSP.instance(mesh)
    cs.begin_chunk(128000, 5120)
    v = CSP.start_ind(mesh, 64000, 0, 1, 64000)  # (compressor RoPE rows, ratio 2: g0 = S / 2)
    assert (v.word, v.shift, v.mul) == (0, 1, 1) and v.value(cs.words) == 64000
    v = CSP.start_ind(mesh, 128000, 5, 2, 8000)  # (RoPE rows, width 64: (S // 32) x 2)
    assert (v.word, v.shift, v.mul) == (0, 5, 2)
    assert CSP.start_ind(mesh, 3000, 0, 1, 3000) is None  # (not a chunk position: direct)
    with pytest.raises(AssertionError):
        CSP.start_ind(mesh, 64000, 0, 1, 64001)
    CSP._BY_MESH.clear()
