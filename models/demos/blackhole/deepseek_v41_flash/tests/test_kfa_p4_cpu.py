# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of DSV41_KF_ATTN_P4 (tt/kf_attn_p4.py), no device: ttnn is replaced by a recorder, so the stock programs
(ol_idx.idx_qpost + pf_fp4.fp4_fused, ol_idx.key_rows + ol_kappend.key_append) and the fused ones are built as descriptors and compared:
the flag and the fallback gates; every kernel of the fused program is the stock kernel source with the stock compile-time arguments up to
the CB renumbering and the stock compute config; every CB a kernel names exists on its cores with the stock size and format; no CB index
or RISC is used twice on a core; the core-to-core hand-over (row-major index -> NOC x / y tables, slot, page) covers every tile once.
Run: pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_kfa_p4_cpu.py
"""

import os
import sys
import types
from collections import defaultdict

import pytest

# ---- ttnn recorder --------------------------------------------------------------------------------------------------------------


class _O:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class CoreCoord:
    def __init__(self, x, y):
        self.x, self.y = int(x), int(y)


class CoreRange:
    def __init__(self, a, b):
        self.a, self.b = a, b


class CoreRangeSet:
    def __init__(self, ranges):
        self.ranges = list(ranges)

    def cores(self):
        return {(x, y) for r in self.ranges for y in range(r.a.y, r.b.y + 1) for x in range(r.a.x, r.b.x + 1)}


class Tensor:
    _addr = 0x1000

    def __init__(self, shape, dtype, layout, md, mc):
        self.shape, self.dtype, self.layout, self._md, self._mc = [int(s) for s in shape], dtype, layout, md, mc
        Tensor._addr += 0x10000
        self.addr = Tensor._addr

    def device(self):
        return self._md

    def memory_config(self):
        return self._mc

    def buffer_address(self):
        return self.addr


class Device:
    def __init__(self, gx=12, gy=10, broken=False):
        self.gx, self.gy, self.broken = gx, gy, broken

    def compute_with_storage_grid_size(self):
        return _O(x=self.gx, y=self.gy)

    def worker_core_from_logical_core(self, c):
        # Blackhole-like translated coordinates: a column jump after x = 6, rows from y = 2
        x = c.x + 1 if c.x < 7 else c.x + 3
        y = c.y + 2 + (1 if (self.broken and c.x == 5 and c.y >= 3) else 0)
        return CoreCoord(x, y)


def _mc(bt, sharded=False):
    return _O(buffer_type=bt, is_sharded=lambda: sharded)


PROGS = []


def _generic_op(io, prog):
    PROGS.append(prog)
    return io[-1]


def _num_cores_to_crs(n, grid, row_wise=True):
    return CoreRangeSet(
        [CoreRange(CoreCoord(i % grid.x, i // grid.x), CoreCoord(i % grid.x, i // grid.x)) for i in range(n)]
    )


def _crs_to_cores(crs, row_wise=True):
    return [CoreCoord(x, y) for (x, y) in sorted(crs.cores(), key=lambda c: (c[1], c[0]))]


def _make_ttnn():
    t = types.ModuleType("ttnn")
    t.bfloat16, t.bfloat8_b, t.uint32, t.int32, t.float32 = "bf16", "bfp8_b", "u32", "i32", "f32"
    t.TILE_LAYOUT, t.ROW_MAJOR_LAYOUT = "TILE", "RM"
    t.BufferType = _O(L1="L1", DRAM="DRAM")
    t.L1_MEMORY_CONFIG, t.DRAM_MEMORY_CONFIG = _mc("L1"), _mc("DRAM")
    t.MathFidelity = _O(HiFi4="HiFi4")
    t.CoreCoord, t.CoreRange, t.CoreRangeSet = CoreCoord, CoreRange, CoreRangeSet
    t.Shape = lambda s: list(s)
    t.KernelDescriptor = type("KernelDescriptor", (_O,), {"SourceType": _O(FILE_PATH="file")})
    t.CBDescriptor = type("CBDescriptor", (_O,), {})
    t.CBFormatDescriptor = type("CBFormatDescriptor", (_O,), {})
    t.SemaphoreDescriptor = type("SemaphoreDescriptor", (_O,), {})
    t.ProgramDescriptor = type("ProgramDescriptor", (_O,), {})
    t.ReaderConfigDescriptor = lambda: _O(kind="reader")
    t.WriterConfigDescriptor = lambda: _O(kind="writer")
    t.ComputeConfigDescriptor = lambda **kw: _O(kind="compute", **kw)
    t.RuntimeArgs = lambda: defaultdict(dict)
    t.TensorAccessorArgs = lambda x: _O(
        get_compile_time_args=lambda: [7 if x.memory_config().buffer_type == "L1" else 3]
    )
    t.allocate_tensor_on_device = lambda shape, dt, lay, md, mc: Tensor(shape, dt, lay, md, mc)
    t.generic_op = _generic_op
    t.deallocate = lambda x: None
    t.num_cores_to_corerangeset = _num_cores_to_crs
    t.corerange_to_cores = _crs_to_cores
    return t


@pytest.fixture()
def P4(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", _make_ttnn())
    for m in list(sys.modules):
        if m.startswith("models.demos.blackhole.deepseek_v41_flash.tt."):
            monkeypatch.delitem(sys.modules, m)
    for k, v in CAT.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("DSV41_OL_ZONES", raising=False)
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_p4

    PROGS.clear()
    kf_attn_p4._LOGGED.clear()
    return kf_attn_p4


# the flags of the catalog env (decode_opt/rel10/kf_attn/inputs/cat_b8.list) the two chains read
CAT = {
    "DSV41_OL_QPOST": "1",
    "DSV41_OL_QPOST2": "1",
    "DSV41_OL_QL1": "1",
    "DSV41_FP4_NB1": "1",
    "DSV41_OL_KEYROWS": "1",
    "DSV41_KAPPEND": "1",
}

# ---- descriptor helpers ------------------------------------------------------------------------------------------------------


def _name(k):
    return os.path.basename(k.kernel_source)


def _cbs(prog):
    """{(cb index, core): (total, page, format)} and the duplicates"""
    m, dup = {}, []
    for cb in prog.cbs:
        for f in cb.format_descriptors:
            for c in cb.core_ranges.cores():
                key = (f.buffer_index, c)
                if key in m:
                    dup.append(key)
                m[key] = (cb.total_size, f.page_size, f.data_format)
    return m, dup


def _check_program(prog):
    """no CB index twice on a core, at most one reader / writer / compute kernel per core"""
    _, dup = _cbs(prog)
    assert not dup, dup
    seen = set()
    for k in prog.kernels:
        for c in k.core_ranges.cores():
            key = (k.config.kind, c)
            assert key not in seen, key
            seen.add(key)


def _kmap(prog):
    return {_name(k) + ("#" + k.config.kind if _name(k).startswith("fp4n") else ""): k for k in prog.kernels}


def _check_cb_use(prog, kern, cb_args, ref_prog, ref_kern, ref_args, cbmap):
    """the CBs the fused kernel names exist on all its cores with the size / page / format of the stock CB they replace"""
    m, _ = _cbs(prog)
    rm, _ = _cbs(ref_prog)
    rc = next(iter(ref_kern.core_ranges.cores()))
    for i, ri in zip(cb_args, ref_args):
        fi, rfi = kern.compile_time_args[i], ref_kern.compile_time_args[ri]
        assert fi == cbmap[rfi], (_name(kern), i, fi, rfi)
        for c in kern.core_ranges.cores():
            assert (fi, c) in m, (_name(kern), fi, c)
            assert m[(fi, c)] == rm[(rfi, rc)], (_name(kern), fi, m[(fi, c)], rm[(rfi, rc)])


def _defs(k):
    return dict(k.defines)


# ---- tests -------------------------------------------------------------------------------------------------------------------


def test_flag_default_off(P4, monkeypatch):
    monkeypatch.delenv("DSV41_KF_ATTN_P4", raising=False)
    assert not P4.enabled()
    monkeypatch.setenv("DSV41_KF_ATTN_P4", "1")
    assert P4.enabled()
    monkeypatch.setenv("DSV41_KF_ATTN_P4", "0")
    assert not P4.enabled()


def _qin(md, R, qlin_l1=True):
    ttnn = sys.modules["ttnn"]
    qlin = Tensor(
        [1, 1, R, 4096],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        md,
        ttnn.L1_MEMORY_CONFIG if qlin_l1 else ttnn.DRAM_MEMORY_CONFIG,
    )
    C = Tensor([R, 1, 1, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    S = Tensor([R, 1, 1, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    return qlin, C, S


@pytest.mark.parametrize(
    "R,grid,nblk",
    [(4, (12, 10), 1), (6, (12, 10), 1), (8, (12, 10), 1), (12, (12, 10), 1), (16, (12, 10), 2), (16, (13, 10), 1)],
)
def test_qpost_fp4_layout(P4, R, grid, nblk):
    md = Device(*grid)
    assert P4.qpost_fp4_reason(*_qin(md, R), R) is None
    got, qc, fc = P4.qpost_fp4_layout(R * 4, *grid)
    assert got == nblk and len(qc) == R * 4 and len(fc) == R * 4 // nblk and not set(qc) & set(fc)


def test_qpost_fp4_gates(P4, monkeypatch):
    md = Device()
    assert P4.qpost_fp4_reason(*_qin(md, 17), 17) is not None  # qpost_ok: R <= 16
    assert P4.qpost_fp4_reason(*_qin(Device(4, 4), 8), 8) is not None  # 32 + 32 cores on 16
    assert P4.qpost_fp4_reason(*_qin(Device(broken=True), 8), 8) is not None  # NOC tables do not describe the grid
    monkeypatch.setenv("DSV41_FP4_NB1", "0")
    assert P4.qpost_fp4_reason(*_qin(md, 8), 8) is not None
    monkeypatch.setenv("DSV41_FP4_NB1", "1")
    monkeypatch.setenv("DSV41_PFA_FP4_CORES", "16")
    assert P4.qpost_fp4_reason(*_qin(md, 8), 8) is not None
    monkeypatch.delenv("DSV41_PFA_FP4_CORES")
    PROGS.clear()
    assert P4.qpost_fp4(*_qin(Device(4, 4), 8), 8, out_l1=True) is None and not PROGS  # fallback: nothing built
    assert len(P4._LOGGED) == 1
    P4.qpost_fp4(*_qin(Device(4, 4), 8), 8, out_l1=True)
    assert len(P4._LOGGED) == 1  # logged once per reason


@pytest.mark.parametrize("R,grid", [(4, (12, 10)), (8, (12, 10)), (12, (12, 10)), (16, (12, 10))])
@pytest.mark.parametrize("v2", ["0", "1"])
def test_qpost_fp4_matches_stock(P4, monkeypatch, R, grid, v2):
    monkeypatch.setenv("DSV41_OL_QPOST2", v2)
    from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx, pf_fp4

    md = Device(*grid)
    qlin, C, S = _qin(md, R)
    q = ol_idx.idx_qpost(qlin, C, S, R, out_l1=True)
    pf_fp4.fp4_fused(q, out_l1=True)
    sq, sf = PROGS[0], PROGS[1]
    out = P4.qpost_fp4(qlin, C, S, R, out_l1=True)
    assert out is not None and out.shape == [R, 1, 32, 128] and out.memory_config().buffer_type == "L1"
    fz = PROGS[2]
    _check_program(fz)
    sqk, sfk, fk = _kmap(sq), _kmap(sf), _kmap(fz)
    vv = "2" if v2 == "1" else ""
    assert set(fk) == {
        f"qpost{vv}_reader.cpp",
        "qpost_writer.cpp",
        f"qpost{vv}_compute.cpp",
        "fp4n_reader.cpp#reader",
        "fp4n_writer.cpp#writer",
        "fp4n_compute.cpp#compute",
    }
    qmap = {i: i for i in range(9)}
    fmap = {i: P4.F_X + i for i in range(7)}
    # qpost side: reader and compute are the stock kernels with the stock arguments and config
    for nm in (f"qpost{vv}_reader.cpp", f"qpost{vv}_compute.cpp"):
        assert fk[nm].compile_time_args == sqk[nm].compile_time_args
        assert fk[nm].common_runtime_args == sqk[nm].common_runtime_args
        assert vars(fk[nm].config) == vars(sqk[nm].config)
        assert fk[nm].core_ranges.cores() == sqk[nm].core_ranges.cores()
    _check_cb_use(
        fz,
        fk[f"qpost{vv}_compute.cpp"],
        [0, 1, 2, 4, 5, 7],
        sq,
        sqk[f"qpost{vv}_compute.cpp"],
        [0, 1, 2, 4, 5, 7],
        qmap,
    )
    _check_cb_use(
        fz, fk[f"qpost{vv}_reader.cpp"], [0, 1, 3, 4, 5], sq, sqk[f"qpost{vv}_reader.cpp"], [0, 1, 3, 4, 5], qmap
    )
    assert (
        fk["fp4n_compute.cpp#compute"].config.fp32_dest_acc_en
        and not fk[f"qpost{vv}_compute.cpp"].config.fp32_dest_acc_en
    )
    # fp4 side: the stock fp4n kernels, CBs moved by 16, the stock compute config
    assert vars(fk["fp4n_compute.cpp#compute"].config) == vars(sfk["fp4n_compute.cpp#compute"].config)
    _check_cb_use(fz, fk["fp4n_compute.cpp#compute"], range(7), sf, sfk["fp4n_compute.cpp#compute"], range(7), fmap)
    assert (
        fk["fp4n_compute.cpp#compute"].compile_time_args[7] == sfk["fp4n_compute.cpp#compute"].compile_time_args[7] == 1
    )
    _check_cb_use(fz, fk["fp4n_reader.cpp#reader"], [0, 1], sf, sfk["fp4n_reader.cpp#reader"], [0, 1], fmap)
    _check_cb_use(fz, fk["fp4n_writer.cpp#writer"], [0], sf, sfk["fp4n_writer.cpp#writer"], [0], fmap)
    assert fk["fp4n_writer.cpp#writer"].compile_time_args[1:] == sfk["fp4n_writer.cpp#writer"].compile_time_args[1:]
    # hand-over: the qpost output CB is the stock one; the fp4 input CB and the semaphore are on both core sets
    qcores = fk["qpost_writer.cpp"].core_ranges.cores()
    fcores = fk["fp4n_reader.cpp#reader"].core_ranges.cores()
    assert not qcores & fcores
    m, _ = _cbs(fz)
    assert all((P4.F_X, c) in m for c in qcores | fcores)
    assert fz.semaphores[0].core_ranges.cores() == qcores | fcores
    wq = fk["qpost_writer.cpp"]
    cbo, cbx4, sem, NT, NBLK = wq.compile_time_args
    assert cbo == sqk[f"qpost{vv}_compute.cpp"].compile_time_args[2] and cbx4 == P4.F_X and sem == fz.semaphores[0].id
    assert _defs(wq).get("KFA_P4") == "1"
    rd = fk["fp4n_reader.cpp#reader"]
    assert (
        _defs(rd).get("KFA_P4_SEMX") == "1" and int(_defs(rd)["KFA_P4_NBLK"]) == NBLK and rd.compile_time_args[3] == sem
    )
    assert (
        int(_defs(fk["fp4n_writer.cpp#writer"])["KFA_P4_NBLK"])
        == NBLK
        == int(_defs(fk["fp4n_compute.cpp#compute"])["KFA_P4_NBLK"])
    )
    # x4 CB holds the NBLK tiles a fp4 core receives
    assert m[(P4.F_X, next(iter(fcores)))][0] >= NBLK * 2048
    # emulate the addressing of qpost_writer.cpp (KFA_P4) and fp4n_writer.cpp (KFA_P4_NBLK)
    gx = grid[0]
    com = wq.common_runtime_args
    assert com[1] == gx and len(com) == 2 + grid[0] + grid[1]
    phys_to_logical = {}
    for x, y in fcores:
        p = md.worker_core_from_logical_core(CoreCoord(x, y))
        phys_to_logical[(p.x, p.y)] = (x, y)
    landed = defaultdict(set)
    for x, y in qcores:
        t = y * gx + x
        b = NT + t // NBLK
        nx, ny = com[2 + b % gx], com[2 + gx + b // gx]
        tgt = phys_to_logical[(nx, ny)]
        assert tgt[1] * gx + tgt[0] == b
        landed[tgt].add(t % NBLK)
        # the fp4 core writes block (idx - nt) * NBLK + slot: page t
        wcom = fk["fp4n_writer.cpp#writer"].common_runtime_args
        assert wcom[0] == out.buffer_address() and wcom[1] == gx and wcom[2] == NT
        assert (b - wcom[2]) * NBLK + t % NBLK == t
    assert NT == R * 4 and len(qcores) == NT
    assert all(v == set(range(NBLK)) for v in landed.values()) and set(landed) == fcores
    # program hash: own tag, differs from both stock programs
    assert fz.custom_program_hash >> 40 == 0x0A7
    assert fz.custom_program_hash not in (sq.custom_program_hash, sf.custom_program_hash)


def _kin(md, U, n):
    ttnn = sys.modules["ttnn"]
    k = Tensor([1, 1, U * n, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    kcfg = _mc("L1", sharded=True)
    kc = Tensor([U, 1, 4096, 128], ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    kh = Tensor([U, 1, 1024, 128], ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    ents = [Tensor([U], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG) for _ in range(n)]
    eh = [Tensor([U], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG) for _ in range(n)]
    return k, kcfg, kc, kh, ents, eh


def test_keyrows_append_gates(P4, monkeypatch):
    md = Device()
    k, kcfg, kc, kh, e, eh = _kin(md, 2, 4)
    assert P4.keyrows_append_reason(k, 2, 4, kcfg, kc, kh, e, eh) is None
    assert P4.keyrows_append_reason(*_kin(md, 4, 6)[:1], 4, 6, *_kin(md, 4, 6)[1:]) is not None  # U * n = 24 > 16
    k3, kcfg3, kc3, kh3, e3, eh3 = _kin(Device(12, 2), 2, 4)
    assert P4.keyrows_append_reason(k3, 2, 4, kcfg3, kc3, kh3, e3, eh3) is not None  # no row 2
    assert P4.keyrows_append_reason(k, 2, 4, kcfg, kc, kh, e[:3], eh) is not None
    monkeypatch.setenv("DSV41_KAPPEND", "0")
    assert P4.keyrows_append_reason(k, 2, 4, kcfg, kc, kh, e, eh) is not None
    PROGS.clear()
    assert P4.keyrows_append(k, 2, 4, kcfg, kc, kh, e, eh) is False and not PROGS


@pytest.mark.parametrize("U,n", [(1, 4), (2, 4), (4, 4), (1, 6), (2, 6), (8, 2)])
def test_keyrows_append_matches_stock(P4, U, n):
    from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx, ol_kappend

    md = Device()
    k, kcfg, kc, kh, ents, eh = _kin(md, U, n)
    kjs = ol_idx.key_rows(k, U, n, kcfg)
    ol_kappend.key_append(kjs, kc, kh, ents, eh, U, n)
    skr, ska = PROGS[0], PROGS[1]
    assert P4.keyrows_append(k, U, n, kcfg, kc, kh, ents, eh) is True
    fz = PROGS[2]
    _check_program(fz)
    sk, ak, fk = _kmap(skr), _kmap(ska), _kmap(fz)
    kmap = {i: P4.K_X + i for i in range(8)}
    imap = {i: i for i in range(8)}
    # key-append side: the stock kernels, arguments, configs and cores; the reader also waits for the key-rows cores
    for nm in ("ka_reader.cpp", "ka_writer.cpp", "ka_compute.cpp"):
        assert fk[nm].compile_time_args == ak[nm].compile_time_args, nm
        assert vars(fk[nm].config) == vars(ak[nm].config), nm
        assert fk[nm].core_ranges.cores() == ak[nm].core_ranges.cores(), nm
    # the stock reader's shard addresses are the stock key_rows outputs; the fused ones are the fused outputs: same layout
    sc, fc = ak["ka_reader.cpp"].common_runtime_args, fk["ka_reader.cpp"].common_runtime_args
    assert len(sc) == len(fc) and sc[:2] == fc[:2] and sc[2 + n :] == fc[2 + n :]
    _check_cb_use(fz, fk["ka_compute.cpp"], range(4), ska, ak["ka_compute.cpp"], range(4), imap)
    _check_cb_use(fz, fk["ka_reader.cpp"], range(6), ska, ak["ka_reader.cpp"], range(6), imap)
    _check_cb_use(fz, fk["ka_writer.cpp"], range(3), ska, ak["ka_writer.cpp"], range(3), imap)
    # key-rows side: stock kernels, CBs moved by 16, stock compute config
    assert vars(fk["fp4n_compute.cpp#compute"].config) == vars(sk["fp4n_compute.cpp#compute"].config)
    _check_cb_use(fz, fk["fp4n_compute.cpp#compute"], range(7), skr, sk["fp4n_compute.cpp#compute"], range(7), kmap)
    _check_cb_use(fz, fk["fp4n_reader.cpp#reader"], [0, 1], skr, sk["fp4n_reader.cpp#reader"], [0, 1], kmap)
    _check_cb_use(fz, fk["keyrows_writer.cpp"], [0, 1], skr, sk["keyrows_writer.cpp"], [0, 1], kmap)
    assert fk["keyrows_writer.cpp"].compile_time_args[2:] == sk["keyrows_writer.cpp"].compile_time_args[2:] == [U, n]
    assert fk["fp4n_reader.cpp#reader"].compile_time_args[2:] == sk["fp4n_reader.cpp#reader"].compile_time_args[2:]
    kr = fk["keyrows_writer.cpp"].core_ranges.cores()
    ka = fk["ka_reader.cpp"].core_ranges.cores()
    assert not kr & ka and len(kr) == P4.KR_N
    assert fz.semaphores[0].core_ranges.cores() == kr | ka
    # emulate keyrows_writer.cpp (KFA_P4): column index from the base, the semaphore targets = every key-append core
    gx = md.gx
    wc = fk["keyrows_writer.cpp"].common_runtime_args
    N2U = n + 2 * U
    assert wc[N2U] == gx and len(wc) == N2U + 2 + 2 * U
    base = wc[N2U + 1]
    assert sorted(y * gx + x - base for x, y in kr) == list(range(P4.KR_N))
    rc = fk["fp4n_reader.cpp#reader"].common_runtime_args
    assert rc[1] == gx and rc[2] == base and _defs(fk["fp4n_reader.cpp#reader"]).get("KFA_P4") == "1"
    assert "KFA_P4_SEMX" not in _defs(fk["fp4n_reader.cpp#reader"])
    targets = {(wc[n + 2 * u], wc[n + 2 * u + 1]) for u in range(U)} | {
        (wc[N2U + 2 + 2 * u], wc[N2U + 3 + 2 * u]) for u in range(U)
    }
    phys = {(p.x, p.y) for p in (md.worker_core_from_logical_core(CoreCoord(x, y)) for x, y in ka)}
    assert targets == phys
    # the shard cores the writer fills are the stock ones (same as the stock writer's)
    assert wc[n:N2U] == sk["keyrows_writer.cpp"].common_runtime_args[n:N2U]
    d = _defs(fk["ka_reader.cpp"])
    assert int(d["KFA_P4_NKR"]) == len(kr) and int(d["KFA_P4_SEM"]) == fz.semaphores[0].id
    assert int(_defs(fk["keyrows_writer.cpp"])["KFA_P4_SEM"]) == fz.semaphores[0].id
    assert fz.custom_program_hash >> 40 == 0x0A8
    assert fz.custom_program_hash not in (skr.custom_program_hash, ska.custom_program_hash)


def test_kernel_sources_carry_the_defines():
    kd = os.path.join(os.path.dirname(__file__), "..", "tt", "ol_kernels")
    need = {
        "qpost_writer.cpp": ["KFA_P4"],
        "fp4n_reader.cpp": ["KFA_P4_SEMX", "KFA_P4_NBLK", "KFA_P4"],
        "fp4n_writer.cpp": ["KFA_P4_NBLK"],
        "fp4n_compute.cpp": ["KFA_P4_NBLK"],
        "keyrows_writer.cpp": ["KFA_P4", "KFA_P4_SEM"],
        "ka_reader.cpp": ["KFA_P4", "KFA_P4_SEM", "KFA_P4_NKR"],
    }
    for f, ds in need.items():
        src = open(os.path.join(kd, f)).read()
        for d in ds:
            assert d in src, (f, d)


def test_call_sites_gated():
    src = open(os.path.join(os.path.dirname(__file__), "..", "tt", "spec_paged.py")).read()
    assert "_P4.enabled() and ol_idx.qpost_ok" in src and "_P4.qpost_fp4(" in src
    assert "if self.fp4_q and not fp4_done:" in src
    assert "if _P4.enabled():" in src and "_P4.keyrows_append(" in src
