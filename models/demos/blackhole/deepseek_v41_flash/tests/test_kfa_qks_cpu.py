# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of DSV41_KF_ATTN_QKS (tt/kf_attn_qks.py), no device: the flag gate, the core layout per T on a mocked grid (SDPA
cores in their stock place, no core with two kernels on one RISC, KV split as large as fits) and the slab hazard bounds of the
fused sparse-SDPA reader against the index rows of paged_kv_step_split.cpp (every entry that names a pool row the program writes
must lie inside the bounds). Run: pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_kfa_qks_cpu.py
"""

import importlib.util
import random
import sys
import types

import pytest

if (
    "ttnn" not in sys.modules and importlib.util.find_spec("ttnn") is None
):  # (the chooser needs no ttnn; sdpa2 imports it at module level)
    sys.modules["ttnn"] = types.ModuleType("ttnn")

from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_qks as K  # noqa: E402

# the catalog env of the served B = 4 / 8 / 16 (decode_opt/rel10/kf_attn/inputs/cat_b*.list), the flags the layout reads
CAT = {
    "DSV41_L4_QKH": "1",
    "DSV41_L4_KVSPLIT": "8",
    "DSV41_KVSTEP_SPLIT": "4",
    "DSV41_L4_RANGES": "1",
    "DSV41_SDPA2_NORTA": "1",
}
# T -> (upc, upr, nsplit) expected on the 12 x 10 grid; T = 24 does not fit (sdpa2 alone takes all 120 cores)
EXPECT_12x10 = {4: (2, 2, 8), 6: (3, 2, 8), 8: (4, 2, 8), 12: (4, 2, 4), 16: (8, 4, 2), 24: None}


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("DSV41_KF_ATTN_QKS", raising=False)
    assert not K.enabled()
    monkeypatch.setenv("DSV41_KF_ATTN_QKS", "1")
    assert K.enabled()
    monkeypatch.setenv("DSV41_KF_ATTN_QKS", "0")
    assert not K.enabled()


def _check(lay, gx, gy, T, split, topk):
    G, s2, w = K.s2_cores(gx, gy, T, split, CAT)
    assert lay["s2"] == s2 and lay["G"] == G and lay["w"] == w
    allc = {(x, y) for y in range(gy) for x in range(gx)}
    s2s, ca, cb, kv = set(lay["s2"]), set(lay["ca"]), set(lay["cb"]), set(lay["kv"])
    assert s2s <= allc and ca <= allc and cb <= allc and kv <= allc
    assert len(kv) == len(lay["kv"]) == T * lay["nsplit"]
    assert len(ca) == len(lay["ca"]) == 14 * -(-T // lay["upc"]) and len(cb) == len(lay["cb"]) == 2 * -(
        -T // lay["upr"]
    )
    # the SDPA cores run reader + writer + compute, the rope cores too: nothing else on them; KV (BRISC) may share a copy core (NCRISC)
    assert not (s2s & (ca | cb | kv)) and not (cb & (ca | kv))
    assert lay["upc"] <= 8 and lay["upr"] <= 8 and lay["nsplit"] in (2, 4, 8) and topk % (16 * lay["nsplit"]) == 0
    # the multicast rectangles cover exactly the SDPA cores, the hub (a KV core) is outside them
    cov = [(x, y) for x0, y0, x1, y1 in lay["rects"] for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    assert sorted(cov) == sorted(s2s) and len(cov) == len(set(cov))
    assert lay["kv"][lay["hub"]] not in s2s
    # sdpa2's NORTA place: core i of the layout at (i % w, i // w) from (0, 0)
    assert all(c == (i % w, i // w) for i, c in enumerate(lay["s2"]))


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16, 24])
@pytest.mark.parametrize("topk", [128, 640])
def test_layout_12x10(T, topk):
    lay, why = K.choose_layout(12, 10, T, T, 5, topk, CAT)
    exp = EXPECT_12x10[T]
    if exp is None:
        assert lay is None and why
        return
    assert lay is not None, why
    assert (lay["upc"], lay["upr"], lay["nsplit"]) == exp
    _check(lay, 12, 10, T, 5, topk)


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16, 24])
def test_layout_13x10(T):
    lay, why = K.choose_layout(13, 10, T, T, 5, 640, CAT)
    if lay is not None:
        _check(lay, 13, 10, T, 5, 640)
    else:
        assert T >= 24, why


def test_layout_gates():
    assert K.choose_layout(12, 10, 8, 4, 5, 640, CAT)[0] is None  # rows != T
    env = dict(CAT, DSV41_L4_KVSPLIT="0", DSV41_KVSTEP_SPLIT="1")
    assert K.choose_layout(12, 10, 8, 8, 5, 640, env)[0] is None  # single-core KV step: not covered (as qkh_kv_step)
    env = dict(CAT, DSV41_L4_RANGES="0")  # row-major SDPA layout over the grid width: two rectangles
    lay, why = K.choose_layout(12, 10, 8, 8, 5, 640, env)
    assert lay is not None, why
    assert len(lay["rects"]) == 2


def test_cb_table():
    lay, _ = K.choose_layout(12, 10, 8, 8, 5, 640, CAT)
    t = K.cb_bytes(lay, 8, 640, 8195, post=True)
    n_sdpa, with_pos, stock = t["sdpa"]
    assert n_sdpa == 40 and with_pos - stock == 64
    assert 400_000 < stock < 420_000  # DESIGN.md section 1: ~409 KB (+8.7 KB post)
    assert sum(v[0] for v in t.values()) == 40 + 28 + 8 + 64 - t["copy+kv"][0]


def _kv_index_row(pos, row, nq, ring, win, topk, ratio, sel, ring_base, page_of):
    """index row of paged_kv_step_split.cpp (closed form): o < nr ring rows, then the selection through the page table"""
    p = max(int(pos[row]), 0)
    user = row // nq
    ring_user = ring_base + user * ring
    nr = min(p + 1, win)
    out = []
    N = (p + 1) // ratio if ratio else 0
    ncomp = topk - win
    cnt = min(N, ncomp) if ratio else 0
    for o in range(topk):
        v = None
        if o < nr:
            v = ring_user + ((p - (nr - 1) + o) % ring)
        elif ratio:
            i = o - nr
            if i < cnt:
                e = sel[row][i] if N > ncomp else i
                if e < N:
                    v = page_of(user, e)
        out.append(v)
    return out


def _written(pos, nq, ring, ring_base, lat, ratio, page_of):
    """pool rows the KV step writes: the ring row of every active row, the latent of every group-completing active row"""
    w = set()
    for r, v in enumerate(pos):
        if v < 0:
            continue
        w.add(ring_base + (r // nq) * ring + (v % ring))
        if lat and ratio and (v + 1) % ratio == 0:
            w.add(page_of(r // nq, v // ratio))
    return w


@pytest.mark.parametrize("ring", [160, 128])  # (128: no spec slack, later rows of a user overwrite slots in the window)
@pytest.mark.parametrize("ratio,lat", [(0, False), (2, False), (1, False), (2, True), (1, True)])
def test_hazard_bounds_cover_written_rows(ratio, lat, ring):
    rnd = random.Random(7 + ratio + 10 * lat + ring)
    win, ring_base = 128, 3000 * 320
    topk = win + (512 if ratio else 0)
    for trial in range(300):
        T, nq = rnd.choice([(4, 4), (6, 6), (8, 4), (12, 6), (16, 4), (24, 6), (8, 2)])
        users = T // nq
        base = [
            rnd.choice([0, 1, 5, 126, 127, 128, 159, 160, 161, 1000, 8000 + rnd.randrange(400)]) for _ in range(users)
        ]
        pos = []
        for u in range(users):
            for j in range(nq):
                pos.append(base[u] + j if rnd.random() > 0.1 else -1)  # some inactive rows
        tables = {u: [rnd.randrange(50) for _ in range(200)] for u in range(users)}
        page_of = (
            lambda u, e: tables[u][(e * max(ratio, 1)) // 128 % 200] * 320
            + 64
            + ((e * max(ratio, 1)) % 128) // max(ratio, 1)
        )
        sel = {}
        for r in range(T):
            N = (max(pos[r], 0) + 1) // ratio if ratio else 0
            sel[r] = sorted(rnd.sample(range(N), min(N, topk - win))) if N > topk - win else list(range(N))
        wr = _written(pos, nq, ring, ring_base, lat, ratio, page_of)
        for tok in range(T):
            row = _kv_index_row(pos, tok, nq, ring, win, topk, ratio, sel, ring_base, page_of)
            lo, nr, hz_lat = K.hazard_bounds(pos, tok, nq, ring, win, lat, max(ratio, 1))
            for o, v in enumerate(row):
                if v is not None and v in wr:
                    inside = (lo <= o < nr) or (hz_lat and o >= nr)
                    assert inside, (trial, tok, o, v, pos, lo, nr, hz_lat)


# ---- the whole fused descriptor, built against a recording mock of ttnn (no device): every core has at most one kernel per RISC,
# CB ids and semaphore ids are unique per core, every semaphore a kernel signals exists on its target cores, the SDPA cores are
# the stock ones, and the stock builders still return their programs unchanged in kind
class _O:
    def __init__(self, *a, **k):
        self.a = a
        self.__dict__.update(k)


def _mock_ttnn(gx, gy):
    m = types.ModuleType("ttnn")
    for n in ("bfloat16", "fp8_e4m3", "int32", "uint32", "float32", "bfloat8_b", "TILE_LAYOUT", "ROW_MAJOR_LAYOUT"):
        setattr(m, n, n)
    m.L1_MEMORY_CONFIG, m.DRAM_MEMORY_CONFIG = "L1", "DRAM"
    m.MathFidelity = types.SimpleNamespace(HiFi4="HiFi4", HiFi2="HiFi2", LoFi="LoFi")
    m.UnpackToDestMode = types.SimpleNamespace(Default=0, UnpackToDestFp32=1)

    class CoreCoord:
        def __init__(self, x, y):
            self.x, self.y = x, y

    class CoreRange:
        def __init__(self, a, b):
            self.a, self.b = a, b

    class CoreRangeSet:
        def __init__(self, ranges):
            self.ranges = list(ranges)

        def cores(self):
            return {(x, y) for r in self.ranges for y in range(r.a.y, r.b.y + 1) for x in range(r.a.x, r.b.x + 1)}

    class KernelDescriptor(_O):
        SourceType = types.SimpleNamespace(FILE_PATH="file")

    class RuntimeArgs(dict):
        def __missing__(self, k):
            self[k] = {}
            return self[k]

    class Tensor:
        _n = [0]

        def __init__(self, shape, dtype, layout, dev, mc="DRAM", addr=None):
            Tensor._n[0] += 1
            self.shape, self.dtype, self.layout, self._dev = list(shape), dtype, layout, dev
            self._addr = addr if addr is not None else 0x10000 * Tensor._n[0]

        def device(self):
            return self._dev

        def buffer_address(self):
            return self._addr

    class Device:
        def compute_with_storage_grid_size(self):
            return CoreCoord(gx, gy)

        def worker_core_from_logical_core(self, c):
            return CoreCoord(c.x + 1 + (2 if c.x >= 7 else 0), c.y + 2)

    m.CoreCoord, m.CoreRange, m.CoreRangeSet, m.KernelDescriptor, m.RuntimeArgs = (
        CoreCoord,
        CoreRange,
        CoreRangeSet,
        KernelDescriptor,
        RuntimeArgs,
    )
    m.CBDescriptor = m.CBFormatDescriptor = m.SemaphoreDescriptor = _O
    m.ReaderConfigDescriptor = lambda: "reader"
    m.WriterConfigDescriptor = lambda: "writer"
    m.ComputeConfigDescriptor = lambda **k: _O(kind="compute", **k)
    m.ProgramDescriptor = lambda **k: _O(**k)
    m.Shape = list
    m.TensorAccessorArgs = lambda t: _O(get_compile_time_args=lambda: [2, 2048])
    m.allocate_tensor_on_device = lambda shape, dt, lay, dev, mc=None: Tensor(shape, dt, lay, dev, mc)
    m.reshape = lambda t, s, p=None: Tensor(s, t.dtype, t.layout, t._dev, addr=t._addr)
    m.init_device_compute_kernel_config = lambda *a, **k: _O(**k)
    m.programs = []
    m.generic_op = lambda io, prog: (m.programs.append((io, prog)), io[-1])[1]
    m.Tensor, m.Device = Tensor, Device
    return m


def _cores_of(crs):
    return crs.cores()


def _riscs(k):
    return (
        {"reader": ("ncrisc",), "writer": ("brisc",)}.get(k.config, ("trisc",))
        if isinstance(k.config, str)
        else ("trisc",)
    )


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16])
@pytest.mark.parametrize("kind", ["w", "c2", "o1"])
def test_fused_descriptor_mock(T, kind, monkeypatch):
    m = _mock_ttnn(12, 10)
    for k in list(sys.modules):
        if k.startswith("models.demos.blackhole.deepseek_v41_flash.tt") or k == "ttnn":
            monkeypatch.delitem(sys.modules, k)
    monkeypatch.setitem(sys.modules, "ttnn", m)
    for k, v in CAT.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("DSV41_QKH_KVFUSE", "1")
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_qks as KQ
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF

    dev = m.Device()
    Tn = m.Tensor
    ratio, has_lat = {"w": (0, False), "c2": (2, False), "o1": (1, True)}[kind]
    topk = 128 + (512 if ratio else 0)
    kvn = Tn([1, 1, T, 512], "bfloat16", "TILE_LAYOUT", dev)
    q = Tn([1, 1, T, 4096], "bfloat16", "TILE_LAYOUT", dev)
    ch, sh, nsh = (Tn([1, T, 1, 512], "bfloat16", "TILE_LAYOUT", dev) for _ in range(3))
    pool = Tn([1, 1, 4000, 512], "fp8_e4m3", "ROW_MAJOR_LAYOUT", dev)
    pos = Tn([T], "int32", "ROW_MAJOR_LAYOUT", dev)
    pt = Tn([2, 8194], "int32", "ROW_MAJOR_LAYOUT", dev)
    ids = Tn([T, 1, 1, 512], "uint32", "ROW_MAJOR_LAYOUT", dev) if ratio else None
    lat = Tn([1, 1, T, 512], "bfloat16", "TILE_LAYOUT", dev) if has_lat else None
    sink = Tn([1, 1, 1, 32], "bfloat16", "ROW_MAJOR_LAYOUT", dev)
    ckc = _O(math_fidelity="HiFi4", math_approx_mode=False, fp32_dest_acc_en=True)
    kvs = dict(
        ring_base=2560, layer_key=5, ratio=ratio, src_off=128, topk_out=topk, ring_rows=160, nq=4 if T % 4 == 0 else 6
    )
    post = dict(c=ch, s=nsh, nh=9, compact=True) if T in (4, 6, 8, 16) else None
    d = QKF.Deferred(kvn, q, ch, sh, T)
    r = KQ.attend(d, pool, lat, pos, pt, ids, kvs, scale=0.04, split=5, ckc=ckc, sink=sink, post=post)
    assert r is not None
    io, prog = m.programs[-1]
    assert r[2] is io[-1]  # the SDPA output is the program's last tensor
    lay, _ = KQ.choose_layout(12, 10, T, T, 5, topk, CAT)
    # one kernel per RISC per core
    use = {}
    for k in prog.kernels:
        for c in _cores_of(k.core_ranges):
            for rs in _riscs(k):
                assert (c, rs) not in use, (c, rs, k.kernel_source, use.get((c, rs)))
                use[(c, rs)] = k.kernel_source
    # CB ids unique per core; semaphore ids unique per core
    cbs, sems = {}, {}
    for cb in prog.cbs:
        for c in _cores_of(cb.core_ranges):
            for f in cb.format_descriptors:
                assert (c, f.buffer_index) not in cbs
                cbs[(c, f.buffer_index)] = cb.total_size
    for s in prog.semaphores:
        for c in _cores_of(s.core_ranges):
            assert (c, s.id) not in sems
            sems[(c, s.id)] = s.initial_value
    s2 = set(lay["s2"])
    G = lay["G"]
    for c in s2:  # merge 0..G, then sem_idx, sem_q, sem_pool, all 0
        assert all(sems.get((c, i)) == 0 for i in range(G + 4))
    hub = lay["kv"][lay["hub"]]
    assert sems[(hub, KQ.SEM_HUB)] == 0 and sems[(hub, KQ.SEM_ONE)] == 1
    # the defines that turn the signals on, on the kernels that must have them
    by_src = {}
    for k in prog.kernels:
        by_src.setdefault(k.kernel_source.rsplit("/", 1)[1], []).append(dict(k.defines or []))
    assert any("S2_QKS" in dd for dd in by_src["s2_reader.cpp"])
    assert any("KVS_S2" in dd and "KVS_QKH" in dd for dd in by_src["paged_kv_step_split.cpp"])
    assert sum("QKH_S2SIG" in dd for dd in by_src["qkh_reader.cpp"]) == 1  # the copy cores only
    assert all("QKH_S2SIG" in dd for dd in by_src["qkh_writer.cpp"])
    assert int(by_src["s2_reader.cpp"][0]["QKS_LAT"]) == int(has_lat and ratio > 0)
    # the SDPA cores hold exactly the SDPA kernels; KV cores never sit on SDPA or rope cores
    for (c, rs), src in use.items():
        if c in s2:
            assert src.split("/")[-1].startswith("s2_")
    # stock builders unchanged in kind: qkh_kv_step and sparse_sdpa_v2 without qks still run one program each
    n0 = len(m.programs)
    out = QKF.qkh_kv_step(QKF.Deferred(kvn, q, ch, sh, T), pool, lat, pos, pt, ids, **kvs)
    assert out is not None and len(m.programs) == n0 + 1
    p_stock = m.programs[-1][1]
    assert not any("KVS_S2" in dict(k.defines or []) for k in p_stock.kernels)
    assert len(p_stock.semaphores) == 1


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16, 24])
@pytest.mark.parametrize("owner", [False, True])
def test_kind_gate(monkeypatch, T, owner):
    """fused at T <= 8 on every layer, at T = 12 only without a latent write (runs/one_qks_s2 timing); 'all' lifts the gate"""
    monkeypatch.delenv("DSV41_KF_ATTN_QKS_GATE", raising=False)
    assert K.kind_ok(T, owner) == (T <= 8 or (T <= 12 and not owner))
    monkeypatch.setenv("DSV41_KF_ATTN_QKS_GATE", "all")
    assert K.kind_ok(T, owner)
    monkeypatch.setenv("DSV41_KF_ATTN_QKS_GATE", "r16")
    assert K.kind_ok(T, owner) == (T <= 8 or (T <= 16 and not owner))
