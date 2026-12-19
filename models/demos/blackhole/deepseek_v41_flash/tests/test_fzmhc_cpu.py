# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of DSV41_FZMHC (tt/mhc_pre.py fzmhc_flags / fz_core_plan, kernels mhc_fz_preader.cpp + mhc_fz_pwriter.cpp), no device:
the flag gate, the projection core plan, kft_fpf's prefetch cores, and a byte-level emulation of the x gather: every 256 B chunk of
every projection core's x tiles and of every collapse+norm core's forwarded x tiles holds the same DRAM bytes (or zeros) as with the
stock FRONT_FAST reader (mhc_proj5_reader.cpp, stock order), each written once. That is the bit-exactness argument of the gather
(the compute kernels and their inputs are otherwise unchanged).
Run: pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_fzmhc_cpu.py
"""

import importlib.util
import sys
from unittest import mock

import pytest

if "ttnn" not in sys.modules and importlib.util.find_spec("ttnn") is None:
    sys.modules["ttnn"] = mock.MagicMock()

from models.demos.blackhole.deepseek_v41_flash.tt import mhc_pre as MP  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_mixes2 import ProjPlan  # noqa: E402

TILE, NT, D = 4096, 160, 5120
GX, GY = 12, 10  # Blackhole compute grid of the served chips
AVAIL = [(cx, cy) for cy in range(GY) for cx in range(4, GX)]
T_ALL = list(range(1, 25))


def _plan(T):
    Ti = 4 if T <= 4 else 8 if T <= 8 else -(-T // 4) * 4
    tg = 4 if Ti >= 8 else 8
    return ProjPlan(Ti, D, GX * GY, tg, T, shared=Ti > 8)


def _nvq(nv, q, TG):
    left = nv - 4 * q
    return (min(left, 4) if left > 0 else 0) if q * 4 < TG else 0


def RO(r):
    return ((r >> 4) << 11) + ((r & 15) << 6)


class L1:
    """256 B chunks of named L1 regions: (core, region, byte offset // 256) -> label; a chunk written twice must get the same label"""

    def __init__(self):
        self.m = {}

    def put(self, core, reg, off, size, label):
        assert off % 256 == 0 and size % 256 == 0, (off, size)
        for i in range(size // 256):
            k = (core, reg, off // 256 + i)
            lab = label(i) if callable(label) else label
            assert self.m.get(k, lab) == lab, ("conflicting writes", k, self.m[k], lab)
            self.m[k] = lab

    def get(self, core, reg, off):
        return self.m[(core, reg, off // 256)]


def _x_label(page, off):
    return lambda i: ("x", page, off + 256 * i)


def _collapse_zero(l1, T, G_cn, gpc):
    QN = -(-T // 4)
    for k in range(32):
        for gi in range(gpc):
            for qg in range(QN, 2 * G_cn):
                l1.put(("c", k), "FX", (gi * G_cn + (qg >> 1)) * TILE + (qg & 1) * 2048, 2048, "0")


def _forward(l1, core, xoff, r, g, j, q, TG, gpc, GG, faces):
    jg = r * 4 + j
    k, gi = divmod(jg, gpc)
    qg = g * (TG >> 2) + q
    dst = (gi * GG + (qg >> 1)) * TILE + (qg & 1) * 2048
    for f in faces:  # 0 = the even face (first KB of the quad half), 1 = the odd face
        for i in range(4):
            l1.put(
                ("c", k), "FX", dst + 1024 * f + 256 * i, 256, l1.get(core, "X", xoff + q * 2048 + 1024 * f + 256 * i)
            )


def emulate_stock(T):
    """mhc_proj5_reader.cpp, FRONT_FAST stock order: core r owns every group"""
    p = _plan(T)
    TG, G, S, TPJ = p.TG, p.G, p.S, p.TPJ
    GG, gpc = (T + 7) // 8, NT // 32
    l1 = L1()
    _collapse_zero(l1, T, GG, gpc)
    logical = {}
    for r in range(S):
        core = ("p", r)
        for g in range(G):
            nv = max(0, min(TG, T - g * TG))
            for j in range(TPJ):
                tb = (g * TPJ + j) * TILE
                for q in range(2):
                    n = _nvq(nv, q, TG)
                    if n == 0:
                        l1.put(core, "X", tb + q * 2048, 2048, "0")
                    elif n < 4:
                        l1.put(core, "X", tb + q * 2048 + n * 256, 1024 - n * 256, "0")
                        l1.put(core, "X", tb + q * 2048 + 1024 + n * 256, 1024 - n * 256, "0")
                for tl in range(nv):
                    page = (g * TG + tl) * NT + r * TPJ + j
                    l1.put(core, "X", tb + RO(4 * tl), 256, _x_label(page, 0))
                    l1.put(core, "X", tb + 1024 + RO(4 * tl), 256, _x_label(page, 1024))
                for q in range(-(-nv // 4)):
                    _forward(l1, core, tb, r, g, j, q, TG, gpc, GG, (0, 1))
                logical.update({(r, g, j, i): l1.get(core, "X", tb + 256 * i) for i in range(16)})
    return logical, {k: v for k, v in l1.m.items() if k[1] == "FX"}


def emulate_fz(T, xs=True, gs=True):
    """mhc_fz_preader.cpp (NCRISC) + mhc_fz_pwriter.cpp (BRISC, xs): core c owns the groups pgroups[c] of column range c % S"""
    p = _plan(T)
    TG, G, S, TPJ = p.TG, p.G, p.S, p.TPJ
    GG, gpc = (T + 7) // 8, NT // 32
    KS, pcores, pgroups = MP.fz_core_plan(S, G, AVAIL, gs)
    assert len(pcores) == S * KS
    l1 = L1()
    _collapse_zero(l1, T, GG, gpc)
    logical = {}
    for c in range(S * KS):
        r, core = c % S, ("p", c)
        for gl, g in enumerate(pgroups[c]):
            nv = max(0, min(TG, T - g * TG))
            for j in range(TPJ):
                tb = (gl * TPJ + j) * TILE
                for tl in range(nv):
                    page = (g * TG + tl) * NT + r * TPJ + j
                    l1.put(core, "X", tb + RO(4 * tl), 256, _x_label(page, 0))  # reader, face 0
                    l1.put(core, "X", tb + 1024 + RO(4 * tl), 256, _x_label(page, 1024))  # writer (xs) or reader
                for q in range(2):
                    n = _nvq(nv, q, TG)
                    if xs:
                        if n < 4:
                            l1.put(core, "X", tb + q * 2048 + n * 256, 1024 - n * 256, "0")  # reader
                            l1.put(core, "X", tb + q * 2048 + 1024 + n * 256, 1024 - n * 256, "0")  # writer
                    elif n == 0:
                        l1.put(core, "X", tb + q * 2048, 2048, "0")
                    elif n < 4:
                        l1.put(core, "X", tb + q * 2048 + n * 256, 1024 - n * 256, "0")
                        l1.put(core, "X", tb + q * 2048 + 1024 + n * 256, 1024 - n * 256, "0")
                for q in range(-(-nv // 4)):
                    _forward(l1, core, tb, r, g, j, q, TG, gpc, GG, (0,) if xs else (0, 1))
                    if xs:
                        _forward(l1, core, tb, r, g, j, q, TG, gpc, GG, (1,))
                for i in range(16):
                    key = (r, g, j, i)
                    assert key not in logical, ("group served twice", key)
                    logical[key] = l1.get(core, "X", tb + 256 * i)
    return logical, {k: v for k, v in l1.m.items() if k[1] == "FX"}


def test_flag_default_off(monkeypatch):
    for k in (
        "DSV41_FZMHC",
        "DSV41_FZMHC_XS",
        "DSV41_FZMHC_GS",
        "DSV41_FZMHC_AE",
        "DSV41_FZMHC_GS_G",
        "DSV41_FZMHC_TMAX",
    ):
        monkeypatch.delenv(k, raising=False)
    assert MP.fzmhc_flags(2, True, False, False, False) is None
    monkeypatch.setenv("DSV41_FZMHC", "1")
    assert MP.fzmhc_flags(2, True, False, False, False) == {"xs": True, "gs": False, "ae": True}
    monkeypatch.setenv("DSV41_FZMHC_GS", "1")
    assert MP.fzmhc_flags(2, True, False, False, False) == {"xs": True, "gs": True, "ae": True}
    assert MP.fzmhc_flags(1, True, False, False, False)["gs"] is False
    # only the FRONT_FAST stock-order reader with interleaved fp32 weights
    for args in (
        (2, False, False, False, False),
        (2, True, True, False, False),
        (2, True, False, True, False),
        (2, True, False, False, True),
    ):
        assert MP.fzmhc_flags(*args) is None
    monkeypatch.setenv("DSV41_FZMHC_GS_G", "3")
    assert MP.fzmhc_flags(2, True, False, False, False)["gs"] is False
    assert MP.fzmhc_flags(3, True, False, False, False)["gs"] is True
    assert MP.fzmhc_flags(6, True, False, False, False, 16) is not None
    assert MP.fzmhc_flags(6, True, False, False, False, 24) is None  # DSV41_FZMHC_TMAX default 16
    monkeypatch.setenv("DSV41_FZMHC_TMAX", "24")
    assert MP.fzmhc_flags(6, True, False, False, False, 24) is not None
    monkeypatch.setenv("DSV41_FZMHC_XS", "0")
    monkeypatch.setenv("DSV41_FZMHC_AE", "0")
    assert MP.fzmhc_flags(4, True, False, False, False) == {"xs": False, "gs": True, "ae": False}


@pytest.mark.parametrize("T", T_ALL)
@pytest.mark.parametrize("gs", [False, True])
def test_core_plan(T, gs):
    p = _plan(T)
    KS, pcores, pgroups = MP.fz_core_plan(p.S, p.G, AVAIL, gs)
    assert KS == (2 if gs and p.G >= 2 else 1)
    assert pcores[: p.S] == AVAIL[: p.S]  # the FPF cores (kft_fpf.proj_cores) keep their place
    assert len(set(pcores)) == len(pcores) and all(cx >= 4 for cx, _ in pcores)  # off the collapse / post columns
    for r in range(p.S):  # every group of every column range exactly once
        got = sorted(g for c in range(r, p.S * KS, p.S) for g in pgroups[c])
        assert got == list(range(p.G))
    assert max(len(g) for g in pgroups) == -(-p.G // KS)


@pytest.mark.parametrize("T", T_ALL)
@pytest.mark.parametrize("xs,gs", [(True, True), (True, False), (False, True), (False, False)])
def test_gather_bytes_equal_stock(T, xs, gs):
    ls, fs = emulate_stock(T)
    lf, ff = emulate_fz(T, xs, gs)
    assert lf == ls  # projection x tiles: same bytes in the same tile places
    assert ff == fs  # collapse+norm x tiles: same bytes in the same L1 places


def test_fpf_job_twins(monkeypatch):
    """kft_fpf.front_job: with gs the twin projection cores get the same weight block as the core of their column range"""
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    class Grid:
        x, y = GX, GY

    class Dev:
        def compute_with_storage_grid_size(self):
            return Grid()

    class M:
        dim, device = D, Dev()

        def pre_fused_ok(self, T):
            return True

        def _wt(self, plan, bf16=False):
            return ("wt", plan.S, plan.TPJ)

    monkeypatch.setenv("DSV41_KF_TAIL_FPF", "1")
    monkeypatch.setenv("DSV41_MHC_LANEPAR", "1")
    for k in (
        "DSV41_FZMHC",
        "DSV41_MHC_XFIRST",
        "DSV41_MHC_WBF16",
        "DSV41_MHC_WBANK",
        "DSV41_FZMHC_GS",
        "DSV41_FZMHC_GS_G",
    ):
        monkeypatch.delenv(k, raising=False)
    for T in (4, 8, 16, 24):
        job = kft_fpf.front_job(M(), T)
        assert sorted(job["bases"]) == sorted(AVAIL[:40]) and job["count"] == 16
    monkeypatch.setenv("DSV41_FZMHC", "1")
    for T in (8, 16):
        assert sorted(kft_fpf.front_job(M(), T)["bases"]) == sorted(AVAIL[:40])  # gs off by default: no twins
    monkeypatch.setenv("DSV41_FZMHC_GS", "1")
    assert sorted(kft_fpf.front_job(M(), 4)["bases"]) == sorted(AVAIL[:40])  # one group: no twins
    for T in (6, 8, 12, 16):
        b = kft_fpf.front_job(M(), T)["bases"]
        assert sorted(b) == sorted(AVAIL[:80])
        assert all(b[AVAIL[40 + r]] == b[AVAIL[r]] == r * 16 for r in range(40))
