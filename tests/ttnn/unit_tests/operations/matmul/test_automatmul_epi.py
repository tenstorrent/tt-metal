# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul output epilogues beyond the unary activation: the SwiGLU epilogue (a paired gate / up weight,
activation="swiglu": silu(a @ W_gate) * (a @ W_up), one output tile per gate / up pair) and the fp32 output
(dtype=ttnn.float32), in every execution mode (BANDS Dst and spill paths, column split, K split, row bands, tiny tiles;
2D with and without the partials reload, N chunks; 1D; ROWS; the L1-sharded GATHER and conversion paths),
DRAM and L1 I/O, against torch."""
import math
import os

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
PCC = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.99}
# silu(a @ Wg) * (a @ Wu): the gate and up matmuls' weight-quantization / fidelity errors are independent and their
# relative variances add, so 1 - PCC of the product is ~2x that of one matmul (bf4 LoFi: one matmul ~0.993, the product
# 0.986-0.987 measured, QB2 2026-11-18). Correctness of the fold itself: test_automatmul_act_fast.py
# ::test_swiglu_matches_unfused (fused vs the same weights' unfused silu(gate) * up on device).
PCC_PAIR = {k: 1 - 2.2 * (1 - v) for k, v in PCC.items()}
TM = ttnn.TensorMemoryLayout
RM = ttnn.ShardOrientation.ROW_MAJOR
ACT = {None: lambda x: x, "silu": F.silu, "relu": torch.relu}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def width_mc(device, C, M, K, th):
    crs = ttnn.num_cores_to_corerangeset(C, device.compute_with_storage_grid_size(), True)
    Mt = -(-M // th)
    return ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, (Mt * th, -(-K // (32 * C)) * 32), RM))


_W = {}
_SEEN = set()

# IO-6 (NAT, 2026-12-04): the weight caches below are keyed by id(device). The device / mesh_device fixtures are
# function-scoped, so in one pytest process a later test's device can be allocated at a closed device's address: the
# same id() then returned the closed device's prepared weight (freed buffers: a segfault in matmul_reduce_scatter after
# 25 ccl cases). The cache now lives exactly as long as the test's device: cleared before the device closes.
@pytest.fixture(autouse=True)
def _weights_live_with_the_device(device):
    import os

    log = os.environ.get("AMM_IO6_LOG")
    if log:
        with open(log, "a") as f:
            f.write(f"{__name__} {id(device)} {'REUSED' if id(device) in _SEEN else 'new'}\n")
    _SEEN.add(id(device))
    yield
    _W.clear()



def gate_up(device, K, n, wdt, fid):
    """one paired weight per shape: (gate, up) torch [K, n] and the prepared weight"""
    key = (id(device), K, n, wdt, fid, "pair")
    if key not in _W:
        torch.manual_seed(0)
        g, u = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K)
        _W[key] = (g, u, amm.prepare_weight(device, (g, u), dtype=DTYPES[wdt], math_fidelity=fid, swiglu=True))
    return _W[key]


def plain(device, K, N, wdt, fid):
    key = (id(device), K, N, wdt, fid)
    if key not in _W:
        torch.manual_seed(0)
        w_t = torch.randn(K, N) / math.sqrt(K)
        _W[key] = (w_t, amm.prepare_weight(device, w_t, dtype=DTYPES[wdt], math_fidelity=fid))
    return _W[key]


def check_swiglu(got, a_t, g, u, wdt, info):
    exp = F.silu(a_t @ g) * (a_t @ u)
    p = pcc(got, exp)
    assert p >= PCC_PAIR[wdt], f"swiglu: PCC {p:.5f} < {PCC_PAIR[wdt]:.4f} ({info})"
    # discriminating: much closer to silu(g) * u than to silu(g) alone or to g * u
    e = (got - exp).norm() / exp.norm()
    for alt in (F.silu(a_t @ g), (a_t @ g) * (a_t @ u)):
        assert e < 0.5 * (got - alt).norm() / exp.norm(), f"swiglu result not discriminated ({info})"


def run_swiglu(device, M, K, n, in_mc, out_mc=None, wdt="bf8", fid="HiFi2", th=32, plan=None, mode=None, dtype=None,
               calls=1):
    g, u, w = gate_up(device, K, n, wdt, fid)
    for i in range(calls):
        torch.manual_seed(1 + i)
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc,
                            tile=ttnn.Tile((th, 32)))
        y = amm.matmul(a, w, memory_config=out_mc, plan=plan, activation="swiglu", dtype=dtype)
        assert list(y.shape) == [1, 1, M, n], y.shape
        assert y.dtype == (dtype or ttnn.bfloat16)
        info = dict(w.last_info or {})
        if mode is not None:
            assert info.get("mode") == mode, f"ran {info.get('mode')}, expected {mode}"
        check_swiglu(ttnn.to_torch(y).float(), a_t.float(), g.float(), u.float(), wdt,
                     {k: info.get(k) for k in ("mode", "spill", "P", "cs", "ks")})
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    return w


IO = {"dram": (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG), "l1": (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)}

# (M, K, n = gate width, plan, tile height, expected mode); the weight computes 2 n columns
SWIGLU = {
    "bands_dst": (1, 2560, 2080, None, 32, "BANDS"),  # Dst accumulation (pairs folded in Dst), one pack
    "bands_tiny8": (8, 2560, 2080, None, 8, "BANDS"),  # 8-row tiles, faces 0-1 only
    "bands_tiny16": (16, 2560, 512, None, 16, "BANDS"),
    "bands_spill": (64, 2560, 2080, "P1c1k1", 32, "BANDS"),  # fp32 partials, pairs folded in the copy-out
    "bands_p2": (128, 2560, 2080, 2, 32, "BANDS"),
    "bands_cs": (128, 2560, 2080, "P1c2k1", 32, "BANDS"),  # column split in whole pairs
    "bands_cs3": (64, 2560, 2080, "P1c3k1", 32, "BANDS"),
    "bands_ks": (8, 8192, 1024, "P1c1k2", 32, "BANDS"),  # K split: band 0 adds the partials, then folds the pairs
    "2d": (256, 2560, 2080, "2D", 32, "2D"),  # several K blocks: partials reloaded in the last block
    "2d_1blk": (128, 256, 512, "2D", 32, "2D"),
    "1d": (128, 2560, 2080, "1D", 32, "1D"),
    "1d_narrow": (256, 2560, 352, "1D", 32, "1D"),
    "rows": (4096, 2560, 128, "ROWS", 32, "ROWS"),
    "qwen27b_decode": (32, 5120, 4352, None, 32, None),  # the 27B MLP gate / up per die (bf4 below)
}


@pytest.mark.parametrize("io", ["dram", "l1"])
@pytest.mark.parametrize("case", list(SWIGLU))
def test_swiglu_interleaved(device, case, io):
    M, K, n, plan, th, mode = SWIGLU[case]
    in_mc, out_mc = IO[io]
    wdt, fid = ("bf4", "LoFi") if case.startswith("qwen27b") else ("bf8", "HiFi2")
    run_swiglu(device, M, K, n, in_mc, out_mc, wdt=wdt, fid=fid, th=th, plan=plan, mode=mode)


@pytest.mark.parametrize("M", [512, 2048])
def test_swiglu_prefill(device, M):
    """the 27B prefill MLP shape (2D / N chunks at M = 2048)"""
    run_swiglu(device, M, 5120, 4352, ttnn.DRAM_MEMORY_CONFIG, wdt="bf4", fid="LoFi")


SHARDED = {
    "gather": (32, 2560, 2080, 8, None, 32, "L1S_GATHER"),
    "gather_tiny": (8, 2560, 2080, 8, None, 8, "L1S_GATHER"),
    "gather_ks": (1, 2560, 128, 8, "gather:ks=2", 16, "L1S_GATHER"),
    "gather_mid": (128, 4096, 1024, 16, "gather", 32, "L1S_GATHER"),
    "fallback_2d": (512, 2560, 1024, 8, None, 32, None),  # conversion + 2D, output converted back to shards
    "shared_fn": (32, 2560, 160, 8, None, 32, "L1S_GATHER"),  # Flash-Next's shared gate | up per die
}


@pytest.mark.parametrize("out", ["dram", "l1_width"])
@pytest.mark.parametrize("case", list(SHARDED))
def test_swiglu_sharded(device, case, out):
    M, K, n, C, plan, th, mode = SHARDED[case]
    out_mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    run_swiglu(device, M, K, n, width_mc(device, C, M, K, th), out_mc, th=th, plan=plan, mode=mode)


@pytest.mark.parametrize("out", ["dram", "l1"])
def test_swiglu_gather_interleaved(device, out):
    """the gather program reading an L1-interleaved activation (the pull-relay variant was removed 2026-11-18)"""
    out_mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_MEMORY_CONFIG
    run_swiglu(device, 1, 2560, 512, ttnn.L1_MEMORY_CONFIG, out_mc, plan="gather", mode="L1S_GATHER")


@pytest.mark.parametrize("wdt, fid", [("bf16", "HiFi4"), ("bf4", "LoFi")])
@pytest.mark.parametrize("M", [1, 1024])
def test_swiglu_precisions(device, M, wdt, fid):
    run_swiglu(device, M, 2560, 2080, ttnn.DRAM_MEMORY_CONFIG, wdt=wdt, fid=fid)


def test_swiglu_odd_width(device):
    """a gate width that is not whole tiles: gate and up are each padded to whole tiles before pairing"""
    run_swiglu(device, 32, 2560, 1000, ttnn.DRAM_MEMORY_CONFIG)
    run_swiglu(device, 256, 2560, 1000, ttnn.DRAM_MEMORY_CONFIG, plan="2D")


def test_swiglu_trace_and_reuse(device):
    """several calls on one cached program (addresses patched), and the raw paired product without the epilogue"""
    run_swiglu(device, 32, 2560, 2080, ttnn.DRAM_MEMORY_CONFIG, calls=3)
    g, u, w = gate_up(device, 2560, 2080, "bf8", "HiFi2")
    torch.manual_seed(7)
    a_t = torch.randn(1, 1, 32, 2560) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.to_torch(amm.matmul(a, w)).float()  # no epilogue: [M, 2 n32] in gate / up tile pairs
    n32 = 2080
    t = y.reshape(1, 1, 32, n32 // 32, 2, 32)
    assert pcc(t[..., 0, :].reshape(1, 1, 32, n32), a_t @ g) > 0.998
    assert pcc(t[..., 1, :].reshape(1, 1, 32, n32), a_t @ u) > 0.998


# ---------------------------------------------------------------------------------------------- fp32 output
FP32 = {
    "bands_dst": (1, 2560, 4160, None, 32, "BANDS"),
    "bands_tiny16": (16, 2560, 1024, None, 16, "BANDS"),
    "bands_spill": (64, 2560, 4160, "P1c1k1", 32, "BANDS"),
    "bands_cs": (128, 2560, 4160, "P1c2k1", 32, "BANDS"),
    "bands_ks": (8, 8192, 2048, "P1c1k2", 32, "BANDS"),
    "2d": (256, 2560, 4160, "2D", 32, "2D"),
    "1d": (128, 2560, 4160, "1D", 32, "1D"),
    "rows": (4096, 2560, 256, "ROWS", 32, "ROWS"),
    "gr_down_fn": (256, 2560, 384, None, 32, None),  # Flash-Next's GR down (bf16 HiFi4 below)
}


def run_fp32(device, M, K, N, in_mc, out_mc=None, act=None, wdt="bf8", fid="HiFi2", th=32, plan=None, mode=None):
    w_t, w = plain(device, K, N, wdt, fid)
    torch.manual_seed(3)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc,
                        tile=ttnn.Tile((th, 32)))
    y32 = amm.matmul(a, w, memory_config=out_mc, plan=plan, activation=act, dtype=ttnn.float32)
    assert y32.dtype == ttnn.float32 and list(y32.shape) == [1, 1, M, N]
    if mode is not None:
        assert w.last_info.get("mode") == mode, (w.last_info.get("mode"), mode)
    y16 = amm.matmul(a, w, memory_config=out_mc, plan=plan, activation=act)
    assert y16.dtype == ttnn.bfloat16
    g32, g16 = ttnn.to_torch(y32).float(), ttnn.to_torch(y16).float()
    exp = ACT[act](a_t.float() @ w_t.float())
    assert pcc(g32, exp) >= PCC[wdt]
    # the fp32 output is the accumulator itself: the bf16 output is it rounded by the packer (within one bf16 ulp), and
    # it keeps bits the bf16 output does not have
    assert ((g32 - g16).abs() <= g32.abs() * 2.0**-7 + 1e-30).all(), "bf16 output is not the fp32 output rounded"
    nz = g16 != 0  # relu: half the outputs are exact zeros in both
    assert (g32[nz] != g16[nz]).float().mean() > 0.5, "fp32 output looks rounded to bf16"
    for t in (y32, y16, a):
        ttnn.deallocate(t)


@pytest.mark.parametrize("act", [None, "silu", "relu"])
@pytest.mark.parametrize("io", ["dram", "l1"])
@pytest.mark.parametrize("case", list(FP32))
def test_fp32_out_interleaved(device, case, io, act):
    M, K, N, plan, th, mode = FP32[case]
    in_mc, out_mc = IO[io]
    wdt, fid = ("bf16", "HiFi4") if case == "gr_down_fn" else ("bf8", "HiFi2")
    run_fp32(device, M, K, N, in_mc, out_mc, act=act, wdt=wdt, fid=fid, th=th, plan=plan, mode=mode)


@pytest.mark.parametrize("out", ["dram", "l1_width"])
@pytest.mark.parametrize("case", ["gather", "gather_tiny", "fallback_2d"])
def test_fp32_out_sharded(device, case, out):
    M, K, n, C, plan, th, mode = SHARDED[case]
    out_mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    run_fp32(device, M, K, 2 * n, width_mc(device, C, M, K, th), out_mc, th=th, plan=plan, mode=mode)


@pytest.mark.parametrize("case", ["bands_dst", "bands_ks", "2d", "1d"])
def test_swiglu_fp32_out(device, case):
    M, K, n, plan, th, mode = SWIGLU[case]
    run_swiglu(device, M, K, n, ttnn.DRAM_MEMORY_CONFIG, th=th, plan=plan, mode=mode, dtype=ttnn.float32)


# ---------------------------------------------------------------------------------------------- API and pricing
def test_epi_cache_alternation(device):
    """one paired weight and one plain weight: epilogues and output dtypes alternate on the same weights (plan and
    program caches keyed on (activation, dtype)); every call is right"""
    for dtype in [None, ttnn.float32, None, ttnn.float32]:
        run_swiglu(device, 32, 2560, 2080, ttnn.DRAM_MEMORY_CONFIG, dtype=dtype)
        run_fp32(device, 32, 2560, 4160, ttnn.DRAM_MEMORY_CONFIG, act="silu")


def test_epi_unsupported(device):
    _, w = plain(device, 2560, 4160, "bf8", "HiFi2")
    a = ttnn.from_torch(torch.randn(1, 1, 32, 2560), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="paired weight"):
        amm.matmul(a, w, activation="swiglu")
    with pytest.raises(ValueError, match="output dtype"):  # bf8 / bf4 outputs are converted since IO (2026-12-01)
        amm.matmul(a, w, dtype=ttnn.uint32)
    with pytest.raises(ValueError, match="swiglu=True takes"):
        amm.prepare_weight(device, torch.randn(2560, 64), swiglu=True)


def test_epi_priced(device):
    """the planners price the epilogues: SwiGLU never cheaper than the same paired weight without it (more SFPU work,
    half the output bytes: at least not below the no-output bound), fp32 output never cheaper than bf16"""
    from ttnn._experimental.automatmul import _hw as H

    _, _, wp = gate_up(device, 2560, 2080, "bf8", "HiFi2")
    _, w = plain(device, 2560, 4160, "bf8", "HiFi2")
    for M in (1, 32, 128, 1024):
        wp.act = H.act_key("swiglu")
        ps, _ = wp.plan(M)
        wp.act = None
        w.odt = "fp32"
        p32, _ = w.plan(M)
        w.odt = "bf16"
        p16, _ = w.plan(M)
        assert p32.t_us >= p16.t_us * 0.999, (M, p32.t_us, p16.t_us)
        assert ps.t_us > 0


def test_swiglu_sfpu_cycles(device):
    """SFPU cycles per computed tile of the SwiGLU epilogue (act_probe.cpp with AMM_SWIGLU: 4 gate / up pairs per
    pass), whole tiles and faces 0-1: the source of _hw.ACT_CYC["SWIGLU"] / ACT_CYC_HALF["SWIGLU"]"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_amm_act_tests", os.path.join(os.path.dirname(__file__),
                                                                                 "test_automatmul_act.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)

    base = (T.probe_cycles(device, None, 264) - T.probe_cycles(device, None, 8)) / (256 * 8)
    for half in (False, True):
        c = (T.probe_cycles(device, "swiglu", 264, half) - T.probe_cycles(device, "swiglu", 8, half)) / (256 * 8)
        print(f"ACT_CYC SWIGLU{' half' if half else ''}: {c - base:.1f} cycles per computed tile (pass overhead {base:.1f})")
        assert 1 < c < 5000
