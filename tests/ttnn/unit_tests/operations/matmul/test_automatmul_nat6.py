# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""NAT6 (2026-12-18): bias / epilogue / output conversions made native, each against torch (and ttnn.linear where it
serves the same call):

* R9e: a row bias on the L1S conversion route is fused by the route's interleaved call (no ttnn.add after);
* R12a: output_tensor with a row bias: written in place with the bias fused (no copy);
* F7: an unfused bias (full [M, N], or with a batched weight) with selu / softplus: the add carries the activation
  (one op; tt-metal adds, then runs unary_chain), and nothing is refused after the matmul ran;
* P3: program_config.untilize_out: recorded in last_info()["io"].
"""
import math
import types

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
TM = ttnn.TensorMemoryLayout
BT = ttnn.BufferType
RM = ttnn.ShardOrientation.ROW_MAJOR
ACT = {None: lambda x: x, "silu": torch.nn.functional.silu, "selu": torch.nn.functional.selu,
       "softplus": torch.nn.functional.softplus, "gelu": torch.nn.functional.gelu, "relu": torch.relu}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def smc(layout, bt, grid, shape, orient=RM):
    return ttnn.MemoryConfig(layout, bt, ttnn.ShardSpec(grid, tuple(shape), orient))


def prepared(device, K, N, seed=0, wdt=ttnn.bfloat8_b):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    return w_t, amm.prepare_weight(device, w_t, dtype=wdt, math_fidelity="HiFi2")


def raw(device, K, N, seed=0, lead=(), dt=ttnn.bfloat16, mc=None):
    torch.manual_seed(seed)
    w_t = torch.randn(*lead, K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.to_torch(w).float(), w


def act(device, shape, mc=None, seed=1, dt=ttnn.bfloat16):
    torch.manual_seed(seed)
    a = ttnn.from_torch(torch.randn(*shape) * 0.5, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return a, ttnn.to_torch(a).float()


def bias(device, shape, seed=5, dt=ttnn.bfloat16):
    torch.manual_seed(seed)
    b = ttnn.from_torch(torch.randn(*shape) * 0.5, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    return b, ttnn.to_torch(b).float()


def info(w):
    return amm.last_info(w) or {}


def check(cell, y, ref, floor=0.997):
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    p = pcc(got, ref)
    assert p >= floor, f"{cell}: PCC {p:.5f}"
    return p


# ------------------------------------------------------------------------------------------- R9e: the L1S route
@pytest.mark.parametrize("M, plan", [(64, "1D"), (512, None), (1024, None)])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_nat6_bias_l1s_route(device, M, plan, activation):
    """an L1 width-sharded input (and output) with a row bias: the planner's conversion route (or GATHER / native 2D)
    fuses the bias; no ttnn.add after the call"""
    K, N = 1024, 1024
    w_t, w = prepared(device, K, N)
    mc = smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (M, K // 8))
    a, a_q = act(device, (1, 1, M, K), mc=mc)
    b, b_q = bias(device, (1, N))
    omc = smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (M, N // 8))
    kw = {} if plan is None else {"plan": plan}
    y = amm.linear(a, w, bias=b, activation=activation, memory_config=omc, **kw)
    io = info(w).get("io", [])
    assert not any(s.startswith("bias:") for s in io), io
    assert y.memory_config().memory_layout == TM.WIDTH_SHARDED
    check(f"l1s_route:{M}:{plan}:{activation}", y, ACT[activation](a_q @ w_t + b_q))


# ----------------------------------------------------------------------------------- R12a: output_tensor + bias
@pytest.mark.parametrize("plan, M, N", [(None, 32, 1024), ("BANDS", 32, 1024), ("2D", 32, 1024), ("1D", 256, 1024),
                                        ("ROWS", 4096, 256)])
@pytest.mark.parametrize("kind", ["dram_i", "l1_ws", "folded"])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_nat6_bias_output_tensor(device, plan, M, N, kind, activation):
    """a preallocated output with a row bias: written in place, the bias fused (no copy, no add)"""
    K = 1024
    if kind == "l1_ws" and plan in ("ROWS", "1D"):
        pytest.skip("a sharded output: BANDS (GATHER) / 2D")
    if plan == "ROWS":  # (NAT5's ROWS cell: a DRAM-interleaved bf8 weight read in place as strips)
        w_t, w = raw(device, K, N, dt=ttnn.bfloat8_b)
    else:
        w_t, w = prepared(device, K, N)
    shape = (1, 2, M, K) if kind == "folded" else (1, 1, M, K)
    a, a_q = act(device, shape)
    b, b_q = bias(device, (1, 1, 1, N))
    rows = shape[1] * M
    omc = smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (rows, N // 8)) if kind == "l1_ws" else ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.from_torch(torch.zeros(*shape[:-1], N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                          memory_config=omc)
    kw = {} if plan is None else {"plan": plan}
    y = amm.linear(a, w, bias=b, activation=activation, optional_output_tensor=out, **kw)
    assert y is out
    io = info(w).get("io", [])
    assert not any("preallocated" in s or s.startswith("bias:") for s in io), io
    check(f"out_bias:{plan}:{kind}:{activation}", out, ACT[activation](a_q @ w_t + b_q))


@pytest.mark.parametrize("plan", [None, "2D", "BANDS"])
@pytest.mark.parametrize("activation", [None, "silu", "selu"])
@pytest.mark.parametrize("kind", ["dram_i", "folded"])
def test_nat6_bias_output_tensor_unfused(device, plan, activation, kind):
    """R12a's safety path: a plan that does not fuse the bias (debug hook BIAS_NOFUSE) writes output_tensor in place and
    the add goes into it in place (same buffer, no copy), the activation as the add's post-op"""
    from ttnn._experimental.automatmul import _debug

    M, K, N = 32, 1024, 1024
    w_t, w = prepared(device, K, N)
    shape = (1, 2, M, K) if kind == "folded" else (1, 1, M, K)
    a, a_q = act(device, shape)
    b, b_q = bias(device, (1, 1, 1, N))
    out = ttnn.from_torch(torch.zeros(*shape[:-1], N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    addr = out.buffer_address()
    kw = {} if plan is None else {"plan": plan}
    with _debug.force(BIAS_NOFUSE="1"):
        y = amm.linear(a, w, bias=b, activation=activation, optional_output_tensor=out, **kw)
        io = info(w).get("io", [])
    assert y is out and out.buffer_address() == addr
    assert not any("preallocated" in s for s in io), io
    assert any(s.startswith("bias: added after the matmul into output_tensor") for s in io), io
    check(f"out_bias_unfused:{plan}:{activation}:{kind}", out, ACT[activation](a_q @ w_t + b_q))


# ------------------------------------------------------------------- F7: unfused bias + selu / softplus
@pytest.mark.parametrize("activation", ["selu", "softplus", "gelu"])
@pytest.mark.parametrize("kind", ["full", "batched", "row"])
def test_nat6_unfused_bias_activation(device, activation, kind):
    """selu / softplus after a bias the kernels do not fuse (a full [M, N] bias; a batched weight): the add carries the
    activation; a fused row bias for comparison"""
    M, K, N = 64, 1024, 1024
    if kind == "batched":
        w_q, w = raw(device, K, N, lead=(4,))
        a, a_q = act(device, (4, M, K))
        b, b_q = bias(device, (1, N))
    else:
        w_q, w = raw(device, K, N)
        a, a_q = act(device, (1, 1, M, K))
        b, b_q = bias(device, (1, 1, M, N) if kind == "full" else (1, N))
    y = amm.linear(a, w, bias=b, activation=activation)
    io = info(w).get("io", [])
    added = [s for s in io if s.startswith("bias:")]
    if kind == "row":
        assert not added, io
    else:
        assert added and "activation" in added[0], io
    check(f"unfused_bias:{kind}:{activation}", y, ACT[activation](a_q @ w_q + b_q))
    # (ttnn.linear on the same call, for the record)
    yt = ttnn.linear(a, w, bias=b, activation=activation)
    check(f"unfused_bias_tt:{kind}:{activation}", yt, ACT[activation](a_q @ w_q + b_q))


def test_nat6_refusal_before_run(device):
    """a refused activation with a bias raises before the matmul runs (nothing allocated by the call is left)"""
    M, K, N = 32, 1024, 1024
    w_q, w = raw(device, K, N)
    a, _ = act(device, (1, 1, M, K))
    b, _ = bias(device, (1, 1, M, N))
    with pytest.raises(ValueError):
        amm._op().automatmul_matmul(a, w, amm._raw_weight(w, None).layout, activation="KEY:NOPE:0:0:0", bias=b,
                                    kernel_dir=amm.KDIR)


# --------------------------------------------------------------------------------- P3: untilize_out recorded
def test_nat6_untilize_out_io(device):
    M, K, N = 32, 1024, 1024
    w_t, w = prepared(device, K, N)
    a, a_q = act(device, (1, 1, M, K))
    g = device.compute_with_storage_grid_size()
    pc = types.SimpleNamespace(untilize_out=True, compute_with_storage_grid_size=(g.x, g.y))
    y = amm.matmul(a, w, program_config=pc)
    assert y.layout == ttnn.ROW_MAJOR_LAYOUT
    io = info(w).get("io", []) or []
    # NAT6 P3 recorded the to_layout after the call; since NAT12b / NAT21 (row-major output written by the programs) the
    # row-major output is native, and a to_layout route is taken only when it prices cheaper and is then recorded
    # (test_rm_untilize_out's rule; REL3 2026-12-19: Galaxy 297213 found the old "untilize_out in io" assertion stale)
    assert all("to_layout" not in s or "priced cheaper" in s for s in io), io
    check("untilize_out", y, a_q @ w_t)


# ------------------------------------------------------------- F15 / F16: DRAM-sharded weights read tile by tile
def nd_mc(grid, shape):
    return ttnn.MemoryConfig(BT.DRAM, ttnn.NdShardSpec(ttnn.Shape(list(shape)), grid))


K6, N6 = 1024, 1024
WLAYOUTS = {
    # single weights [K, N] (tb: stored [N, K] under transpose_b)
    "nd_k_n8_g4": (lambda: nd_mc(crs(0, 0, 3, 0), (K6, N6 // 8)), (), False),
    "nd_k2_n4_g8": (lambda: nd_mc(crs(0, 0, 7, 0), (K6 // 2, N6 // 4)), (), False),
    "nd_k4_n_g8": (lambda: nd_mc(crs(0, 0, 7, 0), (K6 // 4, N6)), (), False),
    "hs8": (lambda: smc(TM.HEIGHT_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K6 // 8, N6)), (), False),
    "ws4": (lambda: smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 3, 0), (K6, N6 // 4)), (), False),
    "ws4_off": (lambda: smc(TM.WIDTH_SHARDED, BT.DRAM, crs(2, 0, 5, 0), (K6, N6 // 4)), (), False),
    "trb_ws8": (lambda: smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (N6, K6 // 8)), (), True),
    "trb_hs8": (lambda: smc(TM.HEIGHT_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (N6 // 8, K6)), (), True),
    # batched weights [B, K, N]
    "b_ws_dram": (lambda: smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (4 * 256, N6 // 8)), (4,), False),
    "b_hs_half": (lambda: smc(TM.HEIGHT_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (128, N6)), (4,), False),
    "b_nd": (lambda: nd_mc(crs(0, 0, 7, 0), (1, 256, N6 // 2)), (4,), False),
}


@pytest.mark.parametrize("M", [32, 256])
@pytest.mark.parametrize("wl", list(WLAYOUTS))
@pytest.mark.parametrize("wdt", ["bf16", "bf8"])
def test_nat6_dram_sharded_weight(device, wl, M, wdt):
    """a DRAM-sharded weight outside tt-metal's DRAM-sharded layout (an ND spec, HEIGHT_SHARDED, WIDTH_SHARDED on other
    banks, [N, K] sharded, batched in any DRAM-sharded layout): read in place tile by tile through its TensorAccessor,
    against torch; no conversion"""
    mc_of, lead, tb = WLAYOUTS[wl]
    K = 256 if lead else K6
    dt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[wdt]
    torch.manual_seed(0)
    w_t = torch.randn(*lead, K, N6) / math.sqrt(K)
    stored = w_t.transpose(-2, -1).contiguous() if tb else w_t
    w = ttnn.from_torch(stored, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc_of())
    w_q = ttnn.to_torch(w).float()
    w_q = w_q.transpose(-2, -1) if tb else w_q
    a, a_q = act(device, (*lead, M, K) if lead else (1, 1, M, K))
    y = amm.matmul(a, w, transpose_b=tb)
    io = info(w).get("io", [])
    assert not [s for s in io if not s.startswith("in0: batch")], io
    check(f"dram_sharded:{wl}:{M}:{wdt}", y, a_q @ w_q, floor=0.998 if wdt == "bf16" else 0.997)


# ----------------------------------------------------------------- R9b / R9d: tiny-tile input + bias; refusals
def tiny_act(device, M, K, th, seed=1):
    torch.manual_seed(seed)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((th, 32)))
    return a, ttnn.to_torch(a).float()


@pytest.mark.parametrize("th, M", [(16, 16), (16, 64), (16, 256), (8, 8), (8, 32)])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_nat6_tiny_tile_bias(device, th, M, activation):
    """R9b: a [1, N] bias in the input's th x 32 tiles (as tt-metal fuses it) is fused by the tiny-tile plans (or goes
    to 32x32 tiles with the input where no tiny-tile plan exists); never added after"""
    K, N = 1024, 1024
    w_q, w = raw(device, K, N)
    a, a_q = tiny_act(device, M, K, th)
    torch.manual_seed(5)
    b = ttnn.from_torch(torch.randn(1, N) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((th, 32)))
    b_q = ttnn.to_torch(b).float().reshape(1, N)
    y = amm.linear(a, w, bias=b, activation=activation)
    io = info(w).get("io", [])
    assert not any(s.startswith("bias: added") for s in io), io
    ref = ACT[activation](a_q @ w_q + b_q)
    check(f"tiny_bias:{th}:{M}:{activation}", y, ref)
    if activation is None:  # (tt-metal's fused tiny-tile bias, for the record; with activation= its trailing unary_chain
        # refuses tiny tiles: "Unary supports only 32x32 tiles", exabox 291745)
        yt = ttnn.linear(a, w, bias=b)
        check(f"tiny_bias_tt:{th}:{M}", yt, ref)


def test_nat6_tiny_input_bias32(device):
    """a 32x32-tile bias with 16x32-tile input (tt-metal's linear fails: binary_ng takes 32x32 tiles): refused before
    the matmul runs (NAT11 hotfix 2: the 16x32 retile that ran the call on 32x32 tiles returned wrong data, SUPPORT_MATRIX
    defect T-3); fallback=True runs ttnn.linear"""
    K, N, M = 1024, 1024, 64
    w_q, w = raw(device, K, N)
    a, a_q = tiny_act(device, M, K, 16)
    b, b_q = bias(device, (1, N))
    with pytest.raises(ValueError, match="fused only as"):
        amm.linear(a, w, bias=b, activation="silu")


@pytest.mark.parametrize("kind", ["int32", "bias16_on_32", "bias32_on_8"])
def test_nat6_bias_refusals(device, kind):
    """bias configurations ttnn's add cannot take (tt-metal's linear fails on them, or adds an integer bias wrongly):
    ValueError before the matmul runs"""
    K, N = 1024, 1024
    w_q, w = raw(device, K, N)
    if kind == "bias32_on_8":
        a, _ = tiny_act(device, 32, K, 8)
    else:
        a, _ = act(device, (1, 1, 64, K))
    if kind == "int32":
        b = ttnn.from_torch(torch.randint(-3, 4, (1, N)).to(torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT,
                            device=device)
    else:
        b = ttnn.from_torch(torch.randn(1, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                            tile=ttnn.Tile((16, 32)) if kind == "bias16_on_32" else ttnn.Tile((32, 32)))
    with pytest.raises(ValueError):
        amm.linear(a, w, bias=b)


# ------------------------------------------------------------------ F13: a trailing activation with a bf4 output
@pytest.mark.parametrize("name, f, floor", [("square", torch.square, 0.95), ("mish", torch.nn.functional.mish, 0.94)])
def test_nat6_trailing_activation_bf4(device, name, f, floor):
    """a bfloat4_b output with ttnn.linear's other activations: tt-metal's linear writes bf4, then runs unary_chain on
    it; automatmul (NAT12) applies the op to the fp32 result before the bf4 pack (at least as accurate)"""
    K, N, M = 1024, 1024, 64
    w_q, w = raw(device, K, N)
    a, a_q = act(device, (1, 1, M, K))
    y = amm.linear(a, w, activation=name, dtype=ttnn.bfloat4_b)
    assert y.dtype == ttnn.bfloat4_b
    yt = ttnn.linear(a, w, activation=name, dtype=ttnn.bfloat4_b)
    ref = f(a_q @ w_q)
    p_amm = check(f"trail_bf4:{name}", y, ref, floor=floor)
    p_tt = pcc(ttnn.to_torch(yt).float().reshape(ref.shape), ref)
    assert p_amm >= p_tt - 0.01, (p_amm, p_tt)
