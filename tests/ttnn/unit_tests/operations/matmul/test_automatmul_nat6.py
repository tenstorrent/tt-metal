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
@pytest.mark.parametrize("plan", [None, "BANDS", "2D", "1D", "ROWS"])
@pytest.mark.parametrize("kind", ["dram_i", "l1_ws", "folded"])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_nat6_bias_output_tensor(device, plan, kind, activation):
    """a preallocated output with a row bias: written in place, the bias fused (no copy, no add)"""
    M, K, N = 32, 1024, 1024
    if kind == "l1_ws" and plan in ("ROWS", "1D"):
        pytest.skip("a sharded output: BANDS (GATHER) / 2D")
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
    io = info(w).get("io", [])
    assert any("untilize_out" in s for s in io), io
    check("untilize_out", y, a_q @ w_t)
