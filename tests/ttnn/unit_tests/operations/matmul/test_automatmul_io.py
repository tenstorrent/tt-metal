# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's input / output support matrix (IO, 2026-12-01; SUPPORT_MATRIX.md next to the op).

Every cell of the matrix has a test here or in the other automatmul test files (the matrix names it). Each cell is
native (the kernels read / write the tensor as given), converted (one ttnn op before or after the call: the call's
last_info()["io"] lists them) or refused (ValueError before anything runs). With AMM_IO_LOG=<path> every passing case
appends {"cell", "mode", "io", "pcc"} to that file: the matrix's "serving kernel" and "conversion" columns come from it.
"""
import json
import math
import os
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
CM = ttnn.ShardOrientation.COL_MAJOR
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}
# PCC floor against fp32 torch on the device-quantized input and the fp32 weight (bf8 HiFi2 weight), per output dtype
PCC_OUT = {"bf16": 0.998, "fp32": 0.998, "bf8": 0.997, "bf4": 0.97}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def log_cell(cell, w, p, **extra):
    path = os.environ.get("AMM_IO_LOG")
    if not path:
        return
    li = w.last_info or {}
    rec = {"cell": cell, "mode": li.get("mode"), "io": li.get("io", []), "pcc": round(p, 6), **extra}
    for k in ("P", "cs", "ks", "tile_h", "chunks", "pcn", "cores"):
        if k in li:
            rec[k] = li[k]
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def smc(layout, bt, grid, shape, orient=RM):
    return ttnn.MemoryConfig(layout, bt, ttnn.ShardSpec(grid, tuple(shape), orient))


def weight(device, K, N, wdt=ttnn.bfloat8_b, fid="HiFi2", seed=0):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    return w_t, amm.prepare_weight(device, w_t, dtype=wdt, math_fidelity=fid)


def act(device, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=None, tile=None, seed=1):
    torch.manual_seed(seed)
    a_t = torch.randn(*shape) * 0.5
    kw = {} if tile is None else {"tile": ttnn.Tile(tile)}
    a = ttnn.from_torch(a_t, dtype=dtype, layout=layout, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG, **kw)
    return a, ttnn.to_torch(a).float()  # the reference uses the input as the device holds it


def check(cell, w, y, ref, out_dt="bf16", shape=None):
    got = ttnn.to_torch(y).float()
    if shape is not None:
        assert list(y.shape) == list(shape), (list(y.shape), shape)
    p = pcc(got.reshape(ref.shape), ref)
    assert p >= PCC_OUT[out_dt], f"{cell}: PCC {p:.5f} ({w.last_info})"
    log_cell(cell, w, p)
    return p


# ---------------------------------------------------------------------------------------------- placements
K0, N0 = 1024, 1024


def in_mc(kind, M, K, th=32):
    """activation placements: K0 = 32 tiles, M rows"""
    Mt = -(-M // th)
    Mp = Mt * th
    return {
        "dram_i": ttnn.DRAM_MEMORY_CONFIG,
        "l1_i": ttnn.L1_MEMORY_CONFIG,
        "l1_ws": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (Mp, K // 8)),
        "l1_ws_odd": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 6, 0), (Mp, 5 * 32)),  # 7 cores, last shard 2 of 5 tiles
        "l1_ws_cm": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 0, 7), (Mp, K // 8), CM),  # a column of cores, COL_MAJOR
        "l1_ws_nonrect": smc(TM.WIDTH_SHARDED, BT.L1, ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 0)),
             ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(2, 1))}), (Mp, K // 8)),  # 5 + 3 cores
        "l1_hs": smc(TM.HEIGHT_SHARDED, BT.L1, crs(0, 0, min(Mt, 8) - 1, 0), (-(-Mt // min(Mt, 8)) * th, K)),
        "l1_bs": smc(TM.BLOCK_SHARDED, BT.L1, crs(1, 1, 4, min(Mt, 2)), (-(-Mt // min(Mt, 2)) * th, K // 4)),
        "l1_bs_cm": smc(TM.BLOCK_SHARDED, BT.L1, crs(0, 0, min(Mt, 2) - 1, 3), (-(-Mt // min(Mt, 2)) * th, K // 4), CM),
        "dram_ws": smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (Mp, K // 8)),
        "dram_hs": smc(TM.HEIGHT_SHARDED, BT.DRAM, crs(0, 0, min(Mt, 8) - 1, 0), (-(-Mt // min(Mt, 8)) * th, K)),
    }[kind]


def out_mc(kind, M, N, th=32):
    Mt = -(-M // th)
    Mp = Mt * th
    return {
        "dram_i": ttnn.DRAM_MEMORY_CONFIG,
        "l1_i": ttnn.L1_MEMORY_CONFIG,
        "l1_ws": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (Mp, N // 8)),
        "l1_ws_nospec": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        "l1_ws_odd": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 4, 0), (Mp, 7 * 32)),  # 5 cores, last shard 4 of 7 tiles
        "l1_hs": smc(TM.HEIGHT_SHARDED, BT.L1, crs(0, 0, min(Mt, 8) - 1, 0), (-(-Mt // min(Mt, 8)) * th, N)),
        "l1_bs": smc(TM.BLOCK_SHARDED, BT.L1, crs(0, 0, 3, min(Mt, 2) - 1), (-(-Mt // min(Mt, 2)) * th, N // 4)),
        "l1_bs_cm": smc(TM.BLOCK_SHARDED, BT.L1, crs(0, 0, min(Mt, 2) - 1, 3), (-(-Mt // min(Mt, 2)) * th, N // 4), CM),
        "dram_ws": smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (Mp, N // 8)),
        "dram_hs": smc(TM.HEIGHT_SHARDED, BT.DRAM, crs(0, 0, min(Mt, 8) - 1, 0), (-(-Mt // min(Mt, 8)) * th, N)),
    }[kind]


IN_KINDS = ["dram_i", "l1_i", "l1_ws", "l1_ws_odd", "l1_ws_cm", "l1_ws_nonrect", "l1_hs", "l1_bs", "l1_bs_cm",
            "dram_ws", "dram_hs"]
OUT_KINDS = ["dram_i", "l1_i", "l1_ws", "l1_ws_nospec", "l1_ws_odd", "l1_hs", "l1_bs", "l1_bs_cm", "dram_ws",
             "dram_hs"]
# converted placements (the rest are native): what matmul_io must record
# (NAT 2026-12-04: L1 block-sharded COL_MAJOR is native: the shard rows run along x, as tt-metal's transpose_mcast)
IN_CONV = {"dram_ws", "dram_hs"}
OUT_CONV = {"dram_ws", "dram_hs"}


@pytest.mark.parametrize("M", [32, 256], ids=["decode", "prefill"])
@pytest.mark.parametrize("ok", OUT_KINDS)
@pytest.mark.parametrize("ik", IN_KINDS)
def test_io_placement(device, ik, ok, M):
    """in0 placement x output placement: native (kernels read / write in place) or converted by one op."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0), mc=in_mc(ik, M, K0))
    omc = out_mc(ok, M, N0)
    y = amm.matmul(a, w, memory_config=omc)
    mc = y.memory_config()
    assert mc.buffer_type == omc.buffer_type and mc.memory_layout == omc.memory_layout
    if omc.shard_spec is not None:
        assert mc.shard_spec == omc.shard_spec
    io = [s for s in w.last_info["io"] if not s.startswith("route:")]  # (route: the planner's own conversion route)
    if ik in IN_CONV:
        assert any(s.startswith("in0:") for s in io), io
    if ok in OUT_CONV:
        assert any(s.startswith("out:") for s in io), io
    if ik not in IN_CONV and ok not in OUT_CONV:
        assert io == [], io
    check(f"placement:{ik}->{ok}:M{M}", w, y, a_q @ w_t, shape=[1, 1, M, N0])


@pytest.mark.parametrize("M", [512, 1024])
@pytest.mark.parametrize("ok", ["dram_i", "l1_ws", "l1_bs", "l1_bs_cm"])
@pytest.mark.parametrize("ik", ["l1_ws", "l1_hs", "l1_bs", "l1_bs_cm"])
def test_io_sharded_native_prefill(device, ik, ok, M):
    """NAT (2026-12-04): an L1-sharded input above M = 256 (and a sharded output) runs the 2D program on the tensors as
    they are (the tt in0 sender's / the writers' TensorAccessor address the shards): no conversion, no conversion
    route (IO's planner converted to interleaved L1 there)."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0), mc=in_mc(ik, M, K0))
    omc = out_mc(ok, M, N0)
    y = amm.matmul(a, w, memory_config=omc)
    assert y.memory_config().memory_layout == omc.memory_layout
    if omc.shard_spec is not None:
        assert y.memory_config().shard_spec == omc.shard_spec
    assert w.last_info["io"] == [], w.last_info["io"]  # nothing converted, no "route:" copies
    assert w.last_info["mode"] == "2D", w.last_info
    check(f"sharded_native:{ik}->{ok}:M{M}", w, y, a_q @ w_t, shape=[1, 1, M, N0])


def test_io_sharded_large_shards(device):
    """NAT: 512 KB width shards in and out (M = 1024, K = N = 2048 on 8 cores; CMP cell ws_p1024, which every tt-metal
    config refuses for L1): the output's shard, allocated by the call, counts against the CB room (a 2D plan whose CBs
    reach the shard was a CB / L1 buffer clash at program build)."""
    K, N, M = 2048, 2048, 1024
    w_t, w = weight(device, K, N)
    a, a_q = act(device, (1, 1, M, K), mc=in_mc("l1_ws", M, K))
    omc = out_mc("l1_ws", M, N)
    y = amm.matmul(a, w, memory_config=omc)
    assert y.memory_config().shard_spec == omc.shard_spec
    check(f"sharded_large:{w.last_info['mode']}", w, y, a_q @ w_t, shape=[1, 1, M, N])


# ---------------------------------------------------------------------------------------------- dtypes
@pytest.mark.parametrize("M", [32, 256], ids=["decode", "prefill"])
@pytest.mark.parametrize("idt", ["bf16", "bf8", "bf4", "fp32"])
@pytest.mark.parametrize("odt", [None, "bf16", "fp32", "bf8", "bf4"])
@pytest.mark.parametrize("io", ["dram", "l1ws"])
def test_io_dtypes(device, idt, odt, M, io):
    """input dtype x output dtype: every pair native (NAT, 2026-12-04: the kernels unpack bf16 / fp32 / bf8 / bf4
    activations and pack bf16 / fp32 / bf8 / bf4 outputs, 32x32 tiles); dtype=None takes the input's dtype (ttnn.matmul's
    rule)."""
    w_t, w = weight(device, K0, N0)
    imc = ttnn.DRAM_MEMORY_CONFIG if io == "dram" else in_mc("l1_ws", M, K0)
    omc = ttnn.DRAM_MEMORY_CONFIG if io == "dram" else out_mc("l1_ws", M, N0)
    a, a_q = act(device, (1, 1, M, K0), dtype=DT[idt], mc=imc)
    y = amm.matmul(a, w, dtype=None if odt is None else DT[odt], memory_config=omc)
    want = idt if odt is None else odt
    assert y.dtype == DT[want], (y.dtype, want)
    io_l = [s for s in w.last_info["io"] if not s.startswith("route:")]
    assert io_l == [], io_l  # nothing converted (NAT)
    check(f"dtype:{idt}->{odt}:{io}:M{M}", w, y, a_q @ w_t, out_dt=want)


# ---------------------------------------------------------------------------------------------- layout and tiles
@pytest.mark.parametrize("M", [1, 32, 100])
@pytest.mark.parametrize("mc", ["dram_i", "l1_i"])
@pytest.mark.parametrize("idt", ["bf16", "fp32"])
def test_io_row_major_input(device, M, mc, idt):
    """ROW_MAJOR activations are tilized first (to_layout)."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0), dtype=DT[idt], layout=ttnn.ROW_MAJOR_LAYOUT,
                 mc=ttnn.L1_MEMORY_CONFIG if mc == "l1_i" else None)
    y = amm.matmul(a, w)
    assert y.layout == ttnn.TILE_LAYOUT and any("row-major" in s for s in w.last_info["io"])
    check(f"layout:row_major:{mc}:{idt}:M{M}", w, y, a_q @ w_t, out_dt=idt, shape=[1, 1, M, N0])


@pytest.mark.parametrize("tile, M, status", [((32, 32), 32, "native"), ((16, 32), 16, "native"), ((8, 32), 8, "native"),
                                             ((16, 32), 32, "native"), ((16, 32), 64, "native"),
                                             ((16, 32), 128, "native"), ((16, 32), 512, "refused"),
                                             ((8, 32), 64, "native"), ((8, 32), 128, "native"),
                                             ((8, 32), 256, "refused"),
                                             ((32, 16), 32, "refused")])
def test_io_tiles(device, tile, M, status):
    """8-row tiles are native up to 128 rows (TINY, DESIGN 2.71), 16-row tiles up to 256 rows (NAT-4) (BANDS tiny-tile
    plans, one band). 16x32 tiles above are refused (NAT11 hotfix 2: their retile to 32x32 through row-major, to_layout x 2, returned
    wrong data, SUPPORT_MATRIX defect T-3). 8x32 above 128 rows
    and tile widths other than 32 are refused: ttnn's device untilize
    returns wrong data for those tiles (measured: to_layout(ROW_MAJOR) of an 8x32 / 32x16-tile tensor differs from
    its contents; fp_model/io/dbg_tiles.py)."""
    w_t, w = weight(device, K0, N0)
    try:
        a, a_q = act(device, (1, 1, M, K0), tile=tile)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"this tt-metal cannot make {tile} bf16 tiles: {e}")
    if status == "refused":
        with pytest.raises(ValueError, match="retile"):
            amm.matmul(a, w)
        log_cell(f"tile:{tile[0]}x{tile[1]}:M{M}", w, 1.0, refused=True)
        return
    y = amm.matmul(a, w)
    io = [s for s in w.last_info["io"] if not s.startswith("route:")]
    assert (io == []) == (status == "native"), io
    assert list(y.tile.tile_shape) == ([tile[0], 32] if status == "native" else [32, 32])
    check(f"tile:{tile[0]}x{tile[1]}:M{M}", w, y, a_q @ w_t, shape=[1, 1, M, N0])


# ---------------------------------------------------------------------------------------------- rank and batch
@pytest.mark.parametrize("shape", [(64, K0), (1, 64, K0), (1, 1, 64, K0), (1, 4, 32, K0), (4, 1, 32, K0),
                                   (2, 3, 32, K0), (1, 4, 7, K0), (1, 8, 1, K0), (2, 1, 1, 100, K0), (3, 40, K0)],
                         ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("mc", ["dram_i", "l1_i"])
def test_io_rank_batch(device, shape, mc):
    """rank 2-5; leading dims against one weight (broadcast weight, ttnn's fuse_batch) are folded into M as a view of
    the same buffer (the batches' padded tile rows ride along: M = 7 per batch computes 32 rows)."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, shape, mc=ttnn.L1_MEMORY_CONFIG if mc == "l1_i" else None)
    y = amm.matmul(a, w)
    assert list(y.shape) == list(shape[:-1]) + [N0]
    B = math.prod(shape[:-2])
    assert any("folded" in s for s in w.last_info["io"]) == (B > 1)
    check(f"rank:{'x'.join(map(str, shape))}:{mc}", w, y, a_q @ w_t)


def test_io_batch_sharded(device):
    """a height-sharded [1, 4, 32, K] activation (the shard spec covers the folded [128, K] rows) and a batched
    output into an explicit width-sharded spec."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 4, 32, K0), mc=smc(TM.HEIGHT_SHARDED, BT.L1, crs(0, 0, 3, 0), (32, K0)))
    y = amm.matmul(a, w, memory_config=smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (128, N0 // 8)))
    assert list(y.shape) == [1, 4, 32, N0]
    check("rank:1x4x32 height-sharded", w, y, a_q @ w_t)


# ---------------------------------------------------------------------------------------------- M / K / N
@pytest.mark.parametrize("M", [1, 7, 33, 100, 1000])
@pytest.mark.parametrize("N", [1000, 2880])
def test_io_unaligned_mn(device, M, N):
    """M and N not multiples of 32 (the weight's N is padded to whole tiles at prepare; M tiles padded)."""
    w_t, w = weight(device, K0, N)
    a, a_q = act(device, (1, 1, M, K0))
    y = amm.matmul(a, w)
    check(f"mn:M{M}:N{N}", w, y, a_q @ w_t, shape=[1, 1, M, N])


def test_io_k_not_multiple_of_32(device):
    with pytest.raises(ValueError, match="multiple of 32"):
        amm.prepare_weight(device, torch.randn(1000, 256))


@pytest.mark.parametrize("K, N, wmc", [(8, 2816, "l1"), (32, 2816, "l1"), (8, 2816, "dram"), (40, 1024, "dram"),
                                       (1000, 512, "dram")])
def test_io_k_padded(device, K, N, wmc):
    """NWT: a plain ttnn weight whose K is not a multiple of 32 runs on its padded tiles, as tt-metal (Kt of the padded
    shapes; the padding is zero in both operands). gemma4-26B's MoE combine: [1, 1, 32, 8] @ [8, 2816] from L1."""
    torch.manual_seed(0)
    memc = ttnn.L1_MEMORY_CONFIG if wmc == "l1" else ttnn.DRAM_MEMORY_CONFIG
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memc)
    a, a_q = act(device, (1, 1, 32, K), mc=memc)
    y = amm.matmul(a, t)
    w = amm._raw_weight(t, None)
    assert w.last_info["io"] == [], w.last_info
    check(f"k_padded:K{K}:N{N}:{wmc}", w, y, a_q @ ttnn.to_torch(t).float(), shape=[1, 1, 32, N])


# ---------------------------------------------------------------------------------------------- bias
@pytest.mark.parametrize("bshape", ["1x1x1xN", "1xN", "N", "1x1xMxN"])
@pytest.mark.parametrize("activation", [None, "silu", "gelu"])
@pytest.mark.parametrize("M", [32, 256])
def test_io_bias(device, bshape, activation, M):
    """act(a W + b), as ttnn.linear. NAT: a row bias ([N], [1, N], [1, 1, 1, N], bf16) is fused by BANDS / GATHER / 2D /
    1D / ROWS (NAT5) (added to the fp32 result in the kernels, before the activation); a full [M, N] bias adds it after
    the call (ttnn::add, the activation as its post-op)."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0))
    torch.manual_seed(5)
    shp = {"1x1x1xN": (1, 1, 1, N0), "1xN": (1, N0), "N": (N0,), "1x1xMxN": (1, 1, M, N0)}[bshape]
    b_t = torch.randn(*shp)
    b = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, bias=b, activation=activation)
    f = {None: lambda x: x, "silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu}[activation]
    ref = f(a_q @ w_t + ttnn.to_torch(b).float().reshape(shp))
    fused = bshape != "1x1xMxN" and w.last_info["mode"] in ("BANDS", "L1S_GATHER", "2D", "1D", "ROWS")
    assert any(s.startswith("bias:") for s in w.last_info["io"]) == (not fused), (w.last_info["mode"], w.last_info["io"])
    if bshape != "1x1xMxN" and M == 32:
        assert fused, w.last_info  # decode: BANDS, the fused bias
    check(f"bias:{bshape}:{activation}:M{M}", w, y, ref, shape=[1, 1, M, N0])


@pytest.mark.parametrize("plan, M", [("P1c1k1", 1), ("P1c1k1", 32), ("P1c1k1", 96), ("P2c1k1", 96), ("P1c1k2", 32),
                                     ("P1c1k2", 96), ("gather", 32), ("gather", 96), ("2D", 64), ("2D", 512),
                                     ("2D", 1000), ("1D", 64), ("1D", 128), ("1D", 512)])
def test_io_bias_fused_paths(device, plan, M):
    """NAT: the fused bias on the BANDS output paths: Dst (P1, no spill), several bands, the K split (band 0's
    copy-out), the GATHER program (L1 width-sharded input), 2D (the in1 sender multicasts the bias, the last K block
    adds it per subblock) and 1D (each slice core reads its own bias tiles), with silu after it."""
    w_t, w = weight(device, K0, N0)
    mc = in_mc("l1_ws", M, K0) if plan == "gather" else None
    a, a_q = act(device, (1, 1, M, K0), mc=mc)
    torch.manual_seed(6)
    b = ttnn.from_torch(torch.randn(N0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, bias=b, activation="silu", plan=plan)
    assert w.last_info["io"] == [], w.last_info["io"]
    ref = torch.nn.functional.silu(a_q @ w_t + ttnn.to_torch(b).float().reshape(1, 1, 1, N0))
    check(f"bias_fused:{plan}:M{M}", w, y, ref, shape=[1, 1, M, N0])


@pytest.mark.parametrize("M", [32, 512])
@pytest.mark.parametrize("bkind", ["bf8", "bf4", "fp32", "l1_ws", "l1_i", "out_ws", "out_bs"])
def test_io_bias_kinds(device, bkind, M):
    """NAT: the fused bias in any float dtype (its CB format), interleaved or L1 width-sharded (read through its
    TensorAccessor), and with a sharded output (as tt-metal's FUSE_BIAS): nothing converted."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0))
    torch.manual_seed(8)
    b_t = torch.randn(1, N0)
    bdt = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}.get(bkind, ttnn.bfloat16)
    bmc = {"l1_ws": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (32, N0 // 8)),
           "l1_i": ttnn.L1_MEMORY_CONFIG}.get(bkind, ttnn.DRAM_MEMORY_CONFIG)
    b = ttnn.from_torch(b_t, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=bmc)
    omc = {"out_ws": out_mc("l1_ws", M, N0), "out_bs": out_mc("l1_bs", M, N0)}.get(bkind, ttnn.DRAM_MEMORY_CONFIG)
    y = amm.linear(a, w, bias=b, activation="silu", memory_config=omc)
    assert w.last_info["io"] == [], w.last_info
    ref = torch.nn.functional.silu(a_q @ w_t + ttnn.to_torch(b).float().reshape(1, 1, 1, N0))
    check(f"bias_kind:{bkind}:M{M}", w, y, ref, shape=[1, 1, M, N0])


@pytest.mark.parametrize("plan, M", [(None, 32), ("2D", 512), ("1D", 128), (None, 1024)])
def test_io_bias_inplace(device, plan, M):
    """NAT: the fused bias on a plain DRAM-interleaved weight read in place (ceil(N / 32) % 8 == 0): the programs
    compute its columns bank-major (AMM_OUT_PERM_WB), BANDS reads each column's bias tile through AMM_OCOL, the 2D / 1D
    in1 sender through the same permutation."""
    K, N = K0, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, 1, M, K))
    torch.manual_seed(7)
    b = ttnn.from_torch(torch.randn(N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, t, bias=b, activation="silu", **({} if plan is None else {"plan": plan}))
    w = amm._raw_weight(t, None)
    assert w.layout_kind != "strips", w.layout_kind
    assert w.last_info["io"] == [], w.last_info  # fused: no "bias: added after"
    if plan is not None:
        assert w.last_info["mode"] == plan, w.last_info
    ref = torch.nn.functional.silu(a_q @ w_t + ttnn.to_torch(b).float().reshape(1, 1, 1, N))
    check(f"bias_inplace:{plan}:M{M}", w, y, ref, shape=[1, 1, M, N])


@pytest.mark.parametrize("odt, omc", [("bf8", "dram_i"), ("fp32", "dram_i"), ("bf16", "l1_ws"), ("bf8", "l1_ws")])
def test_io_bias_out(device, odt, omc):
    """bias with a converted output dtype / a sharded output, and with a batch fold"""
    M = 32
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 2, M, K0))
    b_t = torch.randn(1, 1, 1, N0)
    b = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    mc = out_mc(omc, 2 * M, N0)
    y = amm.linear(a, w, bias=b, dtype=DT[odt], memory_config=mc)
    assert y.dtype == DT[odt]
    check(f"bias_out:{odt}:{omc}", w, y, a_q @ w_t + ttnn.to_torch(b).float(), out_dt=odt, shape=[1, 2, M, N0])


# ---------------------------------------------------------------------------------------------- transposes
@pytest.mark.parametrize("M", [32, 256, 1024])
@pytest.mark.parametrize("src", ["dram_i", "l1_i", "bf8", "raw_il", "sharded"])
def test_io_transpose_a(device, M, src):
    """NAT-4: transpose_a read in place by 1D / 2D (the tt in0 sender's swapped strides, the tiles transposed in
    compute) for an interleaved [K, M] input; a sharded one is transposed first."""
    if src == "raw_il":  # a plain DRAM-interleaved ttnn weight read tile by tile (N 1100: not a multiple of 8 tiles)
        torch.manual_seed(0)
        w_t = torch.randn(K0, 1100) / math.sqrt(K0)
        w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        N = 1100
    else:
        w_t, w = weight(device, K0, N0)
        N = N0
    mc = {"l1_i": ttnn.L1_MEMORY_CONFIG,
          "sharded": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (K0, M // 8 if M >= 256 else M))}.get(src)
    if src == "sharded" and M < 256:
        pytest.skip("a width shard narrower than a tile")
    a, a_q = act(device, (1, 1, K0, M), dtype=ttnn.bfloat8_b if src == "bf8" else ttnn.bfloat16, mc=mc)
    y = amm.matmul(a, w, transpose_a=True, math_fidelity="HiFi2" if src == "raw_il" else None)
    wl = amm._raw_weight(w, "HiFi2") if src == "raw_il" else w
    io = wl.last_info["io"]
    if src == "sharded":
        assert any("transpose_a" in s for s in io), io
    else:
        assert not io, io
        assert wl.last_info["mode"] in ("1D", "2D"), wl.last_info
    check(f"transpose_a:{src}:M{M}", wl, y, a_q.transpose(-1, -2) @ w_t, shape=[1, 1, M, N])


@pytest.mark.parametrize("src", ["torch", "ttnn_dram", "ttnn_l1"])
def test_io_transpose_b(device, src):
    """transpose_b (a [N, K] weight, DeepSeek's D-I weights): prepared once (prepare_weight(..., transpose_b=True)),
    then linear(..., transpose_b=True) as with ttnn.linear. NAT: a plain DRAM-interleaved [N, K] ttnn weight is read in
    place (1D / 2D, swapped tile indices, tiles transposed in the unpacker), and (NAT-4) an L1-interleaved one; a
    transposed-prepared weight without transpose_b=True (and the reverse) is refused."""
    torch.manual_seed(0)
    K, N = K0, 768
    w_nk = torch.randn(N, K) / math.sqrt(K)
    if src == "torch":
        w = amm.prepare_weight(device, w_nk, transpose_b=True, math_fidelity="HiFi2")
    else:
        t = ttnn.from_torch(w_nk, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                            memory_config=ttnn.L1_MEMORY_CONFIG if src == "ttnn_l1" else ttnn.DRAM_MEMORY_CONFIG)
        a0, a0_q = act(device, (1, 1, 32, K))
        # (NAT-4: an L1-interleaved [N, K] weight is read in place too)
        y0 = amm.linear(a0, t, transpose_b=True)
        check(f"transpose_b:in_place:{src}", amm._raw_weight(t, None, True), y0, a0_q @ w_nk.T, shape=[1, 1, 32, N])
        w = amm.prepare_weight(device, t, transpose_b=True, math_fidelity="HiFi2")
    a, a_q = act(device, (1, 1, 32, K))
    y = amm.linear(a, w, transpose_b=True)
    with pytest.raises(ValueError, match="transpose_b"):
        amm.linear(a, w)
    check(f"transpose_b:{src}", w, y, a_q @ w_nk.T, shape=[1, 1, 32, N])


TTR_CASES = {  # runs: (M, plan) pairs; plan None = the planner's pick (forced plans checked offline to exist)
    # gpt-oss-20b packed experts (experts/weights.py: bf4 GPTQ, DRAM WIDTH_SHARDED over 8 banks, transpose_tile)
    "gptoss_dram_ws_bf4": dict(K=2880, N=2944, wdt=ttnn.bfloat4_b, w="dram_ws",
                               runs=((32, None), (32, "BANDS"), (32, "2D"))),
    # DRAM interleaved with ceil(N / 32) % 8 == 0: strips (BANDS / 1D / 2D)
    "dram_i_strips_bf8": dict(K=1024, N=1024, wdt=ttnn.bfloat8_b, w="dram_i",
                              runs=((32, None), (32, "BANDS"), (32, "2D"), (512, None), (512, "BANDS"), (512, "1D"),
                                    (512, "2D"))),
    # ROWS (large M, narrow N)
    "dram_i_rows_bf8": dict(K=512, N=256, wdt=ttnn.bfloat8_b, w="dram_i", runs=((4096, "ROWS"),)),
    # DRAM interleaved, 35 tile columns: tile by tile (1D / 2D)
    "dram_i_tiles_bf16": dict(K=1024, N=1100, wdt=ttnn.bfloat16, w="dram_i",
                              runs=((32, None), (32, "1D"), (32, "2D"), (1024, None), (1024, "2D"))),
    # L1 interleaved: tile by tile
    "l1_i_bf8": dict(K=1024, N=1024, wdt=ttnn.bfloat8_b, w="l1_i", runs=((32, None), (32, "1D"), (32, "2D"))),
    # [N, K] with transpose_b and transposed tiles: the two transposes cancel (tt-metal's get_matmul_tile)
    "nk_trb_bf8": dict(K=1024, N=768, wdt=ttnn.bfloat8_b, w="nk",
                       runs=((32, None), (32, "1D"), (32, "2D"), (512, "1D"), (512, "2D"))),
    # batched [1, B, K, N] (the batched mode)
    "batched_bf8": dict(K=256, N=384, B=8, wdt=ttnn.bfloat8_b, w="batched", runs=((32, None),)),
}


@pytest.mark.parametrize("case", list(TTR_CASES))
def test_io_transpose_tile(device, case):
    """NWT R2: a weight in 32x32 tiles stored transposed (ttnn.Tile((32, 32), transpose_tile=True), as gpt-oss's packed
    experts) is read as stored and each tile transposed in the unpacker (matmul_block's transpose, tt-metal's
    IN1_TRANSPOSE_TILE), in every program family; nothing is converted."""
    c = TTR_CASES[case]
    K, N, B = c["K"], c["N"], c.get("B", 1)
    torch.manual_seed(0)
    w_t = torch.randn(B, K, N) / math.sqrt(K) if B > 1 else torch.randn(K, N) / math.sqrt(K)
    tile = ttnn.Tile((32, 32), transpose_tile=True)
    mc, src, trb = ttnn.DRAM_MEMORY_CONFIG, w_t, False
    if c["w"] == "dram_ws":
        Np = -(-N // 256) * 256
        src = torch.zeros(K, Np)
        src[:, :N] = w_t
        mc = smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K, Np // 8))
    elif c["w"] == "l1_i":
        mc = ttnn.L1_MEMORY_CONFIG
    elif c["w"] == "nk":
        src, trb = w_t.T.contiguous(), True
    elif c["w"] == "batched":
        src = w_t.reshape(1, B, K, N)
    t = ttnn.from_torch(src, dtype=c["wdt"], layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc, tile=tile)
    assert t.tile.transpose_within_face and t.tile.transpose_of_faces
    w_dev = ttnn.to_torch(t).float()  # the weight as the device holds it (quantized), logical orientation
    w_ref = w_dev.T if trb else w_dev
    if c["w"] == "dram_ws":
        w_ref = w_ref[..., :N]
    for M, plan in c["runs"]:
        a, a_q = act(device, (1, B, M, K) if B > 1 else (1, 1, M, K))
        y = amm.matmul(a, t, transpose_b=trb, plan=plan)
        w = amm._raw_weight(t, None, trb)
        assert w.layout.ttr, "transposed tiles not recognised"
        assert w.last_info["io"] == [], w.last_info  # read in place, nothing converted
        if plan is not None:
            assert w.last_info["mode"] == plan, w.last_info
        ref = (a_q @ w_ref)[..., :N] if c["w"] != "dram_ws" else a_q @ w_ref
        got = ttnn.to_torch(y).float()[..., :N]
        p = pcc(got.reshape(ref.shape), ref)
        assert p >= (0.97 if c["wdt"] == ttnn.bfloat4_b else 0.998), f"{case} M{M} {plan}: PCC {p:.5f} ({w.last_info})"
        log_cell(f"transpose_tile:{case}:M{M}:{plan}", w, p)


# ---------------------------------------------------------------------------------------------- ttnn.linear arguments
def ckc(device, fid, fp32=True, l1acc=True, approx=False):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fid, math_approx_mode=approx,
                                                  fp32_dest_acc_en=fp32, packer_l1_acc=l1acc)


@pytest.mark.parametrize("fp32, l1acc, approx", [(True, True, False), (False, True, False), (False, False, True),
                                                 (True, False, True)])
def test_io_compute_kernel_config(device, fp32, l1acc, approx):
    """compute_kernel_config: math_fidelity sets a plain weight's fidelity (and must match a prepared weight's);
    fp32_dest_acc_en is honoured (ISR-7: False runs a bf16 Dst and bf16 partials); packer_l1_acc / math_approx_mode
    are accepted."""
    K, N = K0, 2048  # N tiles % 8 == 0: the plain DRAM-interleaved weight is read in place
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, 1, 32, K))
    y = amm.linear(a, t, compute_kernel_config=ckc(device, ttnn.MathFidelity.HiFi4, fp32, l1acc, approx))
    p = pcc(ttnn.to_torch(y).float(), a_q @ w_t)
    assert p >= 0.998
    log_cell(f"ckc:fp32={fp32}:l1acc={l1acc}:approx={approx}", amm._raw_weight(t, "HiFi4"), p)
    w = amm.prepare_weight(device, w_t, math_fidelity="LoFi")
    with pytest.raises(ValueError, match="prepared with"):
        amm.linear(a, w, compute_kernel_config=ckc(device, ttnn.MathFidelity.HiFi4))
    y = amm.linear(a, w, compute_kernel_config=ckc(device, ttnn.MathFidelity.LoFi, fp32, l1acc, approx))
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_t) >= 0.99


def test_io_program_config(device):
    """program_config: its tuning fields are ignored (automatmul plans its own grid and blocking), fused_activation is
    taken. USE: a config whose grid is smaller than the device's worker grid is refused (the cores it leaves free would
    be used); core_grid is refused, both with a ValueError naming sub_device_id."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, 32, K0))
    g = device.compute_with_storage_grid_size()
    silu = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
    small = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(8, 4), in0_block_w=4, out_subblock_h=1, out_subblock_w=1, out_block_h=1,
        out_block_w=1, per_core_M=1, per_core_N=1, fuse_batch=True, fused_activation=silu, mcast_in0=True)
    with pytest.raises(ValueError, match="smaller than the device"):
        amm.linear(a, w, program_config=small)
    pc1d = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), in0_block_w=4, out_subblock_h=1, out_subblock_w=1, out_block_h=1,
        out_block_w=1, per_core_M=1, per_core_N=1, fuse_batch=True, fused_activation=silu, mcast_in0=True)
    y = amm.linear(a, w, program_config=pc1d)
    check("program_config:1d+silu", w, y, torch.nn.functional.silu(a_q @ w_t))
    with pytest.raises(ValueError, match="core_grid"):
        amm.linear(a, w, program_config=pc1d, core_grid=ttnn.CoreGrid(y=4, x=8))
    pcd = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=4, per_core_M=1, per_core_N=4,
                                                                      fused_activation=None)
    y = amm.linear(a, w, program_config=pcd)
    check("program_config:dram_sharded", w, y, a_q @ w_t)
    pc2d = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), in0_block_w=2, out_subblock_h=1, out_subblock_w=4, out_block_h=1,
        out_block_w=4, per_core_M=1, per_core_N=4, transpose_mcast=False,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    y = amm.linear(a, w, program_config=pc2d)
    check("program_config:2d+relu", w, y, torch.relu(a_q @ w_t))
    with pytest.raises(ValueError, match="differ"):
        amm.linear(a, w, program_config=pc2d, activation="silu")


# ---------------------------------------------------------------------------------------------- preallocated output
@pytest.mark.parametrize("kind", ["native", "native_l1ws", "bf8", "fp32_no_dtype", "l1_i", "dram_ws", "row_major",
                                  "batched"])
def test_io_output_tensor(device, kind):
    """a preallocated output: written in place when it is the default output's spec, else filled by a copy."""
    M = 32
    w_t, w = weight(device, K0, N0)
    shape = (1, 2, M, K0) if kind == "batched" else (1, 1, M, K0)
    a, a_q = act(device, shape)
    oshape = list(shape[:-1]) + [N0]
    dt, layout, mc = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    if kind == "native_l1ws":
        mc = out_mc("l1_ws", M, N0)
    elif kind == "bf8":
        dt = ttnn.bfloat8_b
    elif kind == "fp32_no_dtype":
        dt = ttnn.float32
    elif kind == "l1_i":
        mc = ttnn.L1_MEMORY_CONFIG
    elif kind == "dram_ws":
        mc = out_mc("dram_ws", M, N0)
    elif kind == "row_major":
        layout = ttnn.ROW_MAJOR_LAYOUT
    out = ttnn.from_torch(torch.zeros(*oshape), dtype=dt, layout=layout, device=device, memory_config=mc)
    y = amm.linear(a, w, optional_output_tensor=out)
    assert y is out
    copied = any("preallocated" in s for s in w.last_info["io"])
    # (NAT: a bf8 output_tensor is written in place: the kernels pack bf8)
    # (NAT12b / NAT17: a ROW_MAJOR output_tensor is written in place by the row-major programs, or by the tiled plan +
    # to_layout + a copy where that route is priced cheaper)
    rm_copied = any("to_layout" in s for s in w.last_info["io"])
    assert copied == (kind == "dram_ws" or (kind == "row_major" and rm_copied)), w.last_info["io"]
    check(f"output_tensor:{kind}", w, out, a_q @ w_t, out_dt={ttnn.bfloat8_b: "bf8", ttnn.float32: "fp32"}.get(dt, "bf16"))


# ---------------------------------------------------------------------------------------------- trace, program cache
@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 << 20}], indirect=True)
def test_io_trace_and_cache(device):
    """converted calls (bf8 input, batch fold, bias, bf8 output into L1 width shards) are traceable: two warm-up calls
    plan once, the trace replays bit-identically to an untraced call."""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 2, 16, K0), dtype=ttnn.bfloat8_b)
    b = ttnn.from_torch(torch.randn(1, 1, 1, N0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    mc = out_mc("l1_ws", 64, N0)
    kw = dict(bias=b, dtype=ttnn.bfloat8_b, memory_config=mc, activation="silu")
    stats = getattr(amm._N, "automatmul_matmul_stats", None)
    s0 = stats()["planned"] if stats else 0
    ref = ttnn.to_torch(amm.linear(a, w, **kw)).float()
    ttnn.to_torch(amm.linear(a, w, **kw))
    if s0:
        assert stats()["planned"] - s0 == 1
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y = amm.linear(a, w, **kw)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        assert torch.equal(ttnn.to_torch(y).float(), ref)
    ttnn.release_trace(device, tid)
    exp = torch.nn.functional.silu(a_q @ w_t + ttnn.to_torch(b).float())
    log_cell("trace:bf8_in+fold+bias+silu+bf8_l1ws_out", w, pcc(ref, exp))
    assert pcc(ref, exp) >= 0.997


# ---------------------------------------------------------------------------------------------- weights
@pytest.mark.parametrize("kind", ["dram_i_n256", "dram_ws", "dram_i_n1100", "l1_i", "row_major", "fp32",
                                  "dram_hs"])
def test_io_weight_kinds(device, kind):
    """plain ttnn weights: read in place (DRAM interleaved: strips when ceil(N / 32) % 8 == 0, else tile by tile (NAT);
    DRAM WIDTH_SHARDED); any other weight is refused by matmul with the prepare_weight call that converts it once."""
    K = K0
    N = 1100 if kind == "dram_i_n1100" else 1024  # 1100: 35 tiles, not a multiple of 8 (1000 is 32 tiles: in place)
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    mc, layout, dt = ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT, ttnn.bfloat8_b
    if kind == "dram_ws":
        mc = smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K, N // 8))
    elif kind == "dram_hs":
        mc = smc(TM.HEIGHT_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K // 8, N))
    elif kind == "l1_i":
        mc = ttnn.L1_MEMORY_CONFIG
    elif kind == "row_major":
        layout, dt = ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16
    elif kind == "fp32":
        dt = ttnn.float32
    t = ttnn.from_torch(w_t, dtype=dt, layout=layout, device=device, memory_config=mc)
    a, a_q = act(device, (1, 1, 32, K))
    # (NAT-4: L1 and fp32 weights; NAT6: a DRAM HEIGHT_SHARDED weight, tile by tile through its accessor)
    in_place = kind in ("dram_i_n256", "dram_ws", "dram_i_n1100", "l1_i", "fp32", "dram_hs")
    if in_place:
        y = amm.linear(a, t)
        p = pcc(ttnn.to_torch(y).float(), a_q @ w_t)
        assert p >= 0.998
        log_cell(f"weight:{kind}", amm._raw_weight(t, None), p)
    else:
        with pytest.raises(ValueError, match="prepare_weight"):
            amm.linear(a, t)
    w = amm.prepare_weight(device, t, math_fidelity="HiFi2")
    y = amm.linear(a, w)
    check(f"weight:{kind}:prepared", w, y, a_q @ w_t, shape=[1, 1, 32, N])


@pytest.mark.parametrize("M", [32, 128, 512, 1024])
@pytest.mark.parametrize("N, trb", [(1100, False), (4120, False), (768, True), (1100, True)])
def test_io_weight_tiles(device, N, trb, M):
    """NAT: plain DRAM-interleaved weights read tile by tile in place, as tt-metal reads them: ceil(N / 32) % 8 != 0
    (35 / 129 tile columns: a column's tiles change bank every K row), and [N, K] weights with transpose_b (swapped
    tile indices, each tile transposed in the unpacker). 1D at M <= 512 (also one row tile), 2D at any M; with a bias."""
    K = K0
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t.T.contiguous() if trb else w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                        device=device)
    a, a_q = act(device, (1, 1, M, K))
    b = ttnn.from_torch(torch.randn(N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, t, bias=b, transpose_b=trb)
    w = amm._raw_weight(t, None, trb)
    assert w.layout.il and w.layout.trb == trb, (w.layout.il, w.layout.trb)
    assert w.last_info["mode"] in ("1D", "2D"), w.last_info
    assert w.last_info["io"] == [], w.last_info  # the bias fused, nothing converted
    ref = a_q @ w_t + ttnn.to_torch(b).float().reshape(1, 1, 1, N)
    check(f"weight_tiles:N{N}:trb{int(trb)}:M{M}", w, y, ref, shape=[1, 1, M, N])
    for plan in ("1D", "2D"):
        if plan == "1D" and M > 512:
            continue
        y = amm.linear(a, t, bias=b, transpose_b=trb, plan=plan)
        assert w.last_info["mode"] == plan, w.last_info
        check(f"weight_tiles:N{N}:trb{int(trb)}:M{M}:{plan}", w, y, ref, shape=[1, 1, M, N])


@pytest.mark.parametrize("M", [32, 512])
@pytest.mark.parametrize("act_name", ["selu", "softplus"])
def test_io_act_selu_softplus(device, act_name, M):
    """NAT round 3: fused selu / softplus (tt-metal's own SFPU forms through ActivationApplyHelper), as
    ttnn.linear(activation=...) and as program_config.fused_activation"""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0))
    f = {"selu": torch.nn.functional.selu, "softplus": torch.nn.functional.softplus}[act_name]
    y = amm.linear(a, w, activation=act_name)
    assert w.last_info["io"] == [], w.last_info
    check(f"act:{act_name}:M{M}", w, y, f(a_q @ w_t), shape=[1, 1, M, N0])
    y2 = amm.linear(a, w, activation=ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, act_name.upper())))
    check(f"act:{act_name}:unary:M{M}", w, y2, f(a_q @ w_t), shape=[1, 1, M, N0])


@pytest.mark.parametrize("dt", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_io_bfp_tiny_tiles_refused(device, dt):
    """block-float activations in 8x32 tiles are refused (tt-metal refuses them too, and ttnn's typecast of them to bf16
    returns wrong data on Blackhole; DESIGN NAT-5)."""
    w_t, w = weight(device, K0, N0)
    a, _ = act(device, (1, 1, 8, K0), dtype=dt, tile=(8, 32))
    with pytest.raises(ValueError, match="8x32 tiles is not supported"):
        amm.matmul(a, w)


@pytest.mark.parametrize("odt", [ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("M", [8, 32])
def test_io_tiny_typecast_out_refused(device, odt, M):
    """NAT11: a block-float output from 8x32-tile input would be converted from bf16 by ttnn::typecast, which writes one
    32x32 page per input tile into its ceil(M / 32)-row output buffer (4x for 8x32): refused before the matmul runs, and
    the next buffer (a sentinel) is unchanged"""
    w_t, w = weight(device, K0, N0)
    a, _ = act(device, (1, 1, M, K0), tile=(8, 32))
    s_t = torch.full((1, 1, 32, 32 * 256), 7.0)
    s = ttnn.from_torch(s_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="writes past its output buffer"):
        amm.matmul(a, w, dtype=odt)
    assert torch.equal(ttnn.to_torch(s).float(), s_t)


@pytest.mark.parametrize("dt", ["bf8", "bf4"])
@pytest.mark.parametrize("M", [16, 32, 64, 256])
@pytest.mark.parametrize("mc", ["dram_i", "l1_i"])
@pytest.mark.parametrize("w_kind", ["prepared", "raw_strips"])
def test_io_bfp_tiny_tiles(device, dt, M, mc, w_kind):
    """NAT-4 (NAT-5): block-float activations in 16x32 tiles read as they are by the tiny-tile plans (the pages at the
    buffer's aligned page size, 576 / 320 B in DRAM), bf16 output."""
    if w_kind == "raw_strips":
        torch.manual_seed(0)
        w_t = torch.randn(K0, N0) / math.sqrt(K0)
        w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    else:
        w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0), dtype=DT[dt], tile=(16, 32),
                 mc=ttnn.L1_MEMORY_CONFIG if mc == "l1_i" else None)
    y = amm.matmul(a, w, dtype=ttnn.bfloat16, math_fidelity="HiFi2" if w_kind == "raw_strips" else None)
    wl = amm._raw_weight(w, "HiFi2") if w_kind == "raw_strips" else w
    assert not wl.last_info["io"], wl.last_info["io"]
    check(f"tiny_bfp:{dt}:{mc}:{w_kind}:M{M}", wl, y, a_q.reshape(M, K0) @ w_t)


@pytest.mark.parametrize("odt", ["bf8", "bf4"])
@pytest.mark.parametrize("M", [16, 64])
def test_io_bfp_tiny_out(device, odt, M):
    """bf8 activation in 16x32 tiles with a block-float output (tt-metal's dtype=None default): correct either way; the
    io record says whether it was packed natively or typecast"""
    w_t, w = weight(device, K0, N0)
    a, a_q = act(device, (1, 1, M, K0), dtype=ttnn.bfloat8_b, tile=(16, 32))
    y = amm.matmul(a, w, dtype=DT[odt])
    assert y.dtype == DT[odt] and list(y.tile.tile_shape) == [16, 32], (y.dtype, y.tile)
    check(f"tiny_bfp_out:{odt}:M{M}", w, y, a_q.reshape(M, K0) @ w_t, out_dt=odt)


@pytest.mark.parametrize("kind", ["l1_ws", "l1_hs", "l1_bs", "l1_i_n1100", "fp32_n1100", "fp32_ws", "fp32_l1", "fp32_i",
                                  "fp32_ws3"])
@pytest.mark.parametrize("M", [32, 512])
def test_io_weight_l1_fp32(device, kind, M):
    """NAT-4: L1 weights (interleaved or sharded) and float32 weights read in place: tile by tile (1D / 2D), a float32
    weight in DRAM as strips where its layout is one (interleaved with ceil(N/32) % 8 == 0: fp32_i; tt-metal's
    DRAM-sharded layout: fp32_ws, fp32_ws3 with a partial last shard), any mode."""
    K, N = K0, 1100 if kind.endswith("n1100") else (1200 if kind == "fp32_ws3" else N0)  # ws3: 38 tiles, shards 7 x 5 + 3
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    dt = ttnn.float32 if kind.startswith("fp32") else ttnn.bfloat8_b
    mc = {"l1_ws": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 3), (K, N // 32)),
          "l1_hs": smc(TM.HEIGHT_SHARDED, BT.L1, crs(0, 0, 7, 3), (K // 32, N)),
          "l1_bs": smc(TM.BLOCK_SHARDED, BT.L1, crs(0, 0, 3, 3), (K // 4, N // 4)),
          "l1_i_n1100": ttnn.L1_MEMORY_CONFIG, "fp32_l1": ttnn.L1_MEMORY_CONFIG,
          "fp32_ws": smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K, N // 8)),
          "fp32_ws3": smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K, 160))}.get(kind, ttnn.DRAM_MEMORY_CONFIG)
    t = ttnn.from_torch(w_t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    a, a_q = act(device, (1, 1, M, K))
    if kind == "l1_hs":  # tt-metal refuses an L1 height-sharded weight in every config: refused here too
        with pytest.raises(ValueError, match="HEIGHT_SHARDED"):
            amm.linear(a, t)
        return
    y = amm.linear(a, t, math_fidelity="HiFi4" if dt == ttnn.float32 else "HiFi2")
    w = amm._raw_weight(t, "HiFi4" if dt == ttnn.float32 else "HiFi2")
    assert not w.last_info["io"], w.last_info["io"]
    if kind not in ("fp32_i", "fp32_ws", "fp32_ws3"):
        assert w.last_info["mode"] in ("1D", "2D"), w.last_info
    check(f"weight:{kind}:M{M}", w, y, a_q @ ttnn.to_torch(t).float().reshape(K, N), shape=[1, 1, M, N])


@pytest.mark.parametrize("N", [1024, 1100])
@pytest.mark.parametrize("M", [32, 512])
def test_io_prepare_fp32(device, M, N):
    """A float32 weight through prepare_weight keeps float32: uploaded DRAM-interleaved and read in place (the strip
    layout has no float32 tiles; ISR-7's Galaxy CMP hit the old dtype refusal on this path)."""
    torch.manual_seed(0)
    w_t = torch.randn(K0, N) / math.sqrt(K0)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.float32, math_fidelity="HiFi4")
    assert w.W.dtype == ttnn.float32
    a, a_q = act(device, (1, 1, M, K0))
    y = amm.linear(a, w)
    assert not w.last_info["io"], w.last_info["io"]
    check(f"prepare_fp32:N{N}:M{M}", w, y, a_q @ w_t, shape=[1, 1, M, N])


@pytest.mark.parametrize("rect", [(0, 0, 7, 3), (2, 2, 9, 7)])
@pytest.mark.parametrize("M", [32, 512])
@pytest.mark.parametrize("w_kind", ["prepared", "raw_il"])
def test_io_sub_device(device, rect, M, w_kind):
    """NAT-4: sub_device_id: planned and run on the sub-device's worker rectangle (1D / 2D programs translated to it);
    a program core outside the loaded sub-device would fail at launch."""
    if w_kind == "raw_il":
        torch.manual_seed(0)
        w_t = torch.randn(K0, 1100) / math.sqrt(K0)
        w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        N = 1100
    else:
        w_t, w = weight(device, K0, N0)
        N = N0
    a, a_q = act(device, (1, 1, M, K0))
    sd = ttnn.SubDevice([crs(*rect)])
    mgr = device.create_sub_device_manager([sd], 0)
    device.load_sub_device_manager(mgr)
    try:
        y = amm.matmul(a, w, sub_device_id=ttnn.SubDeviceId(0), math_fidelity="HiFi2" if w_kind == "raw_il" else None)
        wl = amm._raw_weight(w, "HiFi2") if w_kind == "raw_il" else w
        assert not wl.last_info["io"], wl.last_info["io"]
        assert wl.last_info["mode"] in ("1D", "2D"), wl.last_info
        check(f"sub_device:{rect}:{w_kind}:M{M}", wl, y, a_q.reshape(M, K0) @ w_t, shape=[1, 1, M, N])
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(mgr)


@pytest.mark.parametrize("B, M, K, N, trb", [(16, 32, 128, 512, False), (16, 32, 512, 128, False),
                                           (4, 32, 1024, 2048, False), (8, 128, 256, 384, False),
                                           (16, 32, 128, 512, True)])
def test_io_batched_weight(device, B, M, K, N, trb):
    """NAT round 3: a batched weight [1, B, K, N] (per head / per expert, as DeepSeek's wkv_b) read in place by the
    batched mode: every core its own in0 / in1 sender over a slice of the batches and the columns; [B, N, K] with
    transpose_b too."""
    torch.manual_seed(0)
    w_t = torch.randn(1, B, K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t.transpose(-1, -2).contiguous() if trb else w_t, dtype=ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, B, M, K))
    y = amm.matmul(a, t, transpose_b=trb)
    w = amm._raw_weight(t, None, trb)
    assert w.layout.batch == B and w.last_info["io"] == [], w.last_info
    check(f"batched:B{B}:M{M}:K{K}:N{N}:trb{int(trb)}", w, y, a_q @ ttnn.to_torch(t).float().transpose(-1, -2)
          if trb else a_q @ ttnn.to_torch(t).float(), shape=[1, B, M, N])


BATCHED_L1 = {
    # qwen36 GDN decode recurrence (gated_deltanet ttnn_delta_rule_ops.py:459 / 474): k_row / q_row [B, H, 1, 128] @
    # the fp32 state h [B, H, 128, 128] in L1 interleaved
    "gdn_fp32_state": dict(lead=(4, 8), M=1, K=128, N=128, wdt=ttnn.float32, idt=ttnn.float32, w="l1_i", trb=False),
    "gdn_bf16_in": dict(lead=(4, 8), M=1, K=128, N=128, wdt=ttnn.float32, idt=ttnn.bfloat16, w="l1_i", trb=False),
    # attention scores Q K^T: [1, H, 32, 128] @ K [1, H, 256, 128]^T (transpose_b), K in L1 interleaved
    "attn_qkt": dict(lead=(1, 8), M=32, K=128, N=256, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_i", trb=True),
    # P V: [1, H, 32, 256] @ V [1, H, 256, 128], V L1 HEIGHT_SHARDED one head per core (tt-metal's reuse config)
    "attn_pv_hs": dict(lead=(1, 8), M=32, K=256, N=128, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_hs", trb=False),
    # PV (DESIGN 2.43 PV): 32 heads on three grid rows (num_cores_to_corerangeset, row-wise), d 64; the output and the
    # activation in DRAM (the in0 reads on NoC0, the posted output on NoC1 when the NoCs are swapped)
    "attn_pv_hs32": dict(lead=(1, 32), M=32, K=1024, N=64, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_hs", trb=False),
    "attn_pv_hs_dout": dict(lead=(1, 8), M=32, K=256, N=128, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_hs", trb=False,
                            out="dram"),
    "attn_pv_hs_din": dict(lead=(1, 8), M=32, K=256, N=128, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_hs", trb=False,
                           inp="dram"),
    # V L1 BLOCK_SHARDED with one shard column (8 heads down grid column 0): whole batches per shard, as tt's reuse config
    "attn_pv_bs_col": dict(lead=(1, 8), M=32, K=256, N=128, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_bs", trb=False),
    # Q K^T with K stored as K^T [1, H, d, S], batch-sharded (tt-metal's reuse config takes it as its in1 CB)
    "attn_qkt_hs": dict(lead=(1, 8), M=32, K=128, N=256, wdt=ttnn.bfloat16, idt=ttnn.bfloat16, w="l1_hs", trb=False),
}


@pytest.mark.parametrize("case", list(BATCHED_L1))
def test_io_batched_weight_l1(device, case):
    """NWT R3: batched second operands in L1 (runtime operands: a GDN recurrence's fp32 state, attention's K / V),
    interleaved or sharded by batch, any float dtype, read in place by the batched mode's L1 variants (NWT-3, DESIGN
    2.43: whole batches per core, the L1 output flushed, the weight stream over both NoCs, a batch-sharded weight taken
    in place as the in1 CB on its shard cores; PV: the NoCs swapped where the routes favour it). Native since PV."""
    c = BATCHED_L1[case]
    lead, M, K, N = c["lead"], c["M"], c["K"], c["N"]
    B = lead[0] * lead[1]
    torch.manual_seed(0)
    w_t = torch.randn(*lead, K, N) / math.sqrt(K)
    src = w_t.transpose(-1, -2).contiguous() if c["trb"] else w_t
    if c["w"] == "l1_hs":
        grid = ttnn.num_cores_to_corerangeset(B, device.compute_with_storage_grid_size(), True)
        mc = smc(TM.HEIGHT_SHARDED, BT.L1, grid, (K, N))
    elif c["w"] == "l1_bs":
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, B - 1))})
        mc = smc(TM.BLOCK_SHARDED, BT.L1, grid, (K, N))
    else:
        mc = ttnn.L1_MEMORY_CONFIG
    t = ttnn.from_torch(src, dtype=c["wdt"], layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    a, a_q = act(device, (*lead, M, K), dtype=c["idt"],
                 mc=ttnn.DRAM_MEMORY_CONFIG if c.get("inp") == "dram" else ttnn.L1_MEMORY_CONFIG)
    y = amm.matmul(a, t, transpose_b=c["trb"], compute_kernel_config=ckc(device, ttnn.MathFidelity.HiFi2),
                   memory_config=ttnn.DRAM_MEMORY_CONFIG if c.get("out") == "dram" else ttnn.L1_MEMORY_CONFIG)
    w = amm._raw_weight(t, "HiFi2", c["trb"])
    assert w.layout.batch == B and w.layout.l1_banks > 0, (w.layout.batch, w.layout.l1_banks)
    assert w.last_info["io"] == [], w.last_info
    w_dev = ttnn.to_torch(t).float()
    ref = a_q @ (w_dev.transpose(-1, -2) if c["trb"] else w_dev)
    check(f"batched_l1:{case}", w, y, ref, out_dt="fp32" if c["idt"] == ttnn.float32 else "bf16",
          shape=[*lead, M, N])


def test_io_batched_weight_l1_inplace_moves(device):
    """NWT-3 INPLACE: a batch-sharded L1 weight is the program's in1 CB (globally allocated on the shards). The cached
    program serves every same-spec weight: the CB's address follows the call's weight (native_override), so a second
    weight at another address, then the first again, all compute with their own values (none reads a moved shard)."""
    B, M, K, N = 8, 32, 256, 128
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(B - 1, 0))})
    mc = smc(TM.HEIGHT_SHARDED, BT.L1, grid, (K, N))
    torch.manual_seed(1)
    a, a_q = act(device, (1, B, M, K), dtype=ttnn.bfloat16, mc=ttnn.L1_MEMORY_CONFIG)
    k = ckc(device, ttnn.MathFidelity.HiFi2)

    def weight(seed):
        torch.manual_seed(seed)
        return ttnn.from_torch(torch.randn(1, B, K, N) / math.sqrt(K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=device, memory_config=mc)

    t1 = weight(2)
    filler = ttnn.from_torch(torch.zeros(1, 1, 32 * B, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=device, memory_config=mc)  # the next weight's shards land elsewhere
    t2 = weight(3)
    assert t1.buffer_address() != t2.buffer_address()
    for t in (t1, t2, t1):
        y = amm.matmul(a, t, compute_kernel_config=k, memory_config=ttnn.L1_MEMORY_CONFIG)
        w = amm._raw_weight(t, "HiFi2", False)
        assert w.layout.l1_bps == 1 and len(w.layout.l1_shard_cores) == B, (w.layout.l1_bps, w.layout.l1_shard_cores)
        check("batched_l1_inplace_moves", w, y, a_q @ ttnn.to_torch(t).float(), shape=[1, B, M, N])
        ttnn.deallocate(y)
    ttnn.deallocate(filler)


@pytest.mark.parametrize("B, M, K, N", [(16, 32, 128, 512), (16, 32, 512, 128)])
def test_io_batched_dram_sharded_io(device, B, M, K, N):
    """NAT-13 / 14: tt-metal's batched DRAM-sharded I/O (DeepSeek's wkv_b): the weight DRAM height-sharded by batch
    over the 8 banks, the activation and the output L1 height-sharded on the bank workers; all three read / written in
    place by the batched mode (the activation through its TensorAccessor), nothing converted."""
    TM, BT = ttnn.TensorMemoryLayout, ttnn.BufferType
    nb = 8
    bpc = -(-B // nb)
    opt = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in opt])
    wmc = ttnn.MemoryConfig(TM.HEIGHT_SHARDED, BT.DRAM, ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))}), [bpc * K, N],
        ttnn.ShardOrientation.ROW_MAJOR))
    amc = ttnn.MemoryConfig(TM.HEIGHT_SHARDED, BT.L1, ttnn.ShardSpec(cores, [bpc * M, K], ttnn.ShardOrientation.ROW_MAJOR))
    omc = ttnn.MemoryConfig(TM.HEIGHT_SHARDED, BT.L1, ttnn.ShardSpec(cores, [bpc * M, N], ttnn.ShardOrientation.ROW_MAJOR))
    torch.manual_seed(0)
    w_t = torch.randn(1, B, K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=wmc)
    a_t = torch.randn(1, B, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=amc)
    a_q = ttnn.to_torch(a).float()
    y = amm.matmul(a, t, memory_config=omc)
    w = amm._raw_weight(t, None)
    assert w.layout.batch == B and w.layout.bpb == bpc and w.last_info["io"] == [], w.last_info
    assert y.memory_config().memory_layout == TM.HEIGHT_SHARDED and y.memory_config().buffer_type == BT.L1
    check(f"batched_dsio:B{B}:M{M}:K{K}:N{N}", w, y, a_q @ ttnn.to_torch(t).float(), shape=[1, B, M, N])


def test_io_die_columns(device):
    """HRV2 (DESIGN.md 2.53): planning does not depend on the die's harvest. A weight wrapped on a live die is planned on
    the column model (WeightLayout.phys_x: Tensix columns 1-6, 10, 11, ..., the same on every die), its east banks'
    readers start at column 7 (east of the DRAM column on every die) and their rows are tt-metal's anchors'. The die's
    own columns (die_phys_x, from tt-metal's harvest-aware NoC hop distances; the broadcast guard's): HRV3 (DESIGN.md
    2.115) every layout the hop distances fit, at least one (the true one), more when they fix the columns only up to a
    shift (a grid using neither column 7 nor 16, or neither 1 nor 10). Each is one column per logical column, ascending,
    all Tensix columns (1-7, 10-16), as many west of the DRAM column (x < 9) as tt-metal's east DRAM anchor says, and at
    tt-metal's NoC0 hop distances from logical column 0."""
    W = ttnn.from_torch(torch.randn(K0, N0), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    lay = amm._raw_weight(W, "HiFi2").layout
    west = max(6, lay.gx - 7)
    model = (list(range(1, west + 1)) + list(range(10, 17)))[: lay.gx]
    assert list(lay.phys_x) == model, list(lay.phys_x)
    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    for x, y, b, j in lay.readers:
        assert y == anchors[b].y and x == (0 if anchors[b].x == 0 else 7) + j, (x, y, b, j, anchors[b])
    hop = ttnn._ttnn.multi_device.experimental.get_worker_noc_hop_distance
    d = [hop(device, ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x, 0), ttnn.NOC.NOC_0) for x in range(lay.gx)]
    fits = [list(px) for px in lay.die_phys_x]
    assert len(fits) >= 1, fits
    assert len(fits) == len(set(map(tuple, fits))), fits
    for px in fits:
        assert len(px) == lay.gx, px
        assert all(a < b for a, b in zip(px, px[1:])), px
        assert all(1 <= c <= 7 or 10 <= c <= 16 for c in px), px
        assert sum(1 for c in px if c < 9) == anchors[4].x, (px, anchors[4].x)
        assert [(c - px[0]) % 17 for c in px] == d, (px, d)


# ---------------------------------------------------------------------------------------------- refusals
def test_io_refusals(device):
    """what stays refused, each with a ValueError before anything runs"""
    w_t, w = weight(device, K0, N0)
    a, _ = act(device, (1, 1, 32, K0))
    cases = {
        "global_cb": (dict(global_cb=object()), "global_cb"),
        "int output dtype": (dict(dtype=ttnn.uint32), "output dtype"),
        "height-sharded output without spec": (dict(memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG), "shard spec"),
        "block-sharded output without spec": (dict(memory_config=ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG), "shard spec"),
        "output_tile": (dict(output_tile=ttnn.Tile((16, 32))), "output_tile"),
        "bias with swiglu": None,
        "activation": (dict(activation="not_an_activation"), "not supported"),  # (NAT12: "exp" is fused)
        "core_grid": (dict(core_grid=ttnn.CoreGrid(y=4, x=8)), "core_grid"),
        "prefetcher_pipes": (dict(prefetcher_pipes=[object()]), "prefetcher_pipes"),
    }
    for name, c in cases.items():
        if c is None:
            continue
        kw, match = c
        with pytest.raises(ValueError, match=match):
            amm.linear(a, w, **kw)
    short, _ = act(device, (1, 1, 32, K0 - 32))
    with pytest.raises(ValueError, match="does not match weight K"):
        amm.linear(short, w)
    ai = ttnn.from_torch(torch.randint(0, 9, (1, 1, 32, K0)).int(), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT,
                         device=device)
    with pytest.raises(ValueError, match="input dtype"):
        amm.linear(ai, w)
    bad = ttnn.from_torch(torch.zeros(1, 1, 64, N0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="output_tensor must be"):
        amm.linear(a, w, optional_output_tensor=bad)
    g = torch.randn(K0, 256)
    wp = amm.prepare_weight(device, (g, g), swiglu=True)
    b = ttnn.from_torch(torch.randn(1, 1, 1, 256), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="swiglu"):
        amm.linear(a, wp, activation="swiglu", bias=b)
    # GCL4: SwiGLU on a ttnn weight read in place (DRAM interleaved, Nt % 8 == 0: read as permuted strips) is refused
    # before C++ (native matmul()'s TT_FATAL on a SwiGLU over permuted columns is never reached from Python)
    wr = ttnn.from_torch(torch.randn(K0, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for f in (amm.linear, amm.matmul):
        with pytest.raises(ValueError, match="paired weight"):
            f(a, wr, activation="swiglu")
    log_cell("refusals", w, 1.0, refused=sorted(cases))


# ---------------------------------------------------------------------------------------------- the models' calls
def _dram_ws_weight(device, w_t, dtype=ttnn.bfloat8_b, banks=8):
    K, N = w_t.shape
    Np = -(-N // (32 * banks)) * 32 * banks  # tt_transformers' create_dram_sharded_mem_config pads N to the banks
    wp = torch.zeros(K, Np)
    wp[:, :N] = w_t
    mc = smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, banks - 1, 0), (K, Np // banks))
    return ttnn.from_torch(wp.reshape(1, 1, K, Np), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device,
                           memory_config=mc), wp


MODEL_CASES = {
    # tt_transformers decode QKV / MLP: L1 width-sharded in, DRAM-sharded weight, L1_WIDTH_SHARDED out (no spec),
    # DRAM-sharded program config, HiFi2 fp32 acc
    "ttt_decode_dsh": dict(shape=(1, 1, 32, 2048), N=3072, in_mc="ws16", w="dram_ws", out=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                           pc="dsh", ckc=("HiFi2", True)),
    # tt_transformers w2 decode: bf8 in0 L1 width-sharded, bf16 out L1 width-sharded
    "ttt_decode_w2_bf8in": dict(shape=(1, 1, 32, 3584), N=2048, idt=ttnn.bfloat8_b, in_mc="ws16", w="dram_ws",
                                out=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, odt=ttnn.bfloat16, pc="dsh", ckc=("HiFi2", False)),
    # tt_transformers prefill: [1, S / 512, 512, K] D-I, the decode DRAM-sharded weight, 2D program config
    "ttt_prefill_fold": dict(shape=(1, 2, 512, 2048), N=3072, w="dram_ws", out=ttnn.DRAM_MEMORY_CONFIG, pc="2d",
                             ckc=("LoFi", False)),
    # Llama Galaxy on BH (no prefetcher): D-I in, D-I weight, D-I bf8 out
    "llama_glx_bh_decode": dict(shape=(1, 1, 32, 2048), N=3584, w="dram_i", wdt=ttnn.bfloat4_b, odt=ttnn.bfloat8_b,
                                ckc=("LoFi", False)),
    # Llama Galaxy prefill w2: bf8 in0 D-I, bf8 out, 2D program config
    "llama_glx_prefill_w2": dict(shape=(1, 1, 1024, 3584), N=2048, idt=ttnn.bfloat8_b, w="dram_i", odt=ttnn.bfloat8_b,
                                 pc="2d", ckc=("HiFi2", False)),
    # DeepSeek decode MLA wq_kv_a: L1-WS in on 7 cores [32, 128], DRAM-sharded weight [896, 2112]
    "ds_mla_wqkva": dict(shape=(1, 1, 32, 896), N=2112, in_mc="ws7", w="dram_ws", out="ws_out", pc="dsh",
                         ckc=("LoFi", True)),
    # DeepSeek lm head / gate: transpose_b D-I [N, K] weight, L1-I in and out
    "ds_transpose_b": dict(shape=(1, 1, 32, 1024), N=512, in_mc="l1", w="nk", out=ttnn.L1_MEMORY_CONFIG,
                           ckc=("HiFi2", True)),
    # gpt-oss router: rank-2 [T, 2880] with bias, L1 out
    "gptoss_router_rank2_bias": dict(shape=(32, 2880), N=32 * 8, w="dram_i", bias=True, out=ttnn.L1_MEMORY_CONFIG),
    # gpt-oss prefill QKV: bf8 D-I in, 1-D bias, bf16 out
    "gptoss_qkv_bf8_bias1d": dict(shape=(1, 1, 128, 2880), N=1280, idt=ttnn.bfloat8_b, w="dram_i", bias="1d",
                                  odt=ttnn.bfloat16, ckc=("LoFi", False)),
    # Qwen3.8-27B GDN out_proj: fp32 rank-3 L1-I in [1, B, 1536], D-I out
    "q36_gdn_out_fp32": dict(shape=(1, 32, 1536), N=1280, idt=ttnn.float32, in_mc="l1", w="dram_i",
                             odt=ttnn.bfloat16, ckc=("HiFi2", True)),
    # Mixtral prefill w1: 2D program config with fused SILU
    "mixtral_w1_silu_pc": dict(shape=(1, 1, 256, 1024), N=1792, w="dram_i", pc="2d_silu", ckc=("HiFi2", True)),
    # Qwen3.8 QB2 fallback: rank-3 [1, S, K] with activation= and core_grid (USE: core_grid refused; with
    # fallback=True the call runs ttnn.linear)
    "q8_rank3_act_coregrid": dict(shape=(1, 128, 1024), N=2048, w="dram_i", act="silu", core_grid=True),
}


@pytest.mark.parametrize("case", list(MODEL_CASES))
def test_io_model_calls(device, case):
    """the matmul / linear calls of the surveyed models (tt_transformers, Llama Galaxy, DeepSeek V3, gpt-oss, Qwen),
    made with ttnn.linear's arguments through amm.linear, no tuning"""
    c = MODEL_CASES[case]
    shape, N = c["shape"], c["N"]
    K, M = shape[-1], shape[-2]
    Mp = -(-M // 32) * 32 * (math.prod(shape[:-2]) if len(shape) > 2 else 1)
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    imc = {None: ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG,
           "ws16": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 1), (Mp, K // 16)),
           "ws7": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 6, 0), (Mp, K // 7))}[c.get("in_mc")]
    a, a_q = act(device, shape, dtype=c.get("idt", ttnn.bfloat16), mc=imc)
    wdt = c.get("wdt", ttnn.bfloat8_b)
    transpose_b = False
    if c["w"] == "dram_ws":
        t, wp = _dram_ws_weight(device, w_t, wdt)
        ref_w = wp
    elif c["w"] == "nk":
        t = ttnn.from_torch(w_t.T.contiguous(), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
        t = amm.prepare_weight(device, t, transpose_b=True, math_fidelity=c.get("ckc", ("HiFi2",))[0])
        transpose_b, ref_w = True, w_t
    else:
        t = ttnn.from_torch(w_t, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
        ref_w = w_t
        if (N // 32) % 8:
            t = amm.prepare_weight(device, t, math_fidelity=c.get("ckc", ("HiFi2",))[0])
    kw = {}
    if "ckc" in c:
        kw["compute_kernel_config"] = ckc(device, getattr(ttnn.MathFidelity, c["ckc"][0]), c["ckc"][1])
    if "odt" in c:
        kw["dtype"] = c["odt"]
    out = c.get("out")
    if out == "ws_out":
        Nw = ref_w.shape[1]
        out = smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, 7, 0), (Mp, -(-Nw // (8 * 32)) * 32))
    if out is not None:
        kw["memory_config"] = out
    pc = c.get("pc")
    if pc == "dsh":
        kw["program_config"] = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=K // 32 // 16 or 1, per_core_M=1, per_core_N=max(1, ref_w.shape[1] // 32 // 16),
            fused_activation=None)
    elif pc in ("2d", "2d_silu"):
        g = device.compute_with_storage_grid_size()  # (USE: a smaller grid is refused; the blocking is ignored)
        kw["program_config"] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(g.x, g.y), in0_block_w=2, out_subblock_h=1, out_subblock_w=2,
            out_block_h=max(1, Mp // 32 // 8), out_block_w=2, per_core_M=max(1, Mp // 32 // 8),
            per_core_N=max(1, -(-ref_w.shape[1] // 32 // 8)), transpose_mcast=False,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU) if pc == "2d_silu" else None,
            fuse_batch=True)
    if c.get("act"):
        kw["activation"] = c["act"]
    if c.get("core_grid"):
        kw["core_grid"] = ttnn.CoreGrid(y=8, x=8)
        kw["fallback"] = True  # USE: core_grid is refused (automatmul plans its own grid); ttnn.linear serves it
    b_ref = 0
    if c.get("bias"):
        bshape = (ref_w.shape[1],) if c["bias"] == "1d" else (1, ref_w.shape[1])
        b_t = torch.randn(*bshape)
        kw["bias"] = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        b_ref = ttnn.to_torch(kw["bias"]).float().reshape(bshape)
    y = amm.linear(a, t, transpose_b=transpose_b, **kw)
    f = torch.nn.functional.silu if (pc == "2d_silu" or c.get("act") == "silu") else (lambda x: x)
    ref = f(a_q @ ref_w + b_ref)
    if "dtype" in kw:
        assert y.dtype == kw["dtype"]
    w = t if isinstance(t, amm.AutoMatmulWeight) else amm._raw_weight(t, c.get("ckc", ("HiFi2",))[0])
    odt = {ttnn.bfloat8_b: "bf8", ttnn.bfloat4_b: "bf4", ttnn.float32: "fp32"}.get(y.dtype, "bf16")
    got = ttnn.to_torch(y).float()
    p = pcc(got.reshape(ref.shape)[..., : ref.shape[-1]], ref)
    assert p >= (0.99 if wdt == ttnn.bfloat4_b else PCC_OUT[odt]), f"{case}: PCC {p:.5f} ({w.last_info})"
    log_cell(f"model:{case}", w, p)


# ---------------------------------------------------------------------------------------------- mesh
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_io_mesh(mesh_device):
    """the conversions on a 1x4 mesh: bf8 batched activation, bias, bf8 output (column-parallel weight)"""
    nd = mesh_device.get_num_devices()
    K, N = K0, 1024 * nd
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(mesh_device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2", mesh_shard_dim=1)
    a_t = torch.randn(1, 2, 32, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    b_t = torch.randn(1, 1, 1, N)
    b = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1))
    y = amm.linear(a, w, bias=b, dtype=ttnn.bfloat8_b)
    got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=-1)).float()
    a_q = ttnn.to_torch(ttnn.get_device_tensors(a)[0]).float()
    ref = a_q @ w_t + b_t
    p = pcc(got, ref)
    assert p >= 0.997
    log_cell("mesh:1x4 bf8 batched+bias+bf8 out", w, p)


@pytest.mark.parametrize("rect, K, N, pcn", [((2, 2, 9, 7), 2048, 2048, 8), ((2, 2, 9, 7), 2048, 1024, 4),
                                             ((0, 0, 7, 5), 2048, 1024, 8), ((1, 1, 10, 8), 2048, 2048, 2)])
@pytest.mark.parametrize("M", [32, 128])
def test_io_sub_device_rows(device, monkeypatch, rect, K, N, pcn, M):
    """HANG1 (DESIGN.md §4 FIT2-5): the 1D rows placement on a sub-device. Each bank's slices go to its die row taken
    in the view (- the origin row), clamped into it, banks sharing a clamped row sharing its cores (one slice per core).
    exabox 290810 hung on [2,2]-[9,7] with two banks' slices on the same cores (31 in0 credits awaited from 23 cores);
    [2,2]-[9,7] pcn 8 puts banks 0 and 2 in view row 5 (the shared-row path)."""
    monkeypatch.setenv("AMM_1D_PLACE", "rows")
    monkeypatch.setenv("AMM_1D_PCN", str(pcn))
    w_t, w = weight(device, K, N)
    a, a_q = act(device, (1, 1, M, K))
    mgr = device.create_sub_device_manager([ttnn.SubDevice([crs(*rect)])], 0)
    device.load_sub_device_manager(mgr)
    try:
        y = amm.matmul(a, w, plan="1D", sub_device_id=ttnn.SubDeviceId(0))
        li = w.last_info
        assert li.get("mode") == "1D" and str(li.get("place")) == "rows" and int(li.get("pcn")) == pcn, li
        check(f"sub_device_rows:{rect}:{K}x{N}:pcn{pcn}:M{M}", w, y, a_q.reshape(M, K) @ w_t, shape=[1, 1, M, N])
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(mgr)


def test_io_sub_device_rows_refused(device, monkeypatch):
    """HANG1: 290810's forced plan (sub86o prep, [2,2]-[9,7], 1D rows pcn 2) has no rows layout once a core holds one
    slice (banks 0 / 2 share view row 5's 4 west cores with 8 slices): the forced 1D plan is refused, the unforced
    call plans something else."""
    monkeypatch.setenv("AMM_1D_PLACE", "rows")
    monkeypatch.setenv("AMM_1D_PCN", "2")
    w_t, w = weight(device, 2048, 2048)
    a, a_q = act(device, (1, 1, 32, 2048))
    mgr = device.create_sub_device_manager([ttnn.SubDevice([crs(2, 2, 9, 7)])], 0)
    device.load_sub_device_manager(mgr)
    try:
        with pytest.raises(Exception):
            amm.matmul(a, w, plan="1D", sub_device_id=ttnn.SubDeviceId(0))
        y = amm.matmul(a, w, sub_device_id=ttnn.SubDeviceId(0))
        li = w.last_info
        assert not (li.get("mode") == "1D" and str(li.get("place")) == "rows"), li
        check("sub_device_rows_refused", w, y, a_q.reshape(32, 2048) @ w_t, shape=[1, 1, 32, 2048])
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(mgr)
