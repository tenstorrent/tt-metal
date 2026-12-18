# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""NAT7 (DESIGN.md "L1-sharded calls without a conversion route; transpose_a on sharded and batched inputs"):
- R8: an L1-sharded input / output is read / written in place (GATHER or the 2D program on the shards) wherever a
  native plan fits (no "route:" conversion); plan="1D" / "ROWS" on sharded io run through the conversion route;
- R5: transpose_a with an L1-sharded [K, M] input, a sharded output, or a batched weight's batched input is read in
  place (no ttnn.transpose before the call), PCC vs torch."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
TM, BT, RM, CM = ttnn.TensorMemoryLayout, ttnn.BufferType, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def smc(lay, grid, shape, orient=RM):
    return ttnn.MemoryConfig(lay, BT.L1, ttnn.ShardSpec(grid, shape, orient))


def cdiv(a, b):
    return -(-a // b)


def no_route(w):
    io = w.last_info["io"]
    assert not any(s.startswith("route:") for s in io), io
    return io


# ---------------------------------------------------------------- R8: no conversion route
def in_mc(device, kind, M, K):
    Mp = cdiv(M, 32) * 32
    g = device.compute_with_storage_grid_size()
    if kind == "ws8":
        return smc(TM.WIDTH_SHARDED, ttnn.num_cores_to_corerangeset(8, g, True), (Mp, K // 8))
    if kind == "hs8":
        return smc(TM.HEIGHT_SHARDED, ttnn.num_cores_to_corerangeset(8, g, True), (cdiv(Mp // 32, 8) * 32, K))
    if kind == "bs8x4":
        return smc(TM.BLOCK_SHARDED, crs(0, 0, 7, 3), (cdiv(Mp // 32, 4) * 32, K // 8))
    if kind == "bs8x4cm":
        return smc(TM.BLOCK_SHARDED, crs(0, 0, 7, 3), (cdiv(Mp // 32, 8) * 32, K // 4), CM)
    return {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}[kind]


@pytest.mark.parametrize("M", [1, 32, 64, 256, 512, 1024])
@pytest.mark.parametrize("inp, out", [("ws8", "l1_ws"), ("hs8", "dram"), ("bs8x4", "l1"), ("bs8x4cm", "l1_ws"),
                                      ("l1", "l1_ws")])
def test_nat7_sharded_no_route(device, M, inp, out):
    """every readable L1 shard spec at every M: GATHER or the 2D program on the shards, never a conversion route"""
    if inp.startswith("hs") and M < 256:
        pytest.skip("height shards of whole tiles over 8 cores")
    if inp.startswith("bs") and M < 128:
        pytest.skip("block shards of whole tiles over 4 / 8 rows")
    K, N = 2048, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc(device, inp, M, K))
    omc = {"l1_ws": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, "dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}[out]
    y = amm.matmul(a, w, memory_config=omc)
    assert w.last_info["mode"] in ("L1S_GATHER", "2D", "1D"), w.last_info
    assert not no_route(w), w.last_info["io"]
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


@pytest.mark.parametrize("plan", ["1D", "ROWS"])
def test_nat7_forced_interleaved_plan_routed(device, plan):
    """R8 (iv): the interleaved-only programs forced on sharded io run through the conversion route (recorded); ROWS
    on a shape it has a config for (large M, narrow N: M 4096, K 512, N 256; none at M <= 2048 on QB2 or Galaxy)"""
    K, M, N = (512, 4096, 256) if plan == "ROWS" else (2048, 512, 2048)
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=in_mc(device, "ws8", M, K))
    y = amm.matmul(a, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, plan=plan)
    assert any(s.startswith("route:") for s in w.last_info["io"]), w.last_info["io"]
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


@pytest.mark.parametrize("plan", ["2D", "gather"])
def test_nat7_forced_native_plans(device, plan):
    """R8 (iv): plan='2D' runs the 2D program on the shards (no conversion); 'gather' GATHER"""
    K, N, M = 2048, 2048, 64
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=in_mc(device, "ws8", M, K))
    y = amm.matmul(a, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, plan=plan)
    assert w.last_info["mode"] == ("2D" if plan == "2D" else "L1S_GATHER"), w.last_info
    no_route(w)
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


# ---------------------------------------------------------------- R5: transpose_a, sharded / batched
def tra_mc(device, kind, M, K):
    """a stored [K, M] activation's memory config"""
    g = device.compute_with_storage_grid_size()
    if kind == "tws8":  # [K, M]: M split over 8 cores
        return smc(TM.WIDTH_SHARDED, ttnn.num_cores_to_corerangeset(8, g, True), (K, cdiv(M // 32, 8) * 32))
    if kind == "ths8":  # [K, M]: K split over 8 cores
        return smc(TM.HEIGHT_SHARDED, ttnn.num_cores_to_corerangeset(8, g, True), (K // 8, cdiv(M, 32) * 32))
    if kind == "tbs8x4":  # [K, M] blocks: K over the 4 rows, M over the 8 columns
        return smc(TM.BLOCK_SHARDED, crs(0, 0, 7, 3), (K // 4, cdiv(M // 32, 8) * 32))
    return {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}[kind]


@pytest.mark.parametrize("M", [32, 256, 1024])
@pytest.mark.parametrize("inp, out", [("tws8", "dram"), ("ths8", "l1"), ("tbs8x4", "dram"), ("dram", "l1_ws"),
                                      ("ths8", "l1_ws"), ("dram", "bs8x4")])
def test_nat7_transpose_a_sharded(device, M, inp, out):
    if inp in ("tws8", "tbs8x4") and M < 256:
        pytest.skip("M shards of whole tiles over 8 cores")
    if out == "bs8x4" and M < 128:
        pytest.skip("block shards of whole tiles over 4 rows")
    K, N = 2048, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t.transpose(-2, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=tra_mc(device, inp, M, K))
    omc = {"l1_ws": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, "dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG,
           "bs8x4": smc(TM.BLOCK_SHARDED, crs(0, 0, 7, 3), (cdiv(M // 32, 4) * 32, N // 8))}[out]
    y = amm.matmul(a, w, transpose_a=True, memory_config=omc)
    assert list(y.shape) == [1, 1, M, N]
    io = no_route(w)
    assert not any("transpose" in s for s in io), io
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


@pytest.mark.parametrize("B, M, K, N", [(8, 128, 512, 256), (4, 32, 1024, 1024), (2, 64, 2048, 512)])
@pytest.mark.parametrize("inp", ["dram", "l1", "l1_hs"])
def test_nat7_transpose_a_batched(device, B, M, K, N, inp):
    """transpose_a with a batched weight [1, B, K, N]: each batch's [K, M] read with swapped strides by the batched
    mode's sender, the tiles transposed in compute (as tt-metal's reuse program)"""
    torch.manual_seed(0)
    w_t = torch.randn(1, B, K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a_t = torch.randn(1, B, M, K) * 0.5
    mc = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG,
          "l1_hs": smc(TM.HEIGHT_SHARDED, ttnn.num_cores_to_corerangeset(B, device.compute_with_storage_grid_size(), True),
                       (K, M))}[inp]
    a = ttnn.from_torch(a_t.transpose(-2, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc)
    y = amm.matmul(a, w, transpose_a=True)
    assert list(y.shape) == [1, B, M, N]
    wl = amm._raw_weight(w, None, False)
    assert wl.layout.batch == B
    io = wl.last_info["io"]
    assert not any("transpose" in s for s in io), io
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


# ---------------------------------------------------------------- tiny tiles: the 1D / 2D programs on th-row tiles
@pytest.mark.parametrize("th, M, wdt", [(16, 16, ttnn.bfloat8_b), (16, 64, ttnn.bfloat8_b), (16, 256, ttnn.bfloat16),
                                        (8, 32, ttnn.bfloat16)])
@pytest.mark.parametrize("inp", ["dram", "l1", "ws8"])
def test_nat7_tiny_tiles_2d(device, th, M, wdt, inp):
    """a weight read tile by tile (N 1100: no strips) has no BANDS / GATHER plan; tiny activation tiles used to be
    retiled to 32x32 (R13) or converted (R8 ii). Now the 1D / 2D program reads the th x 32 tiles as given and writes
    th x 32 output tiles (tt-metal's 1D / 2D on tiny tiles)."""
    K, N = 2048, 1100
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    a_t = torch.randn(1, 1, M, K) * 0.5
    g = device.compute_with_storage_grid_size()
    mc = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG,
          "ws8": smc(TM.WIDTH_SHARDED, ttnn.num_cores_to_corerangeset(8, g, True), (cdiv(M, th) * th, K // 8))}[inp]
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc,
                        tile=ttnn.Tile((th, 32)))
    y = amm.matmul(a, w)
    wl = amm._raw_weight(w, None, False)
    io = wl.last_info["io"]
    assert not any("32x32" in s or s.startswith("route:") for s in io), io
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= (0.998 if wdt == ttnn.bfloat8_b else 0.999)
    assert wl.last_info["mode"] in ("2D", "1D") and wl.last_info.get("tile_h") == th, wl.last_info
    assert y.tile.tile_shape[0] == th, y.tile.tile_shape


@pytest.mark.parametrize("M", [32, 64, 128])
@pytest.mark.parametrize("inp, out", [("ws8", "l1_ws"), ("ws8", "dram"), ("l1", "l1_ws")])
@pytest.mark.parametrize("wk", ["il", "l1"])
def test_nat7_sharded_1d(device, M, inp, out, wk):
    """the 1D program on L1-sharded io (the tt in0 sender's TensorAccessor reads the shards, the in1 writers' writes the
    output shards): a weight read tile by tile (DRAM N 1100 / L1 interleaved), where 1D is priced below the 2D program"""
    K, N = 2048, 1100 if wk == "il" else 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.L1_MEMORY_CONFIG if wk == "l1" else ttnn.DRAM_MEMORY_CONFIG)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc(device, inp, M, K))
    omc = {"l1_ws": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, "dram": ttnn.DRAM_MEMORY_CONFIG}[out]
    y = amm.matmul(a, w, memory_config=omc)
    wl = amm._raw_weight(w, None, False)
    assert wl.last_info["mode"] in ("1D", "2D"), wl.last_info
    no_route(wl)
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


@pytest.mark.parametrize("dt", ["bf16", "fp32"])
@pytest.mark.parametrize("M", [512, 2048])
def test_nat7_tiny16_above_256_rows(device, dt, M):
    """16x32 activations above 256 rows (R2 / R3: retiled to 32x32 by the head) on the 1D / 2D tiny-tile programs,
    behind the debug hook TINY12D=1 until TINY / NAT5 wire them (fp32: tt-metal serves it, PCC 0.99999, NAT5 diag4)"""
    from ttnn._experimental.automatmul import _debug
    K, N = 2048, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.float32 if dt == "fp32" else ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=device, tile=ttnn.Tile((16, 32)))
    with _debug.force(TINY12D="1"):
        y = amm.matmul(a, w)
    io = w.last_info["io"]
    assert not any("32x32" in s or "typecast" in s for s in io), io
    assert w.last_info["mode"] in ("2D", "1D") and w.last_info["tile_h"] == 16, w.last_info
    assert y.tile.tile_shape[0] == 16
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


# ---------------------------------------------------------------- F14 / R11b: the output spec tt-metal derives
def _raw_case(device, M, K=2048, N=2048):
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    return w_t, w, a_t, a


@pytest.mark.parametrize("case", ["bs_nospec_m1024", "ws_short_m64", "bs_small_grid_m512"])
def test_nat7_tt_derived_output_spec(device, case):
    """F14 / R11b (probe QB2 291951): tt-metal's matmul derives an L1 shard spec for a BLOCK_SHARDED config without one
    (M 1024) and replaces a spec its programs do not take (width shards shorter than M, a block grid smaller than its
    shards); automatmul writes that same spec in place and returns the memory config ttnn.matmul returns"""
    M = {"bs_nospec_m1024": 1024, "ws_short_m64": 64, "bs_small_grid_m512": 512}[case]
    w_t, w, a_t, a = _raw_case(device, M)
    mc = {"bs_nospec_m1024": ttnn.MemoryConfig(TM.BLOCK_SHARDED, BT.L1),
          "ws_short_m64": smc(TM.WIDTH_SHARDED, crs(0, 0, 7, 3), (32, 256)),
          "bs_small_grid_m512": smc(TM.BLOCK_SHARDED, crs(0, 0, 1, 1), (32, 256))}[case]
    y_tt = ttnn.matmul(a, w, memory_config=mc)
    y = amm.matmul(a, w, memory_config=mc)
    assert y.memory_config() == y_tt.memory_config(), (y.memory_config(), y_tt.memory_config())
    wl = amm._raw_weight(w, None, False)
    assert not wl.last_info["io"], wl.last_info["io"]
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= 0.998


@pytest.mark.parametrize("lay", ["l1_hs", "dram_ws"])
def test_nat7_nospec_refused_as_tt(device, lay):
    """F14: HEIGHT_SHARDED L1 / DRAM-sharded output configs without a spec: tt-metal refuses them (shard grid fit /
    bank errors, probe 291951), automatmul refuses them with a ValueError"""
    w_t, w, a_t, a = _raw_case(device, 256)
    mc = {"l1_hs": ttnn.MemoryConfig(TM.HEIGHT_SHARDED, BT.L1), "dram_ws": ttnn.MemoryConfig(TM.WIDTH_SHARDED, BT.DRAM)}[lay]
    with pytest.raises(ValueError, match="needs a shard spec"):
        amm.matmul(a, w, memory_config=mc)
