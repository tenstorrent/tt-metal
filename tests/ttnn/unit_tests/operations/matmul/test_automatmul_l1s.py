# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul with sharded L1 activations and sharded outputs (the decode layouts of tt-metal's DRAM-sharded matmul)."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
PCC = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.99}
TM = ttnn.TensorMemoryLayout
RM = ttnn.ShardOrientation.ROW_MAJOR


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def width_mc(device, C, M, K, th, grid=None):
    """K split over C cores (the first C of the grid, row-major, unless `grid` is given), shard [Mt th, ceil(Kt/C) 32]."""
    g = device.compute_with_storage_grid_size()
    crs = grid or ttnn.num_cores_to_corerangeset(C, g, True)
    Mt = -(-M // th)
    return ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1,
                             ttnn.ShardSpec(crs, (Mt * th, -(-K // (32 * C)) * 32), RM))


def run(device, M, K, N, in_mc, out_mc=None, wdt="bf8", fid="HiFi2", th=32, calls=1, w=None, out_check=None,
        plan=None):
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    if w is None:
        w = amm.prepare_weight(device, w_t, dtype=DTYPES[wdt], math_fidelity=fid)
    for i in range(calls):
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc,
                            tile=ttnn.Tile((th, 32)))
        y = amm.matmul(a, w, memory_config=out_mc, plan=plan)
        assert list(y.shape) == [1, 1, M, N]
        if out_check:
            out_check(y)
        got = ttnn.to_torch(y).float()
        p = pcc(got, a_t.float() @ w_t.float())
        assert p >= PCC[wdt], f"call {i}: PCC {p:.5f} < {PCC[wdt]} ({w.last_info})"
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    return w


def is_width_sharded_l1(y):
    mc = y.memory_config()
    assert mc.memory_layout == TM.WIDTH_SHARDED and mc.buffer_type == ttnn.BufferType.L1


# decode: Qwen3.8 / Llama shapes, the core counts models shard K over (8 / 10 / 16 / 32 / 40), tt-metal's default
# sharded output (L1_WIDTH_SHARDED: same grid, per_core_N = ceil(Nt / C))

def dram_sharded(device, w_t, dtype=ttnn.bfloat8_b):
    """tt-metal's DRAM-sharded weight [1, 1, K, N] (WIDTH_SHARDED over the 8 banks, N = 8 equal shards), as models build
    it for ttnn.linear; automatmul reads it in place"""
    K, N = w_t.shape
    assert N % 256 == 0, N
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(grid, (K, N // 8), ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)

@pytest.mark.parametrize("K, N, C", [(2560, 4160, 8), (2560, 3072, 10), (4096, 2048, 16), (4096, 6144, 32),
                                     (2560, 256, 40), (1536, 2560, 8), (2560, 1000, 20), (1024, 1024, 8)])
@pytest.mark.parametrize("M", [1, 8, 32])
def test_l1s_width_decode(device, M, K, N, C):
    run(device, M, K, N, width_mc(device, C, M, K, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        out_check=is_width_sharded_l1)


@pytest.mark.parametrize("M, th", [(1, 8), (8, 8), (16, 16), (12, 16)])
@pytest.mark.parametrize("K, N, C", [(2560, 4160, 8), (4096, 2048, 16), (2560, 256, 8)])
def test_l1s_tiny_tiles(device, M, th, K, N, C):
    run(device, M, K, N, width_mc(device, C, M, K, th), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, th=th,
        out_check=is_width_sharded_l1)


@pytest.mark.parametrize("out", ["dram", "l1", "l1_width"])
@pytest.mark.parametrize("M", [1, 32])
def test_l1s_outputs(device, M, out):
    mc = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG, "l1_width": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG}
    run(device, M, 2560, 4160, width_mc(device, 8, M, 2560, 32), mc[out])


def test_l1s_explicit_out_spec(device):
    """An output shard grid unrelated to the input's (a 2x8 block of cores at (2, 3), 13-tile shards, last partial)."""
    M, K, N = 32, 2560, 6400
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(2, 3), ttnn.CoreCoord(9, 4))])
    out = ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, (32, 13 * 32), RM))
    run(device, M, K, N, width_mc(device, 8, M, K, 32), out, out_check=is_width_sharded_l1)


def test_l1s_interleaved_in_sharded_out(device):
    run(device, 32, 2560, 4160, ttnn.L1_MEMORY_CONFIG,
        ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1,
                          ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(8, device.compute_with_storage_grid_size(), True),
                                         (32, 17 * 32), RM)))


@pytest.mark.parametrize("M", [64, 128])
@pytest.mark.parametrize("K, N, C", [(2560, 4160, 8), (4096, 2048, 16)])
def test_l1s_mid_m(device, M, K, N, C):
    run(device, M, K, N, width_mc(device, C, M, K, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        out_check=is_width_sharded_l1)


@pytest.mark.parametrize("K, N, M", [(16384, 1024, 1), (16384, 1024, 32), (14336, 4096, 8), (8192, 3584, 32)])
def test_l1s_long_k(device, K, N, M):
    """activation too large to stay resident at 32-row tiles: the streamed (ring) path"""
    run(device, M, K, N, width_mc(device, 16, M, K, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, fid="LoFi")


@pytest.mark.parametrize("wdt, fid", [("bf16", "HiFi4"), ("bf8", "LoFi"), ("bf4", "LoFi")])
def test_l1s_precisions(device, wdt, fid):
    run(device, 32, 2560, 2560, width_mc(device, 8, 32, 2560, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        wdt=wdt, fid=fid)


def test_l1s_height_and_block(device):
    g = device.compute_with_storage_grid_size()
    M, K, N = 128, 2560, 4160
    h = ttnn.MemoryConfig(TM.HEIGHT_SHARDED, ttnn.BufferType.L1,
                          ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(4, g, True), (32, K), RM))
    run(device, M, K, N, h, ttnn.L1_MEMORY_CONFIG)
    blk = ttnn.MemoryConfig(TM.BLOCK_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))]),
                                           (64, K // 8), RM))
    run(device, M, K, N, blk, ttnn.L1_MEMORY_CONFIG)


def test_l1s_rect_grid_and_reuse(device):
    """CoreGrid 8x4 input (tt_transformers' find_grid layout), repeated calls with new tensors (cached program,
    patched addresses)."""
    M, K, N = 32, 4096, 4096
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])
    run(device, M, K, N, width_mc(device, 32, M, K, 32, grid=crs), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, calls=3)


def test_l1s_dram_sharded_weight(device):
    """tt-metal's DRAM-sharded weight (17 tiles per bank) with a sharded activation and output."""
    torch.manual_seed(0)
    K, N, M = 2560, 4352, 32
    w_t = torch.randn(K, N) / math.sqrt(K)  # = run's weight (same seed)
    w = amm.prepare_weight(device, dram_sharded(device, w_t), math_fidelity="HiFi2")
    run(device, M, K, N, width_mc(device, 8, M, K, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, w=w)


@pytest.mark.parametrize("plan", ["gather", "gather:ks=2", "gather:ks=4", "gather:S=2"])
@pytest.mark.parametrize("K, N, M, th", [(2560, 256, 1, 16), (2560, 352, 32, 32), (2560, 4160, 8, 8)])
def test_l1s_forced_paths(device, plan, K, N, M, th):
    """every path on the narrow-N decode shapes (K split for few strips), bank-major and natural strips"""
    if "ks" in plan and th == 8:
        pytest.skip("K split needs 16/32-row tiles")
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=width_mc(device, 8, M, K, th), tile=ttnn.Tile((th, 32)))
    y = amm.matmul(a, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, plan=plan)
    assert w.last_info["mode"] == "L1S_GATHER"
    assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= PCC["bf8"]


@pytest.mark.parametrize("out", ["l1_width", "dram"])
def test_l1s_prefill_fallback(device, out):
    """M = 512 with a sharded input: converted to interleaved, the 2D path, the output converted back"""
    M, K, N = 512, 2560, 2048
    mc = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1_width": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG}[out]
    run(device, M, K, N, width_mc(device, 8, M, K, 32), mc)


@pytest.mark.parametrize("K, N, M", [(2560, 352, 64), (2560, 256, 128), (2560, 640, 64)])
def test_l1s_mid_m_narrow(device, K, N, M):
    """narrow N at mid M: the 2D route through interleaved L1 (or BANDS), output back in the requested shards"""
    run(device, M, K, N, width_mc(device, 8, M, K, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, out_check=is_width_sharded_l1)


@pytest.mark.parametrize("K, N, M", [(2560, 256, 128), (2560, 2048, 512)])
def test_l1s_fallback_output_tensor(device, K, N, M):
    """the converted (2D) route into a preallocated sharded output, as a traced model would call it"""
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=width_mc(device, 8, M, K, 32))
    y = amm.matmul(a, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
    a2_t = torch.randn(1, 1, M, K) * 0.5
    a2 = ttnn.from_torch(a2_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                         memory_config=width_mc(device, 8, M, K, 32))
    y2 = amm.matmul(a2, w, output_tensor=y)
    assert y2 is y
    assert pcc(ttnn.to_torch(y).float(), a2_t @ w_t) >= PCC["bf8"]


@pytest.mark.parametrize("M, K, N, C", [(256, 2560, 8192, 40), (256, 16384, 1024, 8)])
def test_automatmul_l1s_large_shards(device, M, K, N, C):
    """Shards that take much of L1 (lm_head M=256 on 40 cores; 1 MB per core on 8 cores, too big for an L1 copy): the
    planners fit their buffers below the caller's L1 tensors."""
    run(device, M, K, N, width_mc(device, C, M, K, 32))


# ------------------------------------------------------------------------------------------------ input checks (FIX)
@pytest.mark.parametrize("M", [32, 512], ids=["gather_route", "conversion_route"])
def test_l1s_dram_sharded_output_converted(device, M):
    """FIX-3 (2026-11-27) refused a DRAM-sharded output on both routes because GATHER's writers address output shards
    in worker L1 (a preallocated DRAM-sharded output used to get its bytes written into L1). IO (2026-12-01): the
    kernels still never write DRAM shards; matmul_io runs the call into DRAM interleaved and converts (to_memory_config
    / copy into the preallocated tensor). Both routes, as a memory_config and as an output_tensor, forced gather too."""
    K, N = 2560, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K)
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=width_mc(device, 8, M, K, 32))
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    dmc = ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(grid, (M, N // 8), RM))
    ref = a_t @ w_t
    y = amm.matmul(a, w, memory_config=dmc)
    assert y.memory_config() == dmc
    assert pcc(ttnn.to_torch(y).float(), ref) >= 0.998
    assert any("DRAM width-sharded" in s for s in w.last_info["io"])
    out = ttnn.from_torch(torch.zeros(1, 1, M, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                          memory_config=dmc)
    for plan in (None, "gather"):
        y = amm.matmul(a, w, output_tensor=out, plan=plan)
        assert y is out
        assert pcc(ttnn.to_torch(out).float(), ref) >= 0.998


@pytest.mark.parametrize("K, N", [(2560, 256), (2560, 2048)])
def test_l1s_large_m_not_bands(device, K, N):
    """FIX-2 (2026-11-27): the sharded route used to force BANDS when pricing GATHER, skipping the interleaved planner's
    M <= 256 cap (BANDS_MAX_M), so an unvalidated BANDS plan could run at M = 512 (narrow N: 2560 x 256 at P = 8-10).
    Above the cap the converted interleaved plan runs (never BANDS), correct."""
    w = run(device, 512, K, N, width_mc(device, 8, 512, K, 32), ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            out_check=is_width_sharded_l1)
    assert w.last_info["mode"] not in ("L1S_GATHER", "BANDS"), w.last_info.get("mode")
