"""Perf 2: the tile_bands regime (gen_reshape_band_mover.cpp) — every TILE copy without tile padding (W_in, W_out,
H_in, H_out multiples of 32, not block-float). Bit-exact against torch.reshape over the geometry family (W halving /
doubling, W_in / gcd and W_out / gcd up to 4 and 3, batched images), every 2- and 4-byte dtype, L1 and sharded
placements, several unit blocks per mover, items only (fewer units than cores) and the unroll cap's edge; and the
carve-outs (tile padding, block-float, past the cap) keep the image path."""
import importlib

import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import describe_plan, gen_reshape

gr_mod = importlib.import_module("ttnn.operations.gen_reshape.gen_reshape")

_TORCH = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int32,
    ttnn.uint16: torch.int16,
}

BAND_CASES = [
    ((1, 1, 2048, 64), (1, 1, 4096, 32)),  # lcm: W halving (units 128 on 110 cores: 1 unit + items)
    ((1, 1, 4096, 32), (1, 1, 2048, 64)),  # W doubling
    ((1, 1, 1024, 128), (1, 1, 4096, 32)),  # W_in / g = 4
    ((1, 1, 4096, 32), (1, 1, 1024, 128)),  # W_out / g = 4
    ((1, 1, 2048, 96), (1, 1, 3072, 64)),  # P = 3, Q = 2
    ((2, 4, 256, 64), (2, 4, 512, 32)),  # batched images fold into rows
    ((4, 64, 64), (8, 32, 64)),  # same W: H relabel across images
    ((1, 1, 64, 64), (1, 1, 128, 32)),  # 4 units: items only
    ((1, 1, 8192, 64), (1, 1, 16384, 32)),  # 512 units: several units per core
    ((1, 1, 1024, 256), (1, 1, 8192, 32)),  # 128 face-rows per (unit, parity): the unroll cap
]


def _random(shape, dtype):
    torch.manual_seed(sum(shape))
    if dtype in (ttnn.bfloat16, ttnn.float32):
        return torch.randn(shape).to(_TORCH[dtype])
    if dtype == ttnn.uint16:
        return torch.randint(0, 1 << 16, shape, dtype=torch.int32).to(torch.int16)
    return torch.randint(-(1 << 31), (1 << 31) - 1, shape, dtype=torch.int64).to(torch.int32)


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _check(x, dst, dtype, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    xt = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    assert describe_plan(xt, list(dst))["regime"] == "tile_bands"
    got = ttnn.to_torch(gen_reshape(xt, list(dst)))
    exp = x.reshape(dst)
    if dtype == ttnn.uint16:
        got = got.to(torch.int16)
    got = got.to(exp.dtype)
    assert tuple(got.shape) == tuple(exp.shape)
    assert torch.equal(_bits(got.contiguous()), _bits(exp.contiguous()))


@pytest.mark.parametrize("case", BAND_CASES, ids=lambda c: f"{list(c[0])}->{list(c[1])}")
def test_band_bf16(case, device):
    src, dst = case
    _check(_random(src, ttnn.bfloat16), dst, ttnn.bfloat16, device)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16], ids=str)
@pytest.mark.parametrize("case", BAND_CASES[:6], ids=lambda c: f"{list(c[0])}->{list(c[1])}")
def test_band_dtypes(case, dtype, device):
    src, dst = case
    _check(_random(src, dtype), dst, dtype, device)


def test_band_l1(device):
    _check(_random((1, 1, 512, 64), ttnn.bfloat16), (1, 1, 1024, 32), ttnn.bfloat16, device, ttnn.L1_MEMORY_CONFIG)


def test_band_height_sharded(device):
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [128, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    _check(_random((1, 1, 1024, 64), ttnn.bfloat16), (1, 1, 2048, 32), ttnn.bfloat16, device, mc)


def test_band_small_block(device, monkeypatch):
    """Several unit blocks per mover (block_units forced to 1 through a small L1 budget)."""
    monkeypatch.setattr(gr_mod, "L1_OP_BUDGET", 16 * 1024)
    gr_mod._DESCRIPTOR_CACHE.clear()
    try:
        x = _random((1, 1, 8192, 64), ttnn.bfloat16)
        xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        plan = describe_plan(xt, [1, 1, 16384, 32])
        assert plan["regime"] == "tile_bands" and plan["max_blocks_per_mover"] > 1
        got = ttnn.to_torch(gen_reshape(xt, [1, 1, 16384, 32]))
        assert torch.equal(_bits(got), _bits(x.reshape(1, 1, 16384, 32)))
    finally:
        gr_mod._DESCRIPTOR_CACHE.clear()


@pytest.mark.parametrize(
    "src, dst, dtype",
    [
        ((1, 1, 2048, 48), (1, 1, 3072, 32), ttnn.bfloat16),  # W_in not a tile multiple
        ((1, 1, 48, 64), (1, 1, 96, 32), ttnn.bfloat16),  # H not a tile multiple
        ((1, 1, 512, 64), (1, 1, 1024, 32), ttnn.bfloat8_b),  # block-float
        ((1, 1, 512, 512), (1, 1, 8192, 32), ttnn.bfloat16),  # 256 face-rows per (unit, parity): past the cap
    ],
)
def test_band_carve_outs(src, dst, dtype, device):
    x = torch.randn(src).to(torch.bfloat16)
    xt = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    assert describe_plan(xt, list(dst))["regime"] != "tile_bands"
