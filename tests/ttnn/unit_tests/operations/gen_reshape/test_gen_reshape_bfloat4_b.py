"""Refinement 13: bfloat4_b TILE reshapes, replayed against native ttnn.reshape.

bfloat4_b tiles have bfloat8_b's structure (64-byte exponent section, one shared exponent per 16-element face-row) with
4-bit elements (sign | 3-bit mantissa). Native answers a reshape that keeps whole face-rows (W_in and W_out multiples of
16) losslessly, and one that re-tiles partial face-rows as typecast -> reshape -> typecast (probed: bit-equal), whose
bfloat4_b packer truncates the mantissas under each output face-row's new shared exponent. gen_reshape must give the
same dtype, layout, shape, padded shape, memory config and decoded bits, in one program (or native's view).
"""
import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape

DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

# (input shape, output shape): ranks 1..5, tile-aligned, padded and unaligned dims; views, whole-face-row copies and
# partial-face-row (re-quantizing) copies.
SHAPES = [
    # The docstring test's call.
    ((1, 2, 50, 64), (1, 1, 100, 64)),
    # Whole face-rows (lossless page / face-row copies).
    ((1, 1, 64, 128), (1, 1, 128, 64)),
    ((2, 48, 64), (3, 32, 64)),
    ((1, 3, 17, 64), (1, 51, 64)),
    ((16, 1, 64), (1, 1, 16, 64)),
    ((1, 16, 6, 256), (1, 1, 16, 1536)),
    ((1, 1, 16, 4608), (16, 1, 4608)),
    ((1, 1, 32, 32), (1024,)),
    ((64,), (2, 32)),
    ((96,), (3, 32)),
    ((2, 3, 4, 5, 32), (120, 32)),
    ((1, 4096), (64, 64)),
    ((1, 1, 32, 48), (1, 1, 48, 32)),
    # Views (native returns the input buffer).
    ((2, 32, 64), (64, 64)),
    ((2, 3, 4, 5, 32), (6, 4, 5, 32)),
    # Partial face-rows (re-quantized).
    ((1, 2, 24), (1, 1, 48)),
    ((1, 64, 24), (1, 32, 48)),
    ((1, 4, 100), (1, 1, 400)),
    ((1, 185), (1, 1, 185, 1)),
    ((3, 7, 40), (1, 21, 40)),
    ((1, 1, 48, 24), (1, 1, 24, 48)),
    ((1, 6, 7), (1, 42)),
    ((1, 3, 1000), (1, 1000, 3)),
    ((1, 1, 33, 17), (1, 1, 17, 33)),
    ((4, 5, 6), (1, 1, 120)),
    ((2, 1, 72), (1, 1, 144)),
    ((1, 2, 8), (1, 16)),
    ((5,), (1, 5)),
    ((1, 1, 1024, 20), (1, 1, 640, 32)),
    ((2, 3, 4, 5, 6), (6, 20, 6)),
    ((2, 3, 4, 5, 6), (5, 4, 3, 12)),
]


def _values(shape, kind, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(shape, generator=g)
    if kind == "mixed":  # face-rows with different shared exponents, many values losing bits to a larger neighbour
        return t * torch.pow(2.0, torch.randint(-6, 7, shape, generator=g).float())
    # sparse: mostly zeros (rows whose nonzeros sit in one piece, all-zero rows)
    mask = torch.rand(shape, generator=g) < 0.15
    return t * mask * torch.pow(2.0, torch.randint(-10, 11, shape, generator=g).float())


def _bits(t):
    return ttnn.to_torch(t).float().contiguous().view(torch.int32)


def _check(x, out_shape, **kwargs):
    ref = ttnn.reshape(x, list(out_shape), **kwargs)
    got = gen_reshape(x, list(out_shape), **kwargs)
    assert got.dtype == ref.dtype == ttnn.bfloat4_b and got.layout == ref.layout
    assert list(got.shape) == list(ref.shape) and list(got.padded_shape) == list(ref.padded_shape)
    assert got.memory_config() == ref.memory_config()
    assert (got.buffer_address() == x.buffer_address()) == (ref.buffer_address() == x.buffer_address())
    g, r = _bits(got), _bits(ref)
    bad = (g != r).sum().item()
    assert bad == 0, f"{bad} values differ from native"
    # A descriptor-cache hit rebinds the buffers.
    assert torch.equal(_bits(gen_reshape(x, list(out_shape), **kwargs)), r)


@pytest.mark.parametrize("kind", ["mixed", "sparse"])
@pytest.mark.parametrize("mc", [DRAM, L1], ids=["dram", "l1"])
@pytest.mark.parametrize("shapes", SHAPES, ids=[f"{a}->{b}".replace(" ", "") for a, b in SHAPES])
def test_bfloat4_b_matches_native(device, shapes, mc, kind):
    in_shape, out_shape = shapes
    t = _values(in_shape, kind, hash((in_shape, out_shape, kind)) & 0xFFFF)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    _check(x, out_shape)


def test_bfloat4_b_memory_config_change(device):
    """A copy from DRAM into an L1 output (memory_config)."""
    t = _values((1, 2, 50, 64), "mixed", 7)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)
    _check(x, (1, 1, 100, 64), memory_config=L1)


def _shard_mc(kind, grid, shard):
    layout = {
        "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard, ttnn.ShardOrientation.ROW_MAJOR))


# (id, kind, grid, shard, input shape, output shape): the sharded forms the op takes for bfloat8_b.
SHARDED = [
    ("ws", "w", (4, 1), [32, 128], (1, 1, 32, 512), (1, 1, 64, 256)),
    ("hs", "h", (8, 1), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128)),
    ("hs-view", "h", (8, 1), [32, 64], (1, 1, 256, 64), (1, 4, 64, 64)),
    ("bs", "b", (2, 2), [32, 128], (1, 1, 64, 256), (1, 1, 128, 128)),
]


@pytest.mark.parametrize("case", SHARDED, ids=[c[0] for c in SHARDED])
def test_bfloat4_b_sharded_matches_native(device, case):
    _, kind, grid, shard, in_shape, out_shape = case
    t = _values(in_shape, "mixed", 11)
    x = ttnn.from_torch(
        t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_shard_mc(kind, grid, shard)
    )
    _check(x, out_shape)
