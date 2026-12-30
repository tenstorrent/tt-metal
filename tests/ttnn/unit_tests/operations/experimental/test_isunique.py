# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

TRUE = 0xFFFFFFFF

TORCH_DTYPE = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.int32: torch.int64,
    ttnn.uint32: torch.int64,
    ttnn.uint16: torch.int64,
    ttnn.uint8: torch.int64,
}
ALL_DTYPES = list(TORCH_DTYPE)


def reference(x, dim, keepdim):
    # Unique iff no two neighbours are equal after sorting; NaN != NaN and -0.0 == 0.0 as in torch.
    x = x.to(torch.float32) if x.is_floating_point() else x.to(torch.int64)
    if dim is None:
        s = x.flatten().sort().values
        unique = ~(s[1:] == s[:-1]).any()
        return unique.reshape([1] * x.dim()) if keepdim else unique
    s = x.sort(dim).values
    n = s.shape[dim]
    if n < 2:
        shape = list(x.shape)
        shape[dim] = 1
        unique = torch.ones(shape, dtype=torch.bool)
        return unique if keepdim else unique.squeeze(dim)
    return ~(s.narrow(dim, 1, n - 1) == s.narrow(dim, 0, n - 1)).any(dim, keepdim=keepdim)


def value_pool(dtype):
    """Distinct values exactly representable in dtype."""
    if dtype == ttnn.uint8:
        return torch.arange(256)
    if dtype == ttnn.uint16:
        return torch.arange(65536)
    if dtype == ttnn.uint32:
        return torch.arange(1 << 16) * 65521 + 3
    if dtype == ttnn.int32:
        return torch.arange(1 << 16) * 32749 - (1 << 30)
    if dtype == ttnn.bfloat16:
        bits = torch.cat([torch.arange(0x3F80, 0x7F80), torch.arange(0xBF80, 0xFF80) - 0x10000]).to(torch.int16)
        return bits.view(torch.bfloat16)
    return torch.arange(1 << 16, dtype=torch.float32) * 0.5 - 1000.0


def make_input(shape, dim, dtype, seed=0):
    """Each slice along dim gets distinct values, then about half the slices get one duplicated value."""
    gen = torch.Generator().manual_seed(seed)
    pool = value_pool(dtype)
    work_dim = -1 if dim is None else dim
    x = torch.empty(shape, dtype=pool.dtype)
    moved = x.reshape(-1) if dim is None else x.movedim(work_dim, -1)
    rows = moved.reshape(-1, moved.shape[-1]) if moved.numel() else moved.reshape(0, 1)
    n, k, p = rows.shape[0], rows.shape[-1], len(pool)
    if k <= p:
        # A cyclic shift of one set of distinct indices stays distinct within each row.
        base = torch.randperm(p, generator=gen)[:k]
        idx = (base + torch.randint(p, (n, 1), generator=gen)) % p
    else:
        idx = torch.randint(p, (n, k), generator=gen)
    rows[:] = pool[idx]
    if k > 1:
        picked = torch.nonzero(torch.rand(n, generator=gen) < 0.5).flatten()
        src = torch.randint(k, (len(picked),), generator=gen)
        dst = (src + torch.randint(1, k, (len(picked),), generator=gen)) % k
        rows[picked, dst] = rows[picked, src]
    out = rows.reshape(moved.shape)
    return out.reshape(shape) if dim is None else out.movedim(-1, work_dim).contiguous()


def run(x, dtype, device, dim, keepdim=False, layout=ttnn.ROW_MAJOR_LAYOUT, input_memory_config=None, **kwargs):
    x_tt = ttnn.from_torch(
        x.to(TORCH_DTYPE[dtype]), dtype=dtype, layout=layout, device=device, memory_config=input_memory_config
    )
    out = ttnn.experimental.isunique(x_tt, dim, keepdim=keepdim, **kwargs)
    return out


def check(out, expected):
    assert out.dtype == ttnn.uint32
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    result = ttnn.to_torch(out).to(torch.int64)
    assert list(result.shape) == list(expected.shape)
    assert ((result == 0) | (result == TRUE)).all()
    assert torch.equal(result == TRUE, expected)


SHAPE_DIMS = [
    ((37,), None),
    ((37,), 0),
    ((5, 19), None),
    ((5, 19), 0),
    ((5, 19), 1),
    ((1000, 16), -1),  # tosa_scatter index shape, uniqueness along axis 1
    ((3, 7, 50), 1),
    ((3, 7, 50), 0),
    ((300, 70), 0),  # more than one block of k along a non-last dim
    ((2, 3, 4, 70), 1),
    ((2, 3, 4, 70), 2),
    ((2, 3, 4, 70), -1),
]


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape, dim", SHAPE_DIMS)
@pytest.mark.parametrize("keepdim", [False, True])
def test_isunique_matches_torch(shape, dim, keepdim, dtype, device):
    x = make_input(shape, dim, dtype)
    check(run(x, dtype, device, dim, keepdim), reference(x, dim, keepdim))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("shape, dim", [((5, 19), 1), ((3, 7, 50), 1), ((64, 40), None)])
def test_isunique_tile_input(shape, dim, dtype, device):
    x = make_input(shape, dim, dtype)
    check(run(x, dtype, device, dim, layout=ttnn.TILE_LAYOUT), reference(x, dim, False))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_isunique_special_values(dtype, transpose, layout, device):
    nan, inf = float("nan"), float("inf")
    sub = 2.0**-133  # smallest bfloat16 subnormal, also a float32 subnormal
    x = torch.tensor(
        [
            [0.0, -0.0, 1.0, 2.0],  # +0 and -0 are equal
            [nan, nan, 1.0, 2.0],  # NaN is never a duplicate
            [inf, nan, -inf, 2.0],
            [inf, inf, 1.0, 2.0],
            [-0.0, nan, -inf, 0.5],
            [0.0, sub, 1.0, 2.0],
            [sub, -sub, 1.0, 2.0],
            [sub, sub, 1.0, 2.0],
        ]
    )
    dim = 1
    if transpose:
        x, dim = x.T.contiguous(), 0
    check(
        run(x, dtype, device, dim, layout=layout),
        torch.tensor([False, True, True, False, True, True, True, False]),
    )


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("dtype, element_size", [(ttnn.int32, 4), (ttnn.float32, 4)])
def test_isunique_duplicate_in_another_chunk(dtype, element_size, memory_config, device):
    # One comparison buffer holds 64 KB of values, so these rows span two buffers.
    k = 64 * 1024 // element_size + 100
    pool = value_pool(dtype)
    x = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(1))[:k]].repeat(2, 1)
    x[1, k - 50] = x[1, 5]
    check(run(x, dtype, device, -1, input_memory_config=memory_config), torch.tensor([True, False]))


def core_range(x, y):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))})


def legacy_sharded(layout, grid, shard_shape, buffer_type=ttnn.BufferType.L1):
    spec = ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout, buffer_type, spec)


def nd_sharded(grid, shard_shape, buffer_type=ttnn.BufferType.L1):
    return ttnn.MemoryConfig(buffer_type, ttnn.NdShardSpec(ttnn.Shape(shard_shape), grid))


HEIGHT, WIDTH, BLOCK = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
DRAM = ttnn.BufferType.DRAM

# (shape, memory config); uneven cases leave a partial last shard, and width/block/ND then pad the last dim.
SHARDED_INPUTS = {
    "height": ((64, 64), legacy_sharded(HEIGHT, core_range(4, 1), [16, 64])),
    "height_uneven": ((60, 64), legacy_sharded(HEIGHT, core_range(4, 1), [16, 64])),
    "height_dram": ((64, 64), legacy_sharded(HEIGHT, core_range(4, 1), [16, 64], DRAM)),
    "width": ((32, 256), legacy_sharded(WIDTH, core_range(4, 1), [32, 64])),
    "width_uneven": ((32, 250), legacy_sharded(WIDTH, core_range(4, 1), [32, 64])),
    "width_narrow": ((32, 40), legacy_sharded(WIDTH, core_range(4, 1), [32, 10])),
    "width_dram": ((32, 256), legacy_sharded(WIDTH, core_range(4, 1), [32, 64], DRAM)),
    "block": ((64, 256), legacy_sharded(BLOCK, core_range(4, 2), [32, 64])),
    "block_uneven": ((60, 250), legacy_sharded(BLOCK, core_range(4, 2), [32, 64])),
    "nd": ((2, 30, 100), nd_sharded(core_range(4, 2), [1, 16, 32])),
    "nd_dram": ((2, 30, 100), nd_sharded(core_range(6, 1), [1, 16, 32], DRAM)),
}


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.bfloat16, ttnn.uint8])
@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("case", list(SHARDED_INPUTS))
def test_isunique_sharded_input(case, dim, dtype, device):
    shape, memory_config = SHARDED_INPUTS[case]
    x = make_input(shape, dim, dtype)
    out = run(x, dtype, device, dim, input_memory_config=memory_config)
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert out.memory_config().buffer_type == memory_config.buffer_type
    check(out, reference(x, dim, False))


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.bfloat16])
@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize(
    "shape, memory_config",
    [
        ((64, 64), legacy_sharded(HEIGHT, core_range(2, 1), [32, 64])),
        ((32, 256), legacy_sharded(WIDTH, core_range(4, 1), [32, 64])),
        ((64, 256), legacy_sharded(BLOCK, core_range(4, 2), [32, 64])),
        ((2, 64, 96), nd_sharded(core_range(4, 2), [1, 32, 32])),
    ],
    ids=["height", "width", "block", "nd"],
)
def test_isunique_sharded_tile_input(shape, memory_config, dim, dtype, device):
    x = make_input(shape, dim, dtype)
    out = run(x, dtype, device, dim, layout=ttnn.TILE_LAYOUT, input_memory_config=memory_config)
    check(out, reference(x, dim, False))


# (output shape, memory config). width_wide_uneven pads 250 to 300, so the second segment of its last page is padding.
SHARDED_OUTPUTS = {
    "height": ((64, 64), legacy_sharded(HEIGHT, core_range(4, 1), [16, 64])),
    "height_dram": ((64, 64), legacy_sharded(HEIGHT, core_range(4, 1), [16, 64], DRAM)),
    "width": ((64, 64), legacy_sharded(WIDTH, core_range(4, 1), [64, 16])),
    "width_uneven": ((32, 250), legacy_sharded(WIDTH, core_range(4, 1), [32, 64])),
    "width_wide_uneven": ((32, 250), legacy_sharded(WIDTH, core_range(3, 1), [32, 100])),
    "width_1d": ((64,), legacy_sharded(WIDTH, core_range(4, 1), [1, 16])),
    "block": ((64, 256), legacy_sharded(BLOCK, core_range(4, 2), [32, 64])),
    "block_uneven": ((60, 250), legacy_sharded(BLOCK, core_range(4, 2), [32, 64])),
    "nd": ((2, 30, 100), nd_sharded(core_range(4, 2), [1, 16, 32])),
    "nd_dram": ((2, 30, 100), nd_sharded(core_range(6, 1), [1, 16, 32], DRAM)),
}


def input_for_output(out_shape, mode):
    """Row mode checks a trailing dim of 20 values; column mode checks a leading dim of 3."""
    if mode == "row":
        return make_input(out_shape + (20,), -1, ttnn.int32), -1
    return make_input((3,) + out_shape, 0, ttnn.int32), 0


def check_sharded(out, memory_config, expected):
    assert out.memory_config().memory_layout == memory_config.memory_layout
    assert out.memory_config().buffer_type == memory_config.buffer_type
    check(out, expected)


@pytest.mark.parametrize("mode", ["row", "column"])
@pytest.mark.parametrize("case", list(SHARDED_OUTPUTS))
def test_isunique_sharded_output(case, mode, device):
    out_shape, memory_config = SHARDED_OUTPUTS[case]
    x, dim = input_for_output(out_shape, mode)
    out = run(x, ttnn.int32, device, dim, memory_config=memory_config)
    check_sharded(out, memory_config, reference(x, dim, False))


@pytest.mark.parametrize("mode", ["row", "column"])
@pytest.mark.parametrize("case", ["height", "width_wide_uneven", "block_uneven", "nd"])
def test_isunique_sharded_preallocated_out(case, mode, device):
    out_shape, memory_config = SHARDED_OUTPUTS[case]
    x, dim = input_for_output(out_shape, mode)
    out = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.int64),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    result = run(x, ttnn.int32, device, dim, out=out)
    check_sharded(out, memory_config, reference(x, dim, False))
    check_sharded(result, memory_config, reference(x, dim, False))


def test_isunique_sharded_input_and_output(device):
    x = make_input((3, 32, 250), 0, ttnn.int32)
    input_memory_config = legacy_sharded(BLOCK, core_range(4, 3), [32, 64])
    out_shape, memory_config = SHARDED_OUTPUTS["width_uneven"]
    out = run(x, ttnn.int32, device, 0, input_memory_config=input_memory_config, memory_config=memory_config)
    check_sharded(out, memory_config, reference(x, 0, False))


@pytest.mark.parametrize("side", ["input", "output"])
def test_isunique_sharded_program_cache(side, device):
    config_a = legacy_sharded(HEIGHT, core_range(4, 1), [16, 64])
    config_b = legacy_sharded(HEIGHT, core_range(2, 1), [32, 64])

    def run_with(config, seed):
        if side == "input":
            x = make_input((64, 64), 1, ttnn.int32, seed=seed)
            check(run(x, ttnn.int32, device, 1, input_memory_config=config), reference(x, 1, False))
        else:
            x = make_input((3, 64, 64), 0, ttnn.int32, seed=seed)
            check(run(x, ttnn.int32, device, 0, memory_config=config), reference(x, 0, False))

    run_with(config_a, 0)
    entries = device.num_program_cache_entries()
    run_with(config_a, 1)
    assert device.num_program_cache_entries() == entries
    run_with(config_b, 2)
    assert device.num_program_cache_entries() == entries + 1


@pytest.mark.parametrize(
    "shape, dim, keepdim",
    [((3, 0), 1, False), ((3, 0), None, False), ((0, 4), 0, False), ((0, 4), 1, False), ((3, 0), 1, True)],
)
def test_isunique_empty(shape, dim, keepdim, device):
    x = torch.zeros(shape, dtype=torch.int64)
    check(run(x, ttnn.int32, device, dim, keepdim), reference(x, dim, keepdim))


@pytest.mark.parametrize("keepdim", [False, True])
def test_isunique_scalar(keepdim, device):
    x = torch.tensor(5)
    check(run(x, ttnn.int32, device, None, keepdim), reference(x, None, keepdim))


def test_isunique_program_cache(device):
    shape, dim = (64, 33), 1
    x0 = make_input(shape, dim, ttnn.int32, seed=0)
    check(run(x0, ttnn.int32, device, dim), reference(x0, dim, False))
    entries = device.num_program_cache_entries()
    x1 = make_input(shape, dim, ttnn.int32, seed=1)
    check(run(x1, ttnn.int32, device, dim), reference(x1, dim, False))
    assert device.num_program_cache_entries() == entries


def test_isunique_l1_input_and_output(device):
    x = make_input((40, 33), 0, ttnn.int32)
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out = ttnn.experimental.isunique(x_tt, 0, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    check(out, reference(x, 0, False))


def test_isunique_preallocated_out(device):
    x = make_input((8, 21), 1, ttnn.uint16)
    out = ttnn.from_torch(
        torch.zeros(8, dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    result = run(x, ttnn.uint16, device, 1, out=out)
    check(out, reference(x, 1, False))
    check(result, reference(x, 1, False))


@pytest.mark.parametrize(
    "out_shape, out_dtype, out_layout, message",
    [
        ((7,), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "isunique: out shape must be"),
        ((1, 8), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "isunique: out shape must be"),
        ((8,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, "isunique: out dtype must be UINT32"),
        ((8,), ttnn.uint32, ttnn.TILE_LAYOUT, "isunique: out must be ROW_MAJOR"),
    ],
)
def test_isunique_rejects_wrong_out(out_shape, out_dtype, out_layout, message, device, expect_error):
    x = make_input((8, 21), 1, ttnn.int32)
    out = ttnn.from_torch(torch.zeros(out_shape, dtype=torch.int64), dtype=out_dtype, layout=out_layout, device=device)
    with expect_error(RuntimeError, message):
        run(x, ttnn.int32, device, 1, out=out)


def test_isunique_rejects_memory_config_not_matching_out(device, expect_error):
    x = make_input((8, 21), 1, ttnn.int32)
    out = ttnn.from_torch(
        torch.zeros(8, dtype=torch.int64),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "isunique: memory_config .* does not match the memory config .* of out"):
        run(x, ttnn.int32, device, 1, memory_config=ttnn.L1_MEMORY_CONFIG, out=out)


def test_isunique_rejects_more_than_2_31_values(device, expect_error):
    spec = ttnn.TensorSpec([32769, 65536], ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, buffer_type=ttnn.BufferType.DRAM)
    x = ttnn.allocate_tensor_on_device(spec, device)
    with expect_error(RuntimeError, "isunique: input has 2147549184 values, more than the supported 2147483648"):
        ttnn.experimental.isunique(x)


def test_isunique_rejects_bfloat8_b(device, expect_error):
    x = ttnn.from_torch(torch.rand(32, 32), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "isunique: input dtype must be"):
        ttnn.experimental.isunique(x, 1)


@pytest.mark.parametrize("tile", [(16, 32), (32, 16)])
def test_isunique_rejects_non_32x32_tiles(tile, device, expect_error):
    x = ttnn.from_torch(
        torch.rand(40, 24), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile(tile)
    )
    with expect_error(RuntimeError, "isunique: TILE input must use 32x32 tiles"):
        ttnn.experimental.isunique(x, 1)


def test_isunique_rejects_host_tensor(expect_error):
    x = ttnn.from_torch(torch.zeros(4, 4, dtype=torch.int64), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    with expect_error(RuntimeError, "isunique: input tensor must be on a device"):
        ttnn.experimental.isunique(x, 1)


def test_isunique_rejects_deallocated_input(device, expect_error):
    x = ttnn.from_torch(
        torch.zeros(4, 4, dtype=torch.int64), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    ttnn.deallocate(x)
    with expect_error(RuntimeError, "isunique: input tensor must be allocated"):
        ttnn.experimental.isunique(x, 1)


@pytest.mark.parametrize("dim", [2, -3])
def test_isunique_rejects_dim_out_of_range(dim, device, expect_error):
    x = ttnn.from_torch(
        torch.zeros(4, 4, dtype=torch.int64), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "isunique: dim .* out of range"):
        ttnn.experimental.isunique(x, dim)
