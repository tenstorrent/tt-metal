# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Inputs over each dtype's whole range, an exact comparison, and shared memory-config helpers, for tests of ops
that must not change values."""

import math

import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_equal

# torch dtype of the values, the signed int dtype with the same bits, and the number of mantissa bits.
_FLOATS = {
    ttnn.bfloat16: (torch.bfloat16, torch.int16, 7),
    ttnn.float32: (torch.float32, torch.int32, 23),
}
# torch dtype that ttnn.from_torch takes for the dtype, and the dtype's smallest and largest values.
_INTS = {
    ttnn.int32: (torch.int32, -(2**31), 2**31 - 1),
    ttnn.uint32: (torch.uint32, 0, 2**32 - 1),
    ttnn.uint16: (torch.uint16, 0, 2**16 - 1),
    ttnn.uint8: (torch.uint8, 0, 2**8 - 1),
    ttnn.int8: (torch.int8, -(2**7), 2**7 - 1),
}
_BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def full_range_input(shape, dtype, seed=0, nan=True, negative_zero=True):
    """Random values over ``dtype``'s whole range, as a torch tensor that ``ttnn.from_torch`` takes for ``dtype``.

    Floats get random signs, exponents and mantissas, so every normal exponent occurs. Their first elements are
    +inf, -inf, NaN (left out if ``nan`` is False), -0.0 (left out if ``negative_zero`` is False) and +0.0. Subnormals
    are left out, since the hardware may flush them to zero. Integers cover their whole range, and their first elements
    are their smallest and largest values. Block floats share one exponent per 16 values, and MX formats one scale per
    32, so both get standard normal values instead. FP8_E4M3 gets every value it holds except subnormals, which the
    host conversion flushes to zero: NaN and -0.0 (each left out as above), +0.0 and every normal value up to +-448,
    repeated over the shape.
    """
    if dtype == ttnn.fp8_e4m3:
        values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        keep = (values == 0) | (values.abs() >= 2.0**-6)
        if nan:
            keep |= values.isnan()
        if not negative_zero:
            keep &= ~((values == 0) & values.signbit())
        values = values[keep]
        count = math.prod(shape)
        return values.repeat(count // values.numel() + 1)[:count].reshape(shape)
    torch.manual_seed(seed)
    if dtype in _FLOATS:
        torch_dtype, bits_dtype, mantissa_bits = _FLOATS[dtype]
        exponent_bits = torch.finfo(torch_dtype).bits - 1 - mantissa_bits
        exponent = torch.randint(1, 2**exponent_bits - 1, shape)  # all-zero and all-one exponents are not normal
        mantissa = torch.randint(0, 2**mantissa_bits, shape)
        magnitude = ((exponent << mantissa_bits) | mantissa).to(bits_dtype).view(torch_dtype)
        values = torch.where(torch.randint(0, 2, shape, dtype=torch.bool), -magnitude, magnitude)
        special = [math.inf, -math.inf] + ([math.nan] if nan else []) + ([-0.0] if negative_zero else []) + [0.0]
        values.view(-1)[: len(special)] = torch.tensor(special, dtype=torch_dtype)
        return values
    if dtype in _INTS:
        torch_dtype, low, high = _INTS[dtype]
        values = torch.randint(low, high + 1, shape, dtype=torch.int64)
        values.view(-1)[:2] = torch.tensor([low, high])
        return values.to(torch_dtype)
    if dtype in _BLOCK_FLOATS or dtype in ttnn.MX_DTYPES:
        return torch.randn(shape, dtype=torch.float32)
    raise ValueError(f"no input for {dtype}")


def one_exponent_input(shape, seed=0):
    """Values in +-[1, 2) for a block float. They share one exponent, so values an op moves into another block of the
    tile come back exactly."""
    torch.manual_seed(seed)
    magnitude = 1 + torch.rand(shape)
    return torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)


def block_shards(shard_shape, grid_y, grid_x):
    """An L1 BLOCK-sharded config with ``shard_shape`` (height, width) shards on a ``grid_y`` x ``grid_x`` core grid.

    A ROW_MAJOR shard one row high on two or more shard columns is the layout of #67023.
    """
    return ttnn.create_sharded_memory_config(
        shard_shape,
        core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        strategy=ttnn.ShardStrategy.BLOCK,
        use_height_and_width_as_shard_shape=True,
    )


def contiguous_1d_shards(shard_shape, num_cores=None, grid_end=None):
    """An L1 ND-sharded config with ``shard_shape`` shards placed CONTIGUOUS_1D.

    Pass ``num_cores`` for a column of that many cores starting at (0, 0), or ``grid_end`` (x, y) for the
    rectangle from (0, 0) to ``grid_end``.

    A ROW_MAJOR ``[..., 1, w]`` shard narrower than the row folds its page grid the same way as a one-row BLOCK shard.
    """
    assert (num_cores is None) != (grid_end is None), "pass exactly one of num_cores and grid_end"
    if grid_end is None:
        grid_end = (0, num_cores - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))])
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape), grid, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


def assert_exact(expected, actual, signed_zeros=True):
    """Same shape and the same values, compared as float64 so every dtype above compares exactly.

    NaN matches NaN, and -0.0 matches only -0.0, unless ``signed_zeros`` is False.
    """
    assert list(expected.shape) == list(actual.shape), f"shape {list(actual.shape)} != {list(expected.shape)}"
    expected, actual = expected.to(torch.float64), actual.to(torch.float64)
    same = expected == actual
    if signed_zeros:
        same &= expected.signbit() == actual.signbit()
    same |= expected.isnan() & actual.isnan()
    differ = (~same).nonzero().tolist()
    assert not differ, (
        f"{len(differ)} of {same.numel()} values differ; at {differ[0]}: "
        f"{actual[tuple(differ[0])].item()} != {expected[tuple(differ[0])].item()}"
    )


def int_values(tensor, dtype):
    """Sorted distinct values of an INT32 or UINT32 torch tensor, with UINT32 read as unsigned."""
    values = tensor.to(torch.int64)
    if dtype == ttnn.uint32:
        values &= 0xFFFFFFFF
    return sorted(set(values.flatten().tolist()))


# Fraction bits that each block float holds for values that share one exponent.
_BLOCK_FLOAT_FRACTION_BITS = {ttnn.bfloat8_b: 6, ttnn.bfloat4_b: 2}


def convertible_input(shape, input_dtype, output_dtype, seed=0):
    """Values for a dtype change from ``input_dtype`` to ``output_dtype`` that keep every value, with no NaN.

    A block-float output gets +-(1 + k / 2**bits): values that share one exponent and fit its fraction bits. A
    block-float input gets standard normal values, so its blocks have different shared exponents and most values sit
    below their block's largest; once quantized to the input dtype, each one is exact in BFLOAT16 and FLOAT32.
    Otherwise the values are BFLOAT16 ``full_range_input`` values without NaN or -0.0, which FLOAT32 also
    holds.
    """
    if output_dtype in _BLOCK_FLOAT_FRACTION_BITS:
        bits = min(
            _BLOCK_FLOAT_FRACTION_BITS[d] for d in (input_dtype, output_dtype) if d in _BLOCK_FLOAT_FRACTION_BITS
        )
        torch.manual_seed(seed)
        magnitude = 1 + torch.randint(0, 2**bits, shape) / 2**bits
        return torch.where(torch.randint(0, 2, shape, dtype=torch.bool), -magnitude, magnitude)
    if input_dtype in _BLOCK_FLOAT_FRACTION_BITS:
        return full_range_input(shape, input_dtype, seed=seed)
    assert {input_dtype, output_dtype} <= {ttnn.bfloat16, ttnn.float32}, f"no convertible input for {input_dtype}"
    return full_range_input(shape, ttnn.bfloat16, seed=seed, nan=False, negative_zero=False).float()


def int8_with_min_value(shape, seed=0):
    """Whole-range int8 values in which every third element is -128, the one value the sign-magnitude Int8 format loses."""
    values = full_range_input(shape, ttnn.int8, seed=seed)
    values.view(-1)[::3] = -128
    return values


def assert_dram_sharded_on_banks(tensor, device):
    """A DRAM-sharded output must place every shard core on row 0 within the device's DRAM-bank columns."""
    mc = tensor.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM, f"expected DRAM output, got {mc.buffer_type}"
    dram_x = device.dram_grid_size().x
    for r in mc.shard_spec.grid.ranges():
        assert r.start.y == 0 and r.end.y == 0, f"DRAM shard core off row 0: {r}"
        assert r.end.x < dram_x, f"DRAM shard core x {r.end.x} >= {dram_x} banks"


def bfloat16_with_special_bits(shape, seed=0):
    """Whole-range BFLOAT16 values with NaNs of other sign and payload bits next to the canonical NaN and -0.0.

    The last two elements are also a NaN and -0.0, so the last tile, which is partial for unaligned shapes, holds them.
    """
    values = full_range_input(shape, ttnn.bfloat16, seed=seed)
    flat = values.view(-1)
    flat[5:7] = torch.tensor([0xFFC1, 0x7F81], dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    flat[-2:] = torch.tensor([math.nan, -0.0], dtype=torch.bfloat16)
    return values


def height_sharded_l1_config(shape, num_cores):
    """L1 height-sharded config that splits the rows of the 4D ``shape`` evenly over ``num_cores`` cores in one row."""
    rows = shape[0] * shape[1] * shape[2]
    return ttnn.create_sharded_memory_config(
        shape=(rows // num_cores, shape[3]),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _ramp_bf16(shape):
    # Multiples of 1/8 in [-6, 6], exact in bfloat16, with a period that does not divide the row lengths used here.
    return ((torch.arange(torch.Size(shape).numel()) % 97 - 48) / 8).reshape(shape).to(torch.bfloat16)


def _core_grid(*ranges):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in ranges})


def _nd_shards(shard_shape, cores):
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape), cores, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
    )
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


def assert_output_memory_config(output, out_config):
    """The output must be in the requested config, or stay sharded by default: a staged op that returned its
    interleaved temporary would still compare equal by value."""
    if out_config is not None:
        assert output.memory_config() == out_config, f"{output.memory_config()} != {out_config}"
    else:
        assert output.memory_config().is_sharded(), f"expected a sharded output, got {output.memory_config()}"


def _ragged_nd_shard_input(device, dtype, shape, shard_shape, grid):
    if dtype == ttnn.int32:
        x = (torch.arange(torch.Size(shape).numel()) % 97).reshape(shape).to(torch.int32)
    else:
        x = _ramp_bf16(shape)
    config = _nd_shards(shard_shape, _core_grid(grid))
    return x, ttnn.to_memory_config(
        ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device), config
    )


def run_ragged_nd_shard_transpose(device, op, dtype, out_config, shape, shard_shape, grid):
    """Swaps the last two dims of a ROW_MAJOR tensor in ragged ND shards with ``op`` and compares exactly."""
    x, t = _ragged_nd_shard_input(device, dtype, shape, shard_shape, grid)

    if op == "transpose":
        output = ttnn.transpose(t, -2, -1, memory_config=out_config)
    elif op == "quasar_transpose":
        output = ttnn.experimental.quasar.transpose(t, 2, 3, memory_config=out_config)
    else:
        output = ttnn.permute(t, (0, 1, 3, 2), memory_config=out_config)

    assert_equal(x.transpose(-2, -1), ttnn.to_torch(output))
    assert_output_memory_config(output, out_config)


def run_prim_path_permute(device, dims, dtype, out_config, shape, shard_shape, grid):
    """Permutes a ROW_MAJOR tensor in ragged ND shards by ``dims`` and compares exactly."""
    x, t = _ragged_nd_shard_input(device, dtype, shape, shard_shape, grid)

    output = ttnn.permute(t, dims, memory_config=out_config)

    assert_equal(x.permute(dims), ttnn.to_torch(output))
    assert_output_memory_config(output, out_config)


def run_padded_width_height_sharded(device, op, dtype, shape, in_shard, out_shard, explicit_output_shard):
    """Swaps the last two dims of a legacy HEIGHT_SHARDED ROW_MAJOR tensor with ``op`` and compares exactly."""
    if dtype == ttnn.bfloat16:
        x = _ramp_bf16(shape)
    else:
        x = (torch.arange(torch.Size(shape).numel()) % 97).reshape(shape)
        x = x.to(torch.int32 if dtype == ttnn.int32 else torch.float32)

    def height_sharded(shard_shape):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_core_grid(((0, 0), (0, 0))), shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        )

    t = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=height_sharded(in_shard)
    )
    out_config = height_sharded(out_shard) if explicit_output_shard else None

    if op == "transpose":
        output = ttnn.transpose(t, 2, 3, memory_config=out_config)
    elif op == "quasar_transpose":
        output = ttnn.experimental.quasar.transpose(t, 2, 3, memory_config=out_config)
    else:
        output = ttnn.permute(t, (0, 1, 3, 2), memory_config=out_config)

    assert_equal(x.transpose(-2, -1), ttnn.to_torch(output))
    assert_output_memory_config(output, out_config)
