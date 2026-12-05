# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize("predicate_dtype", [ttnn.uint16, ttnn.float32])
@pytest.mark.parametrize(
    "value_dtypes",
    [
        (ttnn.float32, ttnn.float32),
        (ttnn.bfloat16, ttnn.bfloat16),
        (ttnn.bfloat16, ttnn.float32),
        (ttnn.float32, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize("output_dtype", [ttnn.int32, ttnn.uint16])
@pytest.mark.parametrize("broadcast", ["none", "row", "column"])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
def test_where_float_values_integer_output(
    device, predicate_dtype, value_dtypes, output_dtype, broadcast, memory_config
):
    if device.arch() == ttnn.device.Arch.QUASAR and (predicate_dtype == ttnn.uint16 or output_dtype == ttnn.uint16):
        pytest.skip("UINT16 typecast is not supported on Quasar")
    z = torch.arange(1024).reshape(32, 32)
    predicate = (z % 3 != 0).to(torch.int32)
    a = (z % 11 + 1).float()
    b = (z % 7 + 15).float() + 0.999
    a = a.to(torch.bfloat16).float() if value_dtypes[0] == ttnn.bfloat16 else a
    b = b.to(torch.bfloat16).float() if value_dtypes[1] == ttnn.bfloat16 else b
    if broadcast == "row":
        a, b = a[:1, :], b[:1, :]
    elif broadcast == "column":
        a, b = a[:, :1], b[:, :1]
    p = ttnn.from_torch(predicate, dtype=predicate_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    x = ttnn.from_torch(a, dtype=value_dtypes[0], layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.from_torch(b, dtype=value_dtypes[1], layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.full((32, 32), 99, dtype=torch.int32),
        dtype=output_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    float_out = ttnn.from_torch(torch.zeros((32, 32)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    for lhs, rhs, host_lhs, host_rhs in [(x, y, a, b), (y, x, b, a)]:
        expected = torch.where(predicate.bool(), host_lhs, host_rhs)
        control = ttnn.where(p, lhs, rhs, output_tensor=float_out)
        assert torch.equal(ttnn.to_torch(control).float(), expected)
        result = ttnn.where(p, lhs, rhs, output_tensor=out)
        assert result.buffer_address() == out.buffer_address()
        # Integer outputs convert like ttnn.typecast of the FP32 control, whatever its UINT16 rounding mode;
        # INT32 also has to truncate like torch.
        converted = ttnn.to_torch(ttnn.typecast(control, output_dtype)).to(torch.int32)
        if output_dtype == ttnn.int32:
            assert torch.equal(converted, torch.trunc(expected).to(torch.int32))
        assert torch.equal(ttnn.to_torch(result).to(torch.int32), converted)


@pytest.mark.parametrize("predicate_dtype", [ttnn.uint16, ttnn.float32])
@pytest.mark.parametrize("value_dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("output_dtype", [ttnn.int32, ttnn.uint16])
@pytest.mark.parametrize("broadcast", ["none", "row", "column"])
@pytest.mark.parametrize("variant", ["TTS", "TST"])
# 257 is not a bfloat16 value: the select has to keep it exact for the integer output.
@pytest.mark.parametrize("scalar", [3.5, 257.0])
def test_where_scalar_float_values_integer_output(
    device, predicate_dtype, value_dtype, output_dtype, broadcast, variant, scalar
):
    if device.arch() == ttnn.device.Arch.QUASAR and (predicate_dtype == ttnn.uint16 or output_dtype == ttnn.uint16):
        pytest.skip("UINT16 typecast is not supported on Quasar")
    memory_config = ttnn.DRAM_MEMORY_CONFIG if variant == "TTS" else ttnn.L1_MEMORY_CONFIG
    z = torch.arange(1024).reshape(32, 32)
    predicate = (z % 3 != 0).to(torch.int32)
    a = (z % 7 + 15).float() + 0.5
    if broadcast == "row":
        a = a[:1, :]
    elif broadcast == "column":
        a = a[:, :1]
    p = ttnn.from_torch(predicate, dtype=predicate_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    x = ttnn.from_torch(a, dtype=value_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    expected = (
        torch.where(predicate.bool(), a, scalar) if variant == "TTS" else torch.where(predicate.bool(), scalar, a)
    )
    out = ttnn.from_torch(
        torch.full((32, 32), 99, dtype=torch.int32),
        dtype=output_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )

    # The FLOAT32 control selects from FLOAT32 copies, so it holds the scalar exactly whatever the value dtype.
    p32 = ttnn.from_torch(predicate.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    x32 = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    float_out = ttnn.from_torch(torch.zeros((32, 32)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    control = ttnn.where(p32, *((x32, scalar) if variant == "TTS" else (scalar, x32)), output_tensor=float_out)
    assert torch.equal(ttnn.to_torch(control).float(), expected)

    result = ttnn.where(p, *((x, scalar) if variant == "TTS" else (scalar, x)), output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    converted = ttnn.to_torch(ttnn.typecast(control, output_dtype)).to(torch.int32)
    if output_dtype == ttnn.int32:
        assert torch.equal(converted, torch.trunc(expected).to(torch.int32))
    assert torch.equal(ttnn.to_torch(result).to(torch.int32), converted)


@pytest.mark.parametrize("output_dtype", [ttnn.uint32, ttnn.int32])
@pytest.mark.parametrize("value_dtype", [ttnn.float32, ttnn.bfloat8_b])
@pytest.mark.parametrize("shape", [(32, 32), (33, 45)])
@pytest.mark.parametrize("variant", ["TTS", "TST"])
def test_where_scalar_integer_output_dtypes_and_shapes(device, output_dtype, value_dtype, shape, variant):
    # A UINT32 output, a block-float value tensor (cast up to FLOAT32 first) and a shape with tile padding all go
    # through the select-in-FLOAT32-then-cast path.
    z = torch.arange(shape[0] * shape[1]).reshape(shape)
    predicate = (z % 3 != 0).to(torch.int32)
    # Multiples of 0.5 below 32: exact in bfloat8_b too.
    a = (z % 7 + 15).float() + 0.5
    scalar = 3.0
    p = ttnn.from_torch(predicate, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    x = ttnn.from_torch(a, dtype=value_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.int32), dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    args = (x, scalar) if variant == "TTS" else (scalar, x)
    expected = (
        torch.where(predicate.bool(), a, scalar) if variant == "TTS" else torch.where(predicate.bool(), scalar, a)
    )

    result = ttnn.where(p, *args, output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    assert result.dtype == output_dtype
    assert torch.equal(ttnn.to_torch(result).to(torch.int64), torch.trunc(expected).to(torch.int64))


@pytest.mark.parametrize("variant", ["TTS", "TST"])
@pytest.mark.parametrize("value_dtype", [ttnn.float32, ttnn.bfloat16])
def test_where_scalar_negative_values_int32_output_truncate(device, variant, value_dtype):
    # Negative non-integers are where truncation (toward zero) differs from floor and round: -3.5 -> -3.
    z = torch.arange(1024).reshape(32, 32)
    predicate = (z % 3 != 0).to(torch.int32)
    a = (z % 7 - 3).float() - 0.5
    scalar = -3.5
    p = ttnn.from_torch(predicate, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    x = ttnn.from_torch(a, dtype=value_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros((32, 32), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device
    )
    args = (x, scalar) if variant == "TTS" else (scalar, x)
    expected = (
        torch.where(predicate.bool(), a, scalar) if variant == "TTS" else torch.where(predicate.bool(), scalar, a)
    )

    result = ttnn.where(p, *args, output_tensor=out)
    assert torch.equal(ttnn.to_torch(result).to(torch.int32), torch.trunc(expected).to(torch.int32))


@pytest.mark.parametrize("broadcast", ["none", "row"])
@pytest.mark.parametrize("variant", ["TTS", "TST"])
def test_where_scalar_height_sharded_integer_output(device, variant, broadcast):
    # The select runs in the output's memory config, so a sharded integer output keeps its shard spec.
    shape = (1, 1, 128, 64)
    sharded = ttnn.create_sharded_memory_config(
        shape=(32, 64),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    z = torch.arange(128 * 64).reshape(shape)
    predicate = (z % 3 != 0).to(torch.int32)
    a = (z % 7 - 3).float() - 0.5
    if broadcast == "row":
        a = a[..., :1, :]
    scalar = 3.5
    p = ttnn.from_torch(predicate, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded)
    x = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded,
    )
    args = (x, scalar) if variant == "TTS" else (scalar, x)
    expected = (
        torch.where(predicate.bool(), a, scalar) if variant == "TTS" else torch.where(predicate.bool(), scalar, a)
    )

    result = ttnn.where(p, *args, output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    assert result.memory_config() == sharded
    assert torch.equal(ttnn.to_torch(result).to(torch.int32), torch.trunc(expected).to(torch.int32))


@pytest.mark.parametrize("variant", ["TTS", "TST"])
def test_where_scalar_uint8_output(device, variant):
    z = torch.arange(1024).reshape(32, 32)
    predicate = (z % 3 != 0).to(torch.int32)
    a = (z % 7 + 15).float() + 0.5
    scalar = 200.5
    p = ttnn.from_torch(predicate, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    x = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(
        torch.zeros((32, 32), dtype=torch.uint8), dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device
    )
    args = (x, scalar) if variant == "TTS" else (scalar, x)
    expected = (
        torch.where(predicate.bool(), a, scalar) if variant == "TTS" else torch.where(predicate.bool(), scalar, a)
    )

    result = ttnn.where(p, *args, output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    assert result.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(result).to(torch.int32), torch.trunc(expected).to(torch.int32))
