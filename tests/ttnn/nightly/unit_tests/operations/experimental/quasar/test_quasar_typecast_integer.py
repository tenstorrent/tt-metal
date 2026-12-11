# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.typecast to and from int32, uint8 and int8 on Quasar, with several tiles per core.

Each core's second tile lands in the other half of Dest; on Quasar the fp16 load / store modes got
that half wrong in a 32-bit Dest, and an Int32 input must unpack to Dest. One tile per core hides both.
An 8-bit input unpacks straight to Dest and needs the Dest loan, or math reads the previous program's
Dest: the 8-bit tests cast two different inputs in a row so a stale result cannot pass.
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import skip_unless_quasar


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _shape(device, tiles_per_core=3):
    grid = device.compute_with_storage_grid_size()
    return (1, 1, 32 * grid.x * grid.y, 32 * tiles_per_core)


@pytest.mark.parametrize("src_dtype, high", [(ttnn.bfloat16, 2**20), (ttnn.float32, 2**20)])
def test_typecast_float_to_int32(device, src_dtype, high):
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if src_dtype == ttnn.bfloat16 else torch.float32
    x = torch.randint(-high, high, _shape(device)).to(torch_dtype)  # integer valued: the cast is exact
    src = ttnn.from_torch(x, dtype=src_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.typecast(src, ttnn.int32)
    assert out.dtype == ttnn.int32
    got = ttnn.to_torch(out).to(torch.int64)
    ref = x.to(torch.int64)
    assert torch.equal(got, ref), f"{(got != ref).sum().item()}/{ref.numel()} elements differ"


@pytest.mark.parametrize("dst_dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("high", [2**8, 2**30])
def test_typecast_int32_to_float(device, dst_dtype, high):
    torch.manual_seed(0)
    x = torch.randint(-high, high, _shape(device), dtype=torch.int32)
    src = ttnn.from_torch(x, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.typecast(src, dst_dtype)
    assert out.dtype == dst_dtype
    got = ttnn.to_torch(out).double()
    # The expected value is the int rounded to the target format by the host (round to nearest even).
    ref = x.to(torch.float32 if dst_dtype == ttnn.float32 else torch.bfloat16).double()
    assert torch.equal(got, ref), f"{(got != ref).sum().item()}/{ref.numel()} elements differ"


@pytest.mark.parametrize("src_dtype, dst_dtype", [(ttnn.int32, ttnn.float32), (ttnn.float32, ttnn.int32)])
def test_typecast_int32_height_sharded(device, src_dtype, dst_dtype):
    # Same-size tiles take the sharded factory; 3 tiles per shard reach both halves of Dest.
    torch.manual_seed(0)
    num_cores = 2
    shape = (1, 1, 32 * num_cores, 96)
    torch_dtype = torch.int32 if src_dtype == ttnn.int32 else torch.float32
    x = torch.randint(-(2**20), 2**20, shape).to(torch_dtype)
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, device.compute_with_storage_grid_size(), True)
    spec = ttnn.ShardSpec(shard_grid, [32, 96], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    src = ttnn.from_torch(x, dtype=src_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config)
    out = ttnn.typecast(src, dst_dtype, memory_config=mem_config)
    assert out.dtype == dst_dtype
    assert out.memory_config().is_sharded()
    got = ttnn.to_torch(out).double()
    assert torch.equal(got, x.double()), f"{(got != x.double()).sum().item()}/{x.numel()} elements differ"


def test_typecast_int32_to_bf16_row_major(device):
    # Row-major input takes the chunked row-major factory.
    torch.manual_seed(0)
    x = torch.randint(-(2**20), 2**20, (1, 1, 64, 256), dtype=torch.int32)
    src = ttnn.from_torch(x, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.typecast(src, ttnn.bfloat16)
    assert out.dtype == ttnn.bfloat16
    got = ttnn.to_torch(out).double()
    ref = x.to(torch.bfloat16).double()
    assert torch.equal(got, ref), f"{(got != ref).sum().item()}/{ref.numel()} elements differ"


def _cast_twice(device, src_dtype, dst_dtype, make_input, to_ref):
    # Two different inputs in a row: a cast that reads the previous program's Dest returns the first input
    # for the second call.
    for seed in (0, 1):
        torch.manual_seed(seed)
        x = make_input()
        src = ttnn.from_torch(x, dtype=src_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.typecast(src, dst_dtype)
        assert out.dtype == dst_dtype
        got = ttnn.to_torch(out).to(torch.int64)
        ref = to_ref(x)
        assert torch.equal(got, ref), f"seed {seed}: {(got != ref).sum().item()}/{ref.numel()} elements differ"


@pytest.mark.parametrize("src_dtype, dst_dtype", [(ttnn.bfloat16, ttnn.uint8), (ttnn.uint8, ttnn.bfloat16)])
def test_typecast_uint8(device, src_dtype, dst_dtype):
    torch_dtype = torch.uint8 if src_dtype == ttnn.uint8 else torch.bfloat16
    _cast_twice(
        device,
        src_dtype,
        dst_dtype,
        lambda: torch.randint(0, 256, _shape(device)).to(torch_dtype),
        lambda x: x.to(torch.int64),
    )


@pytest.mark.parametrize("src_dtype, dst_dtype", [(ttnn.bfloat16, ttnn.int8), (ttnn.int8, ttnn.bfloat16)])
@pytest.mark.parametrize("low", [0, -128], ids=["non_negative", "negative"])
def test_typecast_int8(device, src_dtype, dst_dtype, low):
    torch_dtype = torch.int8 if src_dtype == ttnn.int8 else torch.bfloat16
    _cast_twice(
        device,
        src_dtype,
        dst_dtype,
        lambda: torch.randint(low, 128, _shape(device)).to(torch_dtype),
        lambda x: x.to(torch.int64),
    )


# ttnn INT8 is two's complement and covers [-128, 127], including -128. The first elements of the input are the
# edge values of that range, the rest is random over all of it; both directions and the 32-bit endpoints.
_INT8_EDGES = [-128, -127, -126, -65, -64, -2, -1, 0, 1, 2, 63, 64, 126, 127]


def _int8_edge_input(device, torch_dtype):
    x = torch.randint(-128, 128, _shape(device))
    x.view(-1)[: len(_INT8_EDGES)] = torch.tensor(_INT8_EDGES)
    return x.to(torch_dtype)


@pytest.mark.parametrize(
    "other_dtype, torch_other",
    [(ttnn.bfloat16, torch.bfloat16), (ttnn.float32, torch.float32), (ttnn.int32, torch.int32)],
    ids=["bfloat16", "float32", "int32"],
)
def test_typecast_int8_full_range(device, other_dtype, torch_other):
    x = _int8_edge_input(device, torch.int8)
    src = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
    widened = ttnn.typecast(src, other_dtype)
    assert widened.dtype == other_dtype
    got = ttnn.to_torch(widened).to(torch.int64)
    assert torch.equal(
        got, x.to(torch.int64)
    ), f"int8 -> {other_dtype}: {(got != x.to(torch.int64)).sum().item()} differ"

    # And back: the widened values are exactly the int8 range, so the round trip is the identity.
    src = ttnn.from_torch(x.to(torch_other), dtype=other_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    narrowed = ttnn.typecast(src, ttnn.int8)
    assert narrowed.dtype == ttnn.int8
    got = ttnn.to_torch(narrowed).to(torch.int64)
    assert torch.equal(
        got, x.to(torch.int64)
    ), f"{other_dtype} -> int8: {(got != x.to(torch.int64)).sum().item()} differ"


@pytest.mark.parametrize(
    "src_dtype, torch_src",
    [(ttnn.bfloat16, torch.bfloat16), (ttnn.float32, torch.float32), (ttnn.int32, torch.int32)],
    ids=["bfloat16", "float32", "int32"],
)
def test_typecast_to_int8_saturates(device, src_dtype, torch_src):
    # A value outside [-128, 127] saturates to the nearest end of the range.
    values = [-300, -200, -129, -128, -127, 127, 128, 129, 200, 300]
    x = torch.randint(-300, 301, _shape(device))
    x.view(-1)[: len(values)] = torch.tensor(values)
    x = x.to(torch_src)
    src = ttnn.from_torch(x, dtype=src_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.typecast(src, ttnn.int8)
    assert out.dtype == ttnn.int8
    got = ttnn.to_torch(out).to(torch.int64)
    ref = x.to(torch.int64).clamp(-128, 127)
    assert torch.equal(got, ref), f"{(got != ref).sum().item()}/{ref.numel()} elements differ"
