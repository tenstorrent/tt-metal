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


@pytest.mark.parametrize("non_negative", [False, True], ids=["full_range", "non_negative"])
@pytest.mark.parametrize("tiles_per_core", [2, 3, 5])
def test_typecast_int8_to_int32_repeated(device, tiles_per_core, non_negative):
    # The tile two places on reuses a tile's Dest half. Its unpack must not overlap the packer's read of the earlier
    # tile: without the wait in CopyTile the last four rows (rows 28-31, columns 16-31) of each such tile came back
    # wrong in most runs. The cast runs several times per width because a single run can pass.
    torch.manual_seed(0)
    x = torch.randint(0 if non_negative else -128, 128, _shape(device, tiles_per_core))
    x.view(-1)[: len(_INT8_EDGES)] = torch.tensor([abs(v) for v in _INT8_EDGES] if non_negative else _INT8_EDGES)
    x = x.to(torch.int8)
    for run in range(6):
        src = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
        got = ttnn.to_torch(ttnn.typecast(src, ttnn.int32)).to(torch.int64)
        assert torch.equal(
            got, x.to(torch.int64)
        ), f"run {run}: {(got != x.to(torch.int64)).sum().item()} elements differ"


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


# INT8 through the row-major and the sharded paths. The tile-layout interleaved tests above reach the INT8 edge values
# through the interleaved factory only; the row-major chunked factory, the layout-change program and the sharded input
# run the same Int8 two's complement kernels on their own buffers. Each test puts the range edges (or the saturating
# values) at the start of every 32-row block, so each shard of the sharded cases and each row block of the
# layout-change cases holds them; the row-major chunked cases split by row, so there they sit in rows 0 and 32 only.
_INT8_SATURATING = [-300, -200, -129, -128, -127, 127, 128, 129, 200, 300]
_OTHER_DTYPES = [(ttnn.bfloat16, torch.bfloat16), (ttnn.float32, torch.float32), (ttnn.int32, torch.int32)]
_OTHER_IDS = ["bfloat16", "float32", "int32"]


def _int8_block_input(shape, torch_dtype, values, low, high):
    x = torch.randint(low, high, shape)
    x[..., ::32, : len(values)] = torch.tensor(values)
    return x.to(torch_dtype)


def _int8_height_sharded_config(device, num_cores=2, width=96):
    # 3 tiles per shard reach both halves of Dest.
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, device.compute_with_storage_grid_size(), True)
    spec = ttnn.ShardSpec(shard_grid, [32, width], ttnn.ShardOrientation.ROW_MAJOR)
    shape = (1, 1, 32 * num_cores, width)
    return shape, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _check_equal(got, ref, what):
    got = got.to(torch.int64)
    ref = ref.to(torch.int64)
    assert torch.equal(got, ref), f"{what}: {(got != ref).sum().item()}/{ref.numel()} elements differ"


@pytest.mark.parametrize("other_dtype, torch_other", _OTHER_DTYPES, ids=_OTHER_IDS)
def test_typecast_int8_row_major(device, other_dtype, torch_other):
    # Row-major input takes the chunked row-major factory; the INT8 range edges include -128.
    torch.manual_seed(0)
    x = _int8_block_input((1, 1, 64, 256), torch.int8, _INT8_EDGES, -128, 128)
    src = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    widened = ttnn.typecast(src, other_dtype)
    assert widened.dtype == other_dtype
    _check_equal(ttnn.to_torch(widened), x, f"row-major int8 -> {other_dtype}")

    # And back: the widened values are exactly the int8 range, so the round trip is the identity.
    src = ttnn.from_torch(x.to(torch_other), dtype=other_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    narrowed = ttnn.typecast(src, ttnn.int8)
    assert narrowed.dtype == ttnn.int8
    _check_equal(ttnn.to_torch(narrowed), x, f"row-major {other_dtype} -> int8")


@pytest.mark.parametrize("src_dtype, torch_src", _OTHER_DTYPES, ids=_OTHER_IDS)
def test_typecast_to_int8_saturates_row_major(device, src_dtype, torch_src):
    # A value outside [-128, 127] saturates to the nearest end of the range.
    torch.manual_seed(0)
    x = _int8_block_input((1, 1, 64, 256), torch_src, _INT8_SATURATING, -300, 301)
    src = ttnn.from_torch(x, dtype=src_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.typecast(src, ttnn.int8)
    assert out.dtype == ttnn.int8
    _check_equal(ttnn.to_torch(out), x.to(torch.int64).clamp(-128, 127), f"row-major {src_dtype} -> int8")


@pytest.mark.parametrize("other_dtype, torch_other", _OTHER_DTYPES, ids=_OTHER_IDS)
def test_typecast_int8_height_sharded(device, other_dtype, torch_other):
    # INT8 and the wider formats differ in tile size, so these cases run the sharded input through the
    # eltwise program; 3 tiles per shard reach both halves of Dest.
    torch.manual_seed(0)
    shape, mem_config = _int8_height_sharded_config(device)
    x = _int8_block_input(shape, torch.int8, _INT8_EDGES, -128, 128)
    src = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config)
    widened = ttnn.typecast(src, other_dtype, memory_config=mem_config)
    assert widened.dtype == other_dtype
    assert widened.memory_config().is_sharded()
    _check_equal(ttnn.to_torch(widened), x, f"sharded int8 -> {other_dtype}")

    src = ttnn.from_torch(
        x.to(torch_other), dtype=other_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    narrowed = ttnn.typecast(src, ttnn.int8, memory_config=mem_config)
    assert narrowed.dtype == ttnn.int8
    assert narrowed.memory_config().is_sharded()
    _check_equal(ttnn.to_torch(narrowed), x, f"sharded {other_dtype} -> int8")


@pytest.mark.parametrize("src_dtype, torch_src", _OTHER_DTYPES, ids=_OTHER_IDS)
def test_typecast_to_int8_saturates_height_sharded(device, src_dtype, torch_src):
    torch.manual_seed(0)
    shape, mem_config = _int8_height_sharded_config(device)
    x = _int8_block_input(shape, torch_src, _INT8_SATURATING, -300, 301)
    src = ttnn.from_torch(x, dtype=src_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config)
    out = ttnn.typecast(src, ttnn.int8, memory_config=mem_config)
    assert out.dtype == ttnn.int8
    assert out.memory_config().is_sharded()
    _check_equal(ttnn.to_torch(out), x.to(torch.int64).clamp(-128, 127), f"sharded {src_dtype} -> int8")


@pytest.mark.parametrize("other_dtype, torch_other", _OTHER_DTYPES, ids=_OTHER_IDS)
def test_typecast_int8_layout_change(device, other_dtype, torch_other):
    # output_layout changes the layout in the same op (the layout-change program): row-major to tile and back.
    torch.manual_seed(0)
    x = _int8_block_input((1, 1, 64, 256), torch.int8, _INT8_EDGES, -128, 128)
    rm_int8 = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    widened = ttnn.typecast(rm_int8, other_dtype, output_layout=ttnn.TILE_LAYOUT)
    assert widened.dtype == other_dtype
    assert widened.layout == ttnn.TILE_LAYOUT
    _check_equal(ttnn.to_torch(widened), x, f"int8 row-major -> {other_dtype} tile")

    tile_int8 = ttnn.from_torch(x, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
    widened = ttnn.typecast(tile_int8, other_dtype, output_layout=ttnn.ROW_MAJOR_LAYOUT)
    assert widened.dtype == other_dtype
    assert widened.layout == ttnn.ROW_MAJOR_LAYOUT
    _check_equal(ttnn.to_torch(widened), x, f"int8 tile -> {other_dtype} row-major")

    rm_other = ttnn.from_torch(x.to(torch_other), dtype=other_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    narrowed = ttnn.typecast(rm_other, ttnn.int8, output_layout=ttnn.TILE_LAYOUT)
    assert narrowed.dtype == ttnn.int8
    assert narrowed.layout == ttnn.TILE_LAYOUT
    _check_equal(ttnn.to_torch(narrowed), x, f"{other_dtype} row-major -> int8 tile")

    tile_other = ttnn.from_torch(x.to(torch_other), dtype=other_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    narrowed = ttnn.typecast(tile_other, ttnn.int8, output_layout=ttnn.ROW_MAJOR_LAYOUT)
    assert narrowed.dtype == ttnn.int8
    assert narrowed.layout == ttnn.ROW_MAJOR_LAYOUT
    _check_equal(ttnn.to_torch(narrowed), x, f"{other_dtype} tile -> int8 row-major")


@pytest.mark.parametrize(
    "in_layout, out_layout",
    [(ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT), (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)],
    ids=["row_major_to_tile", "tile_to_row_major"],
)
@pytest.mark.parametrize("src_dtype, torch_src", _OTHER_DTYPES, ids=_OTHER_IDS)
def test_typecast_to_int8_saturates_layout_change(device, src_dtype, torch_src, in_layout, out_layout):
    torch.manual_seed(0)
    x = _int8_block_input((1, 1, 64, 256), torch_src, _INT8_SATURATING, -300, 301)
    src = ttnn.from_torch(x, dtype=src_dtype, layout=in_layout, device=device)
    out = ttnn.typecast(src, ttnn.int8, output_layout=out_layout)
    assert out.dtype == ttnn.int8
    assert out.layout == out_layout
    _check_equal(ttnn.to_torch(out), x.to(torch.int64).clamp(-128, 127), f"{src_dtype} -> int8 layout change")
