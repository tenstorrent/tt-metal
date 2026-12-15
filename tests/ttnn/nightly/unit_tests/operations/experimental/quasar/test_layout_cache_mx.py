# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""typecast, untilize, to_layout, to_memory_config and paged_update_cache with MX (OCP microscaling) tensors on
Quasar."""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    mx_round_trip,
    pcc_floor,
    skip_unless_quasar,
    to_device,
)

DTYPES = [ttnn.mxint8, ttnn.mxfp8_e4m3, ttnn.mxint4]


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


@pytest.mark.parametrize("dtype", [ttnn.mxint4, ttnn.mxint8])
def test_typecast_bf16_mx_round_trip(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    bf16 = to_device(device, x, ttnn.bfloat16)
    mx = ttnn.typecast(bf16, dtype)
    assert mx.dtype == dtype
    # The device quantizes the bf16-rounded input, so a value near a rounding boundary can land on the other side of
    # it versus the host quantizing the float32 input: compare with the format's floor, not exactly.
    check(mx_round_trip(x, dtype), ttnn.to_torch(mx), pcc_floor(dtype))
    back = ttnn.typecast(mx, ttnn.bfloat16)
    assert back.dtype == ttnn.bfloat16
    # MX -> bf16 is lossless, so the round trip must hold exactly the values the MX tensor held.
    check(ttnn.to_torch(mx), ttnn.to_torch(back), 0.9999)


@pytest.mark.parametrize("src, dst", [(ttnn.mxint8, ttnn.mxfp8_e4m3), (ttnn.mxfp8_e4m3, ttnn.mxint8)])
def test_typecast_mx_to_mx_height_sharded(device, src, dst):
    # Same-size MX formats take the sharded factory, whose output buffer the compute kernel must pop itself
    # (OUT_SELF_LOOP) or the cast never finishes on Quasar (#68923).
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    sharded = ttnn.create_sharded_memory_config(
        (32, 96),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    mx_in = to_device(device, x, src, memory_config=sharded)
    out = ttnn.typecast(mx_in, dst, memory_config=sharded)
    assert out.dtype == dst
    assert out.memory_config().is_sharded()
    # The device casts through bf16: the expected result is the input's values quantized to the target format.
    check(mx_round_trip(ttnn.to_torch(mx_in).to(torch.float32), dst), ttnn.to_torch(out), pcc_floor(src, dst))


# A tile-size change falls back to the general factory reading the sharded tensor.
@pytest.mark.parametrize("src, dst", [(ttnn.mxint8, ttnn.bfloat16), (ttnn.bfloat16, ttnn.mxint4)])
def test_typecast_mx_bf16_height_sharded(device, src, dst):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    shard_grid = ttnn.num_cores_to_corerangeset(2, device.compute_with_storage_grid_size(), True)
    spec = ttnn.ShardSpec(shard_grid, [32, 96], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    mx_in = to_device(device, x, src, memory_config=mem_config)
    out = ttnn.typecast(mx_in, dst)
    assert out.dtype == dst
    assert out.memory_config().is_sharded()
    check(mx_round_trip(ttnn.to_torch(mx_in).float(), dst), ttnn.to_torch(out), pcc_floor(src, dst))


@pytest.mark.parametrize(
    "src_dtype, dst_dtype", [(ttnn.mxint8, ttnn.int32), (ttnn.int32, ttnn.mxint8), (ttnn.mxfp8_e4m3, ttnn.uint8)]
)
def test_typecast_mx_integer_rejected(device, src_dtype, dst_dtype, expect_error):
    x = torch.randint(-50, 50, (1, 1, 32, 32))
    if src_dtype == ttnn.int32:
        src = ttnn.from_torch(x.to(torch.int32), dtype=src_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    else:
        src = to_device(device, x.float(), src_dtype)
    with expect_error(RuntimeError, "MX data format only to or from bfloat16"):
        ttnn.typecast(src, dst_dtype)


# 64x96 fits the one-pass layout-change program, 50x70 does not; MX takes the separate steps either way.
@pytest.mark.parametrize("shape", [(1, 1, 64, 96), (1, 1, 50, 70)])
@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp8_e4m3])
def test_typecast_mx_layout_change(device, shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(shape)
    rm = ttnn.from_torch(x.to(torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    mx = ttnn.typecast(rm, dtype, output_layout=ttnn.TILE_LAYOUT)
    assert mx.dtype == dtype
    assert mx.layout == ttnn.TILE_LAYOUT
    check(mx_round_trip(x.to(torch.bfloat16).float(), dtype), ttnn.to_torch(mx), pcc_floor(dtype))
    back = ttnn.typecast(mx, ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT)
    assert back.dtype == ttnn.bfloat16
    assert back.layout == ttnn.ROW_MAJOR_LAYOUT
    check(ttnn.to_torch(mx), ttnn.to_torch(back), 0.9999)


def test_typecast_mx_row_major_output_rejected(device, expect_error):
    rm = ttnn.from_torch(torch.randn(1, 1, 64, 96).to(torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "requires TILE output layout"):
        ttnn.typecast(rm, ttnn.mxint8, output_layout=ttnn.ROW_MAJOR_LAYOUT)


# A same-dtype copy moves MX tiles as raw bytes (reader -> writer, no compute), so it must round trip bit exactly.
# Converting to or from MX needs the packer and stays out of ttnn.copy, which the last test pins.
ALL_MX_DTYPES = DTYPES + [ttnn.mxfp8_e5m2, ttnn.mxfp6_e2m3, ttnn.mxfp6_e3m2, ttnn.mxfp4, ttnn.mxint2]

# Cover one work-split block (6 tiles) and a multi-core block (34 tiles). Past 33 tiles an MX copy crosses core
# boundaries, and an MX tile's 1056 B stride is not a multiple of the 64 B buffer alignment, so that span is where a
# page stride taken from the padded entry size would shift data instead of failing loudly.
MX_COPY_SHAPES = [(1, 1, 64, 96), (1, 1, 544, 64)]


@pytest.mark.parametrize("dtype", ALL_MX_DTYPES)
@pytest.mark.parametrize("shape", MX_COPY_SHAPES, ids=["6_tiles", "34_tiles"])
@pytest.mark.parametrize("dst", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["L1", "DRAM"])
def test_to_memory_config_mx_interleaved(device, dtype, shape, dst):
    torch.manual_seed(0)
    x = torch.randn(shape)
    # Start in the buffer the move is not targeting: a same-config request short-circuits to a no-op.
    src = ttnn.DRAM_MEMORY_CONFIG if dst.buffer_type == ttnn.BufferType.L1 else ttnn.L1_MEMORY_CONFIG
    mx = to_device(device, x, dtype, memory_config=src)
    moved = ttnn.to_memory_config(mx, dst)
    assert moved.dtype == dtype
    assert moved.memory_config().buffer_type == dst.buffer_type
    assert torch.equal(ttnn.to_torch(mx), ttnn.to_torch(moved))
    back = ttnn.to_memory_config(moved, src)
    assert torch.equal(ttnn.to_torch(back), ttnn.to_torch(mx))


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp8_e4m3])
def test_to_memory_config_mx_sharded(device, dtype):
    # DRAM interleaved -> HEIGHT_SHARDED L1 and back; ttnn.to_memory_config routes both legs to the sharding ops.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    spec = ttnn.ShardSpec(shard_grid, [32, 96], ttnn.ShardOrientation.ROW_MAJOR)
    sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)

    mx = to_device(device, x, dtype)
    on_device = ttnn.to_memory_config(mx, sharded)
    assert on_device.dtype == dtype
    assert on_device.memory_config().is_sharded()
    assert torch.equal(ttnn.to_torch(on_device), ttnn.to_torch(mx))

    back = ttnn.to_memory_config(on_device, ttnn.DRAM_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(back), ttnn.to_torch(mx))


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp8_e4m3])
def test_copy_mx_sharded_to_interleaved(device, dtype):
    # ttnn.assign calls ttnn.copy directly, so a sharded input reaches the copy kernels instead of the
    # sharded_to_interleaved op that ttnn.to_memory_config would pick for this same-dtype move.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    spec = ttnn.ShardSpec(shard_grid, [32, 96], ttnn.ShardOrientation.ROW_MAJOR)
    sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)

    mx = to_device(device, x, dtype)
    on_device = ttnn.to_memory_config(mx, sharded)
    interleaved = ttnn.assign(on_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert interleaved.dtype == dtype
    assert not interleaved.memory_config().is_sharded()
    assert torch.equal(ttnn.to_torch(interleaved), ttnn.to_torch(mx))


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp4])
@pytest.mark.parametrize("dst", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["L1", "DRAM"])
def test_copy_mx_same_memory_config(device, dtype, dst):
    # ttnn.copy into a tensor with the input's own memory config takes the same-memory-config factory rather than
    # the interleaved one above; both move MX tiles as raw bytes and must round trip bit exactly.
    torch.manual_seed(0)
    shape = (1, 1, 544, 64)  # 34 tiles
    x = torch.randn(shape)
    mx = to_device(device, x, dtype, memory_config=dst)
    dst_tensor = ttnn.from_torch(
        torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dst
    )
    ttnn.copy(mx, dst_tensor)
    assert dst_tensor.dtype == dtype
    assert torch.equal(ttnn.to_torch(mx), ttnn.to_torch(dst_tensor))


@pytest.mark.parametrize("src, dst", [(ttnn.mxfp8_e5m2, ttnn.bfloat16), (ttnn.bfloat16, ttnn.mxfp8_e5m2)])
def test_to_memory_config_mx_dtype_change_rejected(device, src, dst, expect_error):
    x = to_device(device, torch.randn(1, 1, 64, 96), src)
    with expect_error(RuntimeError, "must keep its dtype"):
        ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG, dtype=dst)


@pytest.mark.parametrize("dtype", DTYPES)
def test_untilize_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    out = ttnn.untilize(to_device(device, x, dtype))
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_to_layout_mx_to_row_major(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    out = ttnn.to_layout(to_device(device, x, dtype), ttnn.ROW_MAJOR_LAYOUT)
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_to_layout_row_major_bf16_to_mx_tile(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96).to(torch.bfloat16)
    rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, dtype=dtype)
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.dtype == dtype
    check(mx_round_trip(x.float(), dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", [ttnn.mxint8, ttnn.mxfp8_e4m3])
def test_paged_update_cache_mx_cache(device, dtype):
    torch.manual_seed(0)
    num_users, num_heads, head_dim, max_seq_len = 2, 1, 64, 128
    cache = torch.randn(num_users, num_heads, max_seq_len, head_dim)
    cachett = ttnn.from_torch(cache, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    x = torch.randn(1, num_users, num_heads, head_dim).bfloat16().float()
    x_pad = torch.nn.functional.pad(x, (0, 0, 0, 32 - num_heads), "constant", 0)
    xt = ttnn.Tensor(x_pad, ttnn.bfloat16).to(ttnn.TILE_LAYOUT)
    xt = ttnn.reshape(xt, ttnn.Shape([1, num_users, num_heads, head_dim]))
    num_cores = num_users
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, device.compute_with_storage_grid_size(), True)
    spec = ttnn.ShardSpec(
        shard_grid,
        [xt.volume() // xt.padded_shape[-1] // num_cores, xt.padded_shape[-1]],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    xt = xt.to(device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec))

    idxs = [3, 40]
    cachett = ttnn.experimental.paged_update_cache(cachett, xt, update_idxs=idxs, share_cache=False)
    assert cachett.dtype == dtype

    got = ttnn.to_torch(cachett)
    # compare the updated rows
    for i, idx in enumerate(idxs):
        check(
            mx_round_trip(x.permute(1, 2, 0, 3)[i : i + 1], dtype).reshape(1, -1),
            got[i, :, idx : idx + 1, :].reshape(1, -1),
            pcc_floor(dtype),
        )
