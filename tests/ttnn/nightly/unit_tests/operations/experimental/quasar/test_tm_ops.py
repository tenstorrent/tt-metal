# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for quasar TM ops."""

import math

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal, assert_with_ulp
from tests.ttnn.utils_for_testing import assert_reshape as _assert_reshape
from tt_py_test_utils_common.utility_functions import is_quasar

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device

_SKIP_BLOCK_FLOAT_ON_QUASAR = pytest.mark.skipif(is_quasar(), reason="Quasar has no Bfp8_b/Bfp4_b formats")

_LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]
_LAYOUT_IDS = ["TILE", "RM"]


L1_INTERLEAVED = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)


_PAD_DTYPES = [ttnn.bfloat16, ttnn.int32]
_TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.int32: torch.int32}


def _holed_grid(device):
    compute_grid = device.compute_with_storage_grid_size()
    if compute_grid.x < 7 or compute_grid.y < 8:
        pytest.skip(f"needs a 7x8 compute grid, device has {compute_grid.x}x{compute_grid.y}")
    return ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 7)),
            ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 7)),
        }
    )


def _explicit_height_shard_config(device, ncores, sh, sw, buffer_type=ttnn.BufferType.L1):
    compute_grid = device.compute_with_storage_grid_size()
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has {compute_grid.x * compute_grid.y} cores, test needs {ncores}")
    spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        (sh, sw),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, buffer_type, spec)


def _explicit_width_shard_config(device, ncores, sh, sw, buffer_type=ttnn.BufferType.L1):
    compute_grid = device.compute_with_storage_grid_size()
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has {compute_grid.x * compute_grid.y} cores, test needs {ncores}")
    spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        (sh, sw),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, buffer_type, spec)


def _explicit_block_shard_config(device, grid_h, grid_w, sh, sw, buffer_type=ttnn.BufferType.L1):
    compute_grid = device.compute_with_storage_grid_size()
    if grid_w > compute_grid.x or grid_h > compute_grid.y:
        pytest.skip(f"needs a {grid_w}x{grid_h} compute grid, device has {compute_grid.x}x{compute_grid.y}")
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_w - 1, grid_h - 1))}),
        (sh, sw),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, buffer_type, spec)


def _run_quasar_slice(shape, begins, ends, step, imc, omc, device):
    """omc=None exercises implicit output-config inheritance from the input."""
    torch.manual_seed(12345)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=imc)
    result = ttnn.experimental.quasar.slice(ttnn_in, list(begins), list(ends), list(step), memory_config=omc)

    expected_mc = omc if omc is not None else imc
    actual = result.memory_config()
    assert actual.memory_layout == expected_mc.memory_layout
    if expected_mc.is_sharded():
        assert actual.shard_spec is not None

    slices = tuple(slice(b, e, s) for b, e, s in zip(begins, ends, step))
    ref = x[slices]
    got = ttnn.to_torch(result.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert_with_ulp(expected_result=ref, actual_result=got, ulp_threshold=0)


@pytest.mark.parametrize(
    "shape, begins, ends, step, in_shard, out_shard",
    [
        pytest.param(
            (1, 1, 52, 64), (0, 0, 0, 0), (1, 1, 26, 64), (1, 1, 1, 1), (4, 13, 64), (2, 13, 64), id="A_coalesced"
        ),
        pytest.param(
            (1, 1, 32, 64), (0, 0, 0, 16), (1, 1, 32, 32), (1, 1, 1, 1), (4, 8, 64), (4, 8, 16), id="F_w_begin_aligned"
        ),
        pytest.param(
            (1, 1, 32, 52),
            (0, 0, 0, 0),
            (1, 1, 26, 52),
            (1, 1, 1, 1),
            (4, 8, 52),
            (2, 13, 52),
            id="H_w_unaligned_stride",
        ),
        # HS→L1 fallback with misaligned W-begin. HS→HS output triggers an unrelated Quasar
        # SliceRmProgramFactory bug in the misalignment+HS-output path; interleaved output still
        # exercises the misaligned-begin fallback route through the same predicate.
        pytest.param(
            (1, 1, 32, 64),
            (0, 0, 0, 1),
            (1, 1, 32, 32),
            (1, 1, 1, 1),
            (4, 8, 64),
            None,
            id="G_w_begin_misaligned_routes_to_rm_fallback",
        ),
    ],
)
def test_quasar_slice_row_major_height_sharded_nontile_aligned(shape, begins, ends, step, in_shard, out_shard, device):
    imc = _explicit_height_shard_config(device, *in_shard)
    omc = _explicit_height_shard_config(device, *out_shard) if out_shard is not None else L1_INTERLEAVED
    _run_quasar_slice(shape, begins, ends, step, imc, omc, device)


# Misaligned W-begin with an output row that is already a multiple of 2x the buffer alignment
# (32 B L1/DRAM on WH, 64 B DRAM on BH): the per-stick staging must still hold row + misalignment bytes.
@pytest.mark.parametrize(
    "shape, begins, ends",
    [
        ((1, 1, 64, 160), (0, 0, 0, 1), (1, 1, 64, 33)),
        ((1, 1, 64, 160), (0, 0, 0, 1), (1, 1, 64, 65)),
        ((1, 2, 40, 160), (0, 0, 0, 3), (1, 2, 40, 131)),
    ],
)
@pytest.mark.parametrize("mem_config", [ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED], ids=["dram", "l1"])
def test_quasar_slice_row_major_misaligned_begin_aligned_row(shape, begins, ends, mem_config, device):
    _run_quasar_slice(shape, begins, ends, (1, 1, 1, 1), mem_config, mem_config, device)


# B/W-sharded RM buffers with a shard row that isn't a multiple of the buffer alignment (12 bf16 =
# 24B). W stays tile-aligned and width-begin is 0, so only the shard-row check routes these through
# L1 interleaved; natively the TensorAccessor strides pages by the aligned page size while
# `noc_async_*_sharded` reuses that same value as the per-page payload. (Issue #63277)
def test_quasar_slice_rm_width_sharded_subaligned_shard_row_in(device):
    imc = _explicit_width_shard_config(device, 8, 64, 12)
    _run_quasar_slice((1, 1, 64, 96), (0, 0, 0, 0), (1, 1, 32, 96), (1, 1, 1, 1), imc, L1_INTERLEAVED, device)


def test_quasar_slice_rm_block_sharded_subaligned_shard_row_in(device):
    imc = _explicit_block_shard_config(device, 2, 8, 32, 12)
    _run_quasar_slice((1, 1, 64, 96), (0, 0, 0, 0), (1, 1, 32, 96), (1, 1, 1, 1), imc, L1_INTERLEAVED, device)


def test_quasar_slice_rm_width_sharded_rescaled_subaligned_shard_row(device):
    """The inherited 16-elem (32B) shard row is aligned, but rescaling it to the sliced width gives
    div_up(96, 8) = 12 elems = 24B, so the guard must see the post-rescale spec."""
    imc = _explicit_width_shard_config(device, 8, 64, 16)
    _run_quasar_slice((1, 1, 64, 128), (0, 0, 0, 0), (1, 1, 64, 96), (1, 1, 1, 1), imc, None, device)


def test_quasar_slice_rm_width_sharded_subaligned_shard_row_out(device):
    omc = _explicit_width_shard_config(device, 8, 32, 12)
    _run_quasar_slice((1, 1, 64, 96), (0, 0, 0, 0), (1, 1, 32, 96), (1, 1, 1, 1), L1_INTERLEAVED, omc, device)


def test_quasar_slice_rm_block_sharded_subaligned_shard_row_out(device):
    omc = _explicit_block_shard_config(device, 2, 8, 16, 12)
    _run_quasar_slice((1, 1, 64, 96), (0, 0, 0, 0), (1, 1, 32, 96), (1, 1, 1, 1), L1_INTERLEAVED, omc, device)


def _nd_shard_config(shard_shape, ncores):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, ncores // 8 - 1))})
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape), grid, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


# An ND-sharded input with 8-byte shard rows reaches the device op, which stages it through interleaved memory
# (#64020). The output is DRAM because quasar slice misreads ND inputs it does not stage (#64473).
def test_quasar_slice_rm_nd_sharded_subaligned_shard_row_in(device):
    imc = _nd_shard_config([1, 1, 8, 4], 16)
    _run_quasar_slice((1, 1, 64, 64), (0, 0, 0, 0), (1, 1, 32, 64), (1, 1, 1, 1), imc, ttnn.DRAM_MEMORY_CONFIG, device)


def test_quasar_slice_tile_tensor_args(device):
    shape = (1, 1, 64, 64)
    starts, ends = [0, 0, 32, 0], [1, 1, 64, 64]
    torch.manual_seed(12345)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    start_t = ttnn.from_torch(torch.tensor(starts), device=device)
    end_t = ttnn.from_torch(torch.tensor(ends), device=device)
    result = ttnn.experimental.quasar.slice(ttnn_in, start_t, end_t, slice_dim=2, num_devices=2)
    got = ttnn.to_torch(result.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert_with_ulp(expected_result=x[:, :, 32:64, :], actual_result=got, ulp_threshold=0)


# The tensor-args path hands output_tensor straight to the device op, so its layout check is the only guard.
@pytest.mark.parametrize("out_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["matching_dtype", "mismatched_dtype"])
def test_quasar_slice_tile_tensor_args_preallocated_output(device, expect_error, out_dtype):
    torch.manual_seed(0)
    x = torch.rand((1, 1, 64, 64), dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    start_t = ttnn.from_torch(torch.tensor([0, 0, 32, 0]), device=device)
    end_t = ttnn.from_torch(torch.tensor([1, 1, 64, 64]), device=device)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 64]), out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    if out_dtype != ttnn.bfloat16:
        with expect_error(RuntimeError, r"preallocated output tensor needs a layout"):
            ttnn.experimental.quasar.slice(ttnn_in, start_t, end_t, slice_dim=2, num_devices=2, output_tensor=out)
        return
    result = ttnn.experimental.quasar.slice(ttnn_in, start_t, end_t, slice_dim=2, num_devices=2, output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    got = ttnn.to_torch(out.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert_with_ulp(expected_result=x[:, :, 32:64, :], actual_result=got, ulp_threshold=0)


# A strided or non-tile-aligned-begin slice sends TILE input down the row-major path; the TILE
# preallocated output must be filled through the retilizing copy, not paged by row by an RM factory.
@pytest.mark.parametrize(
    "shape, begins, ends, step, out_mc",
    [
        ((1, 1, 64, 64), (0, 0, 1, 0), (1, 1, 33, 32), (1, 1, 1, 1), ttnn.DRAM_MEMORY_CONFIG),
        ((1, 3, 640, 640), (0, 0, 0, 0), (1, 3, 640, 640), (1, 1, 2, 2), ttnn.L1_MEMORY_CONFIG),
        ((1, 3, 640, 640), (0, 0, 16, 0), (1, 3, 592, 640), (1, 1, 1, 1), ttnn.L1_MEMORY_CONFIG),
    ],
    ids=["unaligned_begin_small", "strided", "unaligned_begin"],
)
def test_quasar_slice_tile_preallocated_output_rm_only(device, shape, begins, ends, step, out_mc):
    torch.manual_seed(12345)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ref = x[tuple(slice(b, e, s) for b, e, s in zip(begins, ends, step))]
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    out = ttnn.from_torch(
        torch.zeros(ref.shape, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=out_mc,
    )
    result = ttnn.experimental.quasar.slice(ttnn_in, list(begins), list(ends), list(step), output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    got = ttnn.to_torch(out.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert_with_ulp(expected_result=ref, actual_result=got, ulp_threshold=0)


# The unaligned begin takes the row-major fallback, which lands in the output through ttnn::copy.
@pytest.mark.parametrize(
    "begins, ends",
    [((0, 0, 32, 0), (1, 1, 64, 32)), ((0, 0, 1, 0), (1, 1, 33, 32))],
    ids=["aligned_begin", "unaligned_begin"],
)
def test_quasar_slice_preallocated_output_dtype_mismatch_fatal(device, expect_error, begins, ends):
    x = ttnn.from_torch(torch.rand((1, 1, 64, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    with expect_error(RuntimeError, r"preallocated output tensor needs dtype"):
        ttnn.experimental.quasar.slice(x, list(begins), list(ends), [1, 1, 1, 1], output_tensor=out)


# The fallback returns BFLOAT16 for a BFLOAT8_B input (untilize promotes it); a preallocated output may
# match either that result or the input.
@_SKIP_BLOCK_FLOAT_ON_QUASAR
@pytest.mark.parametrize("out_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16_out", "bf8_out"])
def test_quasar_slice_bfloat8_b_unaligned_begin_preallocated_output(device, out_dtype):
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.rand((1, 1, 64, 64), dtype=torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
    )
    begins, ends, step = [0, 0, 1, 0], [1, 1, 33, 32], [1, 1, 1, 1]
    assert ttnn.experimental.quasar.slice(x, begins, ends, step).dtype == ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32]), out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    result = ttnn.experimental.quasar.slice(x, begins, ends, step, output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    golden = ttnn.to_torch(x)[:, :, 1:33, 0:32]
    got = ttnn.to_torch(out.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert_with_ulp(expected_result=golden, actual_result=got, ulp_threshold=0)


def test_quasar_slice_tile_tensor_args_end_tensor_placement_keys_cache(device):
    # The end tensor's memory config is baked into the reader's accessor, so it has to be in the key.
    shape = (1, 1, 64, 64)
    starts, ends = [0, 0, 32, 0], [1, 1, 64, 64]
    torch.manual_seed(12345)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    start_t = ttnn.from_torch(torch.tensor(starts), device=device)
    end_dram = ttnn.from_torch(torch.tensor(ends), device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    end_l1 = ttnn.from_torch(torch.tensor(ends), device=device, memory_config=ttnn.L1_MEMORY_CONFIG)

    first = ttnn.experimental.quasar.slice(ttnn_in, start_t, end_dram, slice_dim=2, num_devices=2)
    entries_after_first = device.num_program_cache_entries()
    second = ttnn.experimental.quasar.slice(ttnn_in, start_t, end_l1, slice_dim=2, num_devices=2)
    assert device.num_program_cache_entries() == entries_after_first + 1

    for result in (first, second):
        got = ttnn.to_torch(result.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
        assert_with_ulp(expected_result=x[:, :, 32:64, :], actual_result=got, ulp_threshold=0)


# ---------------------------------------------------------------------------
# ND shard-spec reshape tests — quasar entry point
# Mirrors test_universal_input_tm_reshape.py's test_reshape_nd_* suite so that
# both ttnn.reshape and ttnn.experimental.quasar.reshape are covered.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", _LAYOUTS, ids=_LAYOUT_IDS)
@pytest.mark.parametrize(
    "nd_shard_shape, strategy_name",
    [
        ([1, 1, 32, 128], "height"),
        ([1, 1, 64, 64], "width"),
    ],
    ids=["nd_height", "nd_width"],
)
def test_quasar_reshape_nd_shard_spec_normalized_to_2d_input(device, layout, nd_shard_shape, strategy_name):
    """An input whose MemoryConfig was built from a rank-4 NdShardSpec that normalizes to a 2D
    layout must reshape to a lower-rank shape without tripping the shard-rank check, using the
    quasar reshape entry point."""
    input_shape = [1, 1, 64, 128]
    output_shape = [1, 128, 64]

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape(nd_shard_shape), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    in_memcfg = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    torch.manual_seed(0)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_output = torch_input.reshape(output_shape)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=in_memcfg)

    in_mc = tt_input.memory_config()
    expected_layout = (
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED if strategy_name == "height" else ttnn.TensorMemoryLayout.WIDTH_SHARDED
    )
    assert in_mc.memory_layout == expected_layout, f"expected {expected_layout}, got {in_mc.memory_layout}"
    assert in_mc.nd_shard_spec is not None, "input should retain the higher-rank nd_shard_spec"
    assert len(in_mc.nd_shard_spec.shard_shape) == 4, "retained nd_shard_spec should be rank 4"

    tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_output, actual, ttnn.bfloat16)


@pytest.mark.parametrize("layout", _LAYOUTS, ids=_LAYOUT_IDS)
@pytest.mark.parametrize(
    "input_shape, output_shape, nd_shard_shape, is_genuine_nd",
    [
        ([1, 1, 64, 128], [1, 1, 128, 64], [1, 1, 64, 64], False),
        ([2, 2, 64, 64], [2, 2, 32, 128], [1, 1, 64, 64], True),
        ([1, 1, 64, 128], [1, 1, 64, 128], [1, 1, 64, 64], False),
    ],
    ids=["normalizes_2d", "genuine_nd", "same_shape"],
)
def test_quasar_reshape_nd_sharded_output(device, layout, input_shape, output_shape, nd_shard_shape, is_genuine_nd):
    """Reshape with an ND-sharded output memory_config must succeed and preserve values via the
    quasar reshape entry point, covering normalizes-to-2D, genuinely-ND, and same-shape cases."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape(nd_shard_shape), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    out_memcfg = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    torch.manual_seed(0)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_output = torch_input.reshape(output_shape)

    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape, memory_config=out_memcfg)

    out_mc = tt_output.memory_config()
    assert out_mc.is_sharded()
    if is_genuine_nd:
        assert (
            out_mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
        ), f"expected ND_SHARDED, got {out_mc.memory_layout}"
        assert out_mc.nd_shard_spec is not None
        assert list(out_mc.nd_shard_spec.shard_shape) == list(out_memcfg.nd_shard_spec.shard_shape), (
            f"output nd shard shape {list(out_mc.nd_shard_spec.shard_shape)} != "
            f"requested {list(out_memcfg.nd_shard_spec.shard_shape)}"
        )
    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_output, actual, ttnn.bfloat16)


@pytest.mark.parametrize("layout", _LAYOUTS, ids=_LAYOUT_IDS)
def test_quasar_reshape_nd_sharded_input_rank_change_inherited(device, layout):
    """A genuinely ND-sharded input reshaped to a different rank with an inherited output config
    must adapt the shard shape to the new rank via the quasar reshape entry point."""
    input_shape = [2, 2, 64, 64]
    output_shape = [4, 64, 64]

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 1, 64, 64]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    in_memcfg = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    torch.manual_seed(0)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_output = torch_input.reshape(output_shape)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=in_memcfg)
    assert tt_input.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED

    tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape)

    out_mc = tt_output.memory_config()
    assert (
        out_mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    ), f"expected ND_SHARDED output, got {out_mc.memory_layout}"
    assert out_mc.nd_shard_spec is not None
    assert out_mc.nd_shard_spec.shard_shape.rank == len(output_shape)

    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_output, actual, ttnn.bfloat16)


@pytest.mark.parametrize("layout", _LAYOUTS, ids=_LAYOUT_IDS)
@pytest.mark.parametrize("explicit_output", [False, True], ids=["default_output", "explicit_output"])
def test_quasar_reshape_nd_sharded_input(device, layout, explicit_output):
    """A genuinely ND-sharded input must reshape and preserve values whether the output
    memory_config is inherited (default) or passed explicitly, via the quasar reshape entry point."""
    input_shape = [2, 2, 64, 64]
    output_shape = [2, 2, 32, 128]

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 1, 64, 64]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    in_memcfg = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    torch.manual_seed(0)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_output = torch_input.reshape(output_shape)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=in_memcfg)
    assert tt_input.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED

    if explicit_output:
        tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape, memory_config=in_memcfg)
    else:
        tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape)

    out_mc = tt_output.memory_config()
    assert (
        out_mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    ), f"expected ND_SHARDED output, got {out_mc.memory_layout}"
    assert out_mc.nd_shard_spec is not None
    if explicit_output:
        assert list(out_mc.nd_shard_spec.shard_shape) == list(in_memcfg.nd_shard_spec.shard_shape), (
            f"explicit output shard shape {list(out_mc.nd_shard_spec.shard_shape)} != "
            f"requested {list(in_memcfg.nd_shard_spec.shard_shape)}"
        )
    else:
        assert list(out_mc.nd_shard_spec.shard_shape) == [
            1,
            1,
            32,
            128,
        ], f"derived output shard shape {list(out_mc.nd_shard_spec.shard_shape)} != expected [1, 1, 32, 128]"

    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_output, actual, ttnn.bfloat16)


# Mirrors test_reshape_explicit_normalized_nd_memory_config in
# tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_reshape.py, so the
# quasar copy of the nd_shard_spec strip does not drift.
@pytest.mark.parametrize("layout", _LAYOUTS, ids=_LAYOUT_IDS)
def test_quasar_reshape_explicit_normalized_nd_memory_config(device, layout):
    """A tensor-derived config that normalized from an NdShardSpec to BLOCK_SHARDED carries both
    specs; handing it to a rank-changing reshape must not carry the higher-rank nd_shard_spec into
    the output's spec."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    # Default ROUND_ROBIN_1D: GRID_2D rejects a rank-4 shard shape, so the donor would not allocate.
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 1, 32, 32]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    donor = ttnn.from_torch(
        torch.zeros([1, 1, 64, 64], dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec),
    )
    explicit_mc = donor.memory_config()
    assert explicit_mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED, explicit_mc.memory_layout
    assert explicit_mc.shard_spec is not None, "normalized config should carry a 2D shard_spec"
    assert explicit_mc.nd_shard_spec is not None, "normalized config should retain the nd_shard_spec"
    assert len(explicit_mc.nd_shard_spec.shard_shape) == 4, "retained nd_shard_spec should be rank 4"

    input_shape = [1, 1, 64, 64]
    output_shape = [1, 2, 32, 64]

    torch.manual_seed(0)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_output = torch_input.reshape(output_shape)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape, memory_config=explicit_mc)

    out_mc = tt_output.memory_config()
    assert out_mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED, out_mc.memory_layout
    assert out_mc.nd_shard_spec is None or len(out_mc.nd_shard_spec.shard_shape) <= len(tt_output.shape)

    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_output, actual, ttnn.bfloat16)


@pytest.mark.parametrize("layout", _LAYOUTS, ids=_LAYOUT_IDS)
def test_quasar_reshape_same_shape_functionally_identical_config_is_noop(device, layout):
    """A same-shape reshape asked for the input's own distribution, expressed as a plain 2D config
    rather than the input's normalized-from-ND one, must stay a no-op."""
    shape = [1, 1, 64, 128]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 1, 32, 128]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )

    torch.manual_seed(0)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec),
    )

    in_mc = tt_input.memory_config()
    assert in_mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED, in_mc.memory_layout
    assert in_mc.nd_shard_spec is not None, "normalized config should retain the nd_shard_spec"

    equivalent_mc = ttnn.MemoryConfig(in_mc.memory_layout, ttnn.BufferType.L1, in_mc.shard_spec)
    tt_output = ttnn.experimental.quasar.reshape(tt_input, shape, memory_config=equivalent_mc)

    assert (
        tt_output.buffer_address() == tt_input.buffer_address()
    ), "a functionally identical config must not allocate a new buffer"

    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_input.reshape(shape), actual, ttnn.bfloat16)


# Mirrors test_reshape_nd_input_logical_only_update_is_view /
# test_reshape_nd_input_last_dim_change_is_not_a_view in
# tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_reshape.py.
# The quasar copy carries the identical zero-copy gate, so it needs the same coverage.
def test_quasar_reshape_nd_input_logical_only_update_is_view(device):
    """A genuinely ND-sharded input reshaped to a different logical shape with the same padded shape
    stays a metadata-only view (same buffer), and returns the cropped values."""
    padded_shape = [2, 2, 64, 64]
    logical_shape = [2, 2, 60, 64]

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 1, 64, 64]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )

    torch.manual_seed(0)
    torch_input = torch.randn(padded_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec),
    )
    in_mc = tt_input.memory_config()
    assert (
        in_mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    ), f"input should stay ND_SHARDED, got {in_mc.memory_layout}"
    assert in_mc.shard_spec is None, "a genuinely ND config should have no 2D shard_spec"

    tt_output = ttnn.experimental.quasar.reshape(tt_input, logical_shape, padded_shape)

    assert list(tt_output.shape) == logical_shape, f"got {list(tt_output.shape)}"
    assert (
        tt_output.buffer_address() == tt_input.buffer_address()
    ), "a logical-only update on an ND tensor must stay a view, not round-trip through DRAM"

    expected = torch_input[:, :, : logical_shape[-2], :]
    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(expected, actual, ttnn.bfloat16)


def test_quasar_reshape_nd_input_last_dim_change_is_not_a_view(device):
    """Same padded shape but a changed logical last dim must go through the staging path and obey
    torch-reshape semantics, not return the input's bytes in place."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})  # 1 core
    # Shard must be tile-aligned for TILE layout; [1, 32, 32] over [2, 62, 32] gives 4 shards on
    # 1 core, so normalization is rejected and the config stays genuinely ND_SHARDED.
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 32, 32]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )

    torch.manual_seed(0)
    # [2, 62, 32] and [2, 64, 31] both pad to [2, 64, 32] and have volume 3968, so the padded shape
    # and volume match while the last dim changes 32 -> 31.
    torch_input = torch.randn([2, 62, 32], dtype=torch.bfloat16)
    torch_output = torch_input.reshape([2, 64, 31])

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec),
    )
    assert tt_input.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED

    tt_output = ttnn.experimental.quasar.reshape(tt_input, [2, 64, 31], [2, 64, 32])

    assert list(tt_output.shape) == [2, 64, 31], f"got {list(tt_output.shape)}"
    actual = ttnn.to_torch(tt_output).to(torch.bfloat16)
    _assert_reshape(torch_output, actual, ttnn.bfloat16)


@_SKIP_BLOCK_FLOAT_ON_QUASAR
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bf8_b", "bf4_b"])
@pytest.mark.parametrize("sharded_output", [False, True], ids=["interleaved", "height_sharded"])
def test_quasar_reshape_block_float_tile(device, dtype, sharded_output):
    input_shape, output_shape = (1, 1, 64, 64), (1, 1, 32, 128)
    tt_input = ttnn.from_torch(
        torch.rand(input_shape, dtype=torch.bfloat16), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    # 16-element shared-exponent groups stay intact for this reshape, so the re-quantization is exact.
    expected = ttnn.to_torch(tt_input).reshape(output_shape)
    memory_config = (
        ttnn.create_sharded_memory_config(
            output_shape, core_grid=ttnn.CoreGrid(x=1, y=1), strategy=ttnn.ShardStrategy.HEIGHT
        )
        if sharded_output
        else ttnn.DRAM_MEMORY_CONFIG
    )
    tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape, memory_config=memory_config)
    assert tt_output.dtype == dtype
    assert torch.equal(ttnn.to_torch(tt_output), expected)


def _sharded_mc(layout, buffer_type, end_x, end_y, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(end_x, end_y))})
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR))


@pytest.mark.parametrize(
    "shape, in_mc, out_mc",
    [
        # L1 width-sharded -> DRAM height-sharded (ND copy-local, local = input): tiles copy page-to-page.
        (
            (1, 1, 64, 128),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 1, 0, (64, 64)),
            _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, 1, 0, (32, 128)),
        ),
        # DRAM width-sharded -> L1 width-sharded: must not take the L1-only legacy generic reader.
        (
            (1, 1, 64, 256),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, 1, 0, (64, 128)),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 3, 0, (64, 64)),
        ),
        # DRAM height-sharded -> L1 width-sharded.
        (
            (1, 1, 64, 128),
            _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, 1, 0, (32, 128)),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 1, 0, (64, 64)),
        ),
    ],
    ids=["l1_width_to_dram_height", "dram_width_to_l1_width", "dram_height_to_l1_width"],
)
def test_quasar_reshard_tile_dram_involved(device, shape, in_mc, out_mc):
    torch_input = torch.rand(shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc
    )
    tt_output = ttnn.experimental.quasar.reshard(tt_input, out_mc)
    assert tt_output.memory_config() == out_mc
    assert torch.equal(ttnn.to_torch(tt_output), torch_input)


def test_quasar_reshard_dram_block_sharded_rejected(device, expect_error):
    shape = (1, 1, 64, 64)
    in_mc = _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 1, 0, (32, 64))
    out_mc = _sharded_mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.DRAM, 1, 0, (64, 32))
    tt_input = ttnn.from_torch(
        torch.rand(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in_mc,
    )
    with expect_error(RuntimeError, "DRAM block sharding"):
        ttnn.experimental.quasar.reshard(tt_input, out_mc)


@pytest.mark.parametrize(
    "shape, in_mc, out_mc",
    [
        # Padded row-major width shards need the L1-only generic factory, so DRAM input must be rejected.
        (
            (1, 1, 64, 96),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, 1, 0, (64, 64)),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 2, 0, (64, 32)),
        ),
        # ND copy-local copies page N to page N, which is wrong for unequal row-major page widths.
        (
            (1, 1, 64, 128),
            _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, 1, 0, (32, 128)),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 1, 0, (64, 64)),
        ),
    ],
    ids=["padded_dram_width_to_l1_width", "dram_height_to_l1_width"],
)
def test_quasar_reshard_row_major_dram_unequal_pages_rejected(device, expect_error, shape, in_mc, out_mc):
    tt_input = ttnn.from_torch(
        torch.rand(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=in_mc,
    )
    with expect_error(RuntimeError, "pages must match|same page size"):
        ttnn.experimental.quasar.reshard(tt_input, out_mc)


@pytest.mark.parametrize(
    "shape, in_mc, out_mc",
    [
        (
            (1, 1, 64, 128),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, 1, 0, (64, 64)),
            _sharded_mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 3, 0, (64, 32)),
        ),
        (
            (1, 1, 64, 128),
            _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, 1, 0, (32, 128)),
            _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 3, 0, (16, 128)),
        ),
    ],
    ids=["dram_width_to_l1_width", "dram_height_to_l1_height"],
)
def test_quasar_reshard_row_major_dram_to_l1(device, shape, in_mc, out_mc):
    torch_input = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_mc
    )
    tt_output = ttnn.experimental.quasar.reshard(tt_input, out_mc)
    assert torch.equal(ttnn.to_torch(tt_output), torch_input)


@pytest.mark.parametrize("input_sharded", [False, True], ids=["from_interleaved", "from_sharded"])
def test_quasar_to_memory_config_dram_block_sharded_rejected(device, expect_error, input_sharded):
    shape = (1, 1, 64, 64)
    in_mc = (
        _sharded_mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 1, 0, (32, 64))
        if input_sharded
        else ttnn.DRAM_MEMORY_CONFIG
    )
    out_mc = _sharded_mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.DRAM, 1, 0, (64, 32))
    tt_input = ttnn.from_torch(
        torch.rand(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in_mc,
    )
    with expect_error(RuntimeError, "DRAM block sharding"):
        ttnn.experimental.quasar.to_memory_config(tt_input, out_mc)


_qsr_prim_fold = ttnn._ttnn.operations.experimental.quasar._prim_fold
_qsr_is_tile_native_fold_supported = ttnn._ttnn.operations.experimental.quasar._is_tile_native_fold_supported


def test_quasar_fold_tile_zero_stride_fatal(device, expect_error):
    # quasar validate_fold does % (W * stride_h) / % stride_h; zero stride SIGFPEs without the guard.
    shape = (1, 32, 32, 32)
    t = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
    )
    for sh, sw in [(2, 0), (0, 2), (0, 0)]:
        assert not _qsr_is_tile_native_fold_supported(t, sh, sw), f"predicate must reject stride ({sh},{sw})"
        with expect_error(RuntimeError, r"stride_[hw] .* must be > 0"):
            _qsr_prim_fold(t, sh, sw)


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32, ttnn.uint8])
def test_quasar_fold_rejects_unsupported_row_major_dtype(device, dtype, expect_error):
    # Row-major fold copies raw bytes into an output declared as BFLOAT16 for these dtypes.
    t = ttnn.from_torch(
        torch.zeros((1, 16, 16, 32), dtype=torch.int32), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, r"row-major output dtype \(.*\) must match the input dtype"):
        _qsr_prim_fold(t, 2, 2)


@pytest.mark.parametrize(
    "layout, c, stride",
    [
        (ttnn.ROW_MAJOR_LAYOUT, 8, (2, 2)),
        (ttnn.ROW_MAJOR_LAYOUT, 24, (1, 2)),
        (ttnn.ROW_MAJOR_LAYOUT, 32, (2, 2)),
        (ttnn.TILE_LAYOUT, 32, (2, 2)),
    ],
    ids=["RM_C8", "RM_C24_s1x2", "RM_C32", "TILE_C32"],
)
def test_quasar_fold_dram_matches_torch(device, layout, c, stride):
    # A TILE input, and a row-major row that is not DRAM-aligned (C = 8, 24), each use a writer-only L1 scratch.
    # RM_C24_s1x2 packs a 96 B patch, which ends partway through a 64 B cache line.
    sh, sw = stride
    h, w = 8, 64
    x = torch.randn(1, h, w, c).bfloat16()
    expected = (
        x.reshape(1, h // sh, sh, w // sw, sw, c).permute(0, 1, 3, 2, 4, 5).reshape(1, h // sh, w // sw, sh * sw * c)
    )
    t = ttnn.from_torch(x, layout=layout, device=device)
    out = ttnn.to_torch(ttnn.experimental.quasar.fold(t, sh, sw))
    assert torch.equal(out, expected)


def test_quasar_to_layout_host_tensor_same_layout_with_memory_config():
    # Host tensors have no memory config; a requested one must not be compared against it.
    x = torch.rand(1, 1, 4, 8, dtype=torch.bfloat16)
    host = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT)
    result = ttnn.experimental.quasar.to_layout(host, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert result.storage_type() == ttnn.StorageType.HOST
    assert torch.equal(ttnn.to_torch(result), x)


@pytest.mark.parametrize("pad_value", [3.0, -1.5, 8.0])
def test_quasar_pad_rm_sharded_width_only_bfloat16_value(device, pad_value):
    input_shape, pad_to_shape = (1, 1, 12, 8), (1, 1, 12, 64)
    core_grid = ttnn.CoreGrid(x=2, y=6)
    if device.core_grid.x < core_grid.x or device.core_grid.y < core_grid.y:
        pytest.skip("core grid for this test is not compatible with the device")

    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    mem_config = ttnn.create_sharded_memory_config(input_shape, core_grid=core_grid, strategy=ttnn.ShardStrategy.HEIGHT)
    tt_input = ttnn.interleaved_to_sharded(
        ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        mem_config,
        keep_l1_aligned=True,
    )
    tt_output = ttnn.to_torch(
        ttnn.to_memory_config(
            ttnn.experimental.quasar.pad(tt_input, pad_to_shape, (0, 0, 0, 0), pad_value), ttnn.L1_MEMORY_CONFIG
        )
    )

    expected = torch.nn.functional.pad(torch_input_tensor, (0, pad_to_shape[-1] - input_shape[-1]), value=pad_value)
    assert torch.equal(tt_output, expected)


@pytest.mark.skipif(is_quasar(), reason="Quasar has no UInt16 DFB format")
@pytest.mark.parametrize("pad_value", [7, 1000])
def test_quasar_pad_rm_sharded_width_only_uint16_value(device, pad_value):
    input_shape, pad_to_shape = (1, 1, 12, 8), (1, 1, 12, 64)
    core_grid = ttnn.CoreGrid(x=2, y=6)
    if device.core_grid.x < core_grid.x or device.core_grid.y < core_grid.y:
        pytest.skip("core grid for this test is not compatible with the device")

    torch_input_tensor = torch.randint(0, 100, input_shape, dtype=torch.int32)
    mem_config = ttnn.create_sharded_memory_config(input_shape, core_grid=core_grid, strategy=ttnn.ShardStrategy.HEIGHT)
    tt_input = ttnn.interleaved_to_sharded(
        ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        mem_config,
        keep_l1_aligned=True,
    )
    tt_output = ttnn.to_torch(
        ttnn.to_memory_config(
            ttnn.experimental.quasar.pad(tt_input, pad_to_shape, (0, 0, 0, 0), pad_value), ttnn.L1_MEMORY_CONFIG
        )
    ).to(torch.int32)

    expected = torch.nn.functional.pad(torch_input_tensor, (0, pad_to_shape[-1] - input_shape[-1]), value=pad_value)
    assert torch.equal(tt_output, expected)


@pytest.mark.parametrize(
    "memory_layout, grid_end, in_shard, out_shard",
    [
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (1, 0), (64, 32), (64, 64)),
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (1, 1), (32, 32), (32, 64)),
    ],
)
def test_quasar_pad_rm_width_or_block_sharded_width_pad_keeps_layout(
    device, memory_layout, grid_end, in_shard, out_shard
):
    input_shape, pad_to_shape, value = (1, 1, 64, 64), (1, 1, 64, 128), 2.0
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})

    def sharded(shard_shape):
        shard_spec = ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)

    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=sharded(in_shard),
    )
    out_mc = sharded(out_shard)
    tt_output = ttnn.experimental.quasar.pad(tt_input, pad_to_shape, (0, 0, 0, 0), value, memory_config=out_mc)
    assert tt_output.memory_config() == out_mc

    expected = torch.nn.functional.pad(torch_input_tensor, (0, pad_to_shape[-1] - input_shape[-1]), value=value)
    assert torch.equal(ttnn.to_torch(tt_output), expected)


@pytest.mark.parametrize(
    "input_shape, pad_to_shape", [((1, 1, 128, 96), (1, 1, 128, 128)), ((1, 1, 30, 64), (1, 2, 32, 96))]
)
@pytest.mark.parametrize("value", [1.0, -3.5])
def test_quasar_pad_rm_interleaved_nonzero_value(device, input_shape, pad_to_shape, value):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_output = ttnn.experimental.quasar.pad(tt_input, pad_to_shape, (0, 0, 0, 0), value)

    torch_padding = []
    for in_dim, out_dim in zip(reversed(input_shape), reversed(pad_to_shape)):
        torch_padding += [0, out_dim - in_dim]
    expected = torch.nn.functional.pad(torch_input_tensor, torch_padding, value=value)
    assert torch.equal(ttnn.to_torch(tt_output), expected)


@_SKIP_BLOCK_FLOAT_ON_QUASAR
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("shape, padding", [([2, 8], [0, 8]), ([30, 60], [3, 40])])
def test_quasar_pad_tile_block_float_nonzero_fill(dtype, shape, padding, device):
    # A width that is not a multiple of 16 shares the last block-float block with the pad value; the pad must keep it.
    torch_input_tensor = torch.ones(shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    output = ttnn.experimental.quasar.pad(tt_input, [(0, p) for p in padding], 5.0)
    expected = torch.nn.functional.pad(torch_input_tensor, [0, padding[1], 0, padding[0]], value=5.0)
    assert output.dtype == dtype
    assert torch.equal(ttnn.to_torch(output), expected)


def test_quasar_pad_tile_rank1(device):
    torch_input_tensor = torch.rand(40, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.to_torch(ttnn.experimental.quasar.pad(tt_input, [(0, 24)], 2.0))
    assert torch.equal(tt_output, torch.nn.functional.pad(torch_input_tensor, (0, 24), value=2.0))


# A TILE pad takes the multicore tile factory, or the single-core one without use_multicore. Its writer fills a
# pad-value tile and copies it into every padded tile.
@pytest.mark.parametrize("use_multicore", [True, False], ids=["multicore", "single_core"])
@pytest.mark.parametrize("dtype", _PAD_DTYPES, ids=["bfloat16", "int32"])
def test_quasar_pad_tile_each_factory(device, use_multicore, dtype):
    torch.manual_seed(0)
    torch_input = torch.randint(-100, 100, (1, 2, 32, 64), dtype=torch.int32).to(_TORCH_DTYPE[dtype])
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    tt_output = ttnn.experimental.quasar.pad(
        tt_input, padding=((0, 0), (0, 1), (0, 32), (0, 64)), value=2.0, use_multicore=use_multicore
    )

    expected = torch.nn.functional.pad(torch_input, (0, 64, 0, 32, 0, 1), value=2.0)
    assert_equal(expected, ttnn.to_torch(tt_output))


@pytest.mark.parametrize("shard_orient", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_quasar_pad_rm_sharded_height_value(device, shard_orient):
    # Pads C and H with a nonzero value, which takes the reader that loops back its own pad-value stores.
    n, c, h, w = 1, 2, 32, 32
    padding, torch_padding, value = ((1, 1), (2, 30), (0, 0)), (0, 0, 2, 30, 1, 1), 8.0
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    expected = torch.nn.functional.pad(torch_input_tensor, torch_padding, mode="constant", value=value)

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})

    def height_sharded(rows):
        shard_spec = ttnn.ShardSpec(grid, (rows // grid.num_cores(), w), shard_orient)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    tt_input = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=height_sharded(n * c * h),
    )
    tt_output = ttnn.experimental.quasar.pad(
        tt_input, padding=padding, value=value, memory_config=height_sharded(expected.numel() // w)
    )
    assert torch.equal(ttnn.to_torch(tt_output), expected)


# A HEIGHT_SHARDED row-major input padded only in width takes the width-only sharded factory, here on cores (0, 0)
# and (1, 0). Its writer fills each output row with the pad value; its reader copies the input row in after the front
# padding.
@pytest.mark.parametrize("w_padding", [(0, 32), (16, 16)], ids=["back_padding", "front_padding"])
@pytest.mark.parametrize("dtype", _PAD_DTYPES, ids=["bfloat16", "int32"])
def test_quasar_pad_rm_sharded_width_only_two_cores(device, w_padding, dtype):
    torch.manual_seed(0)
    torch_input = torch.randint(-100, 100, (1, 1, 64, 16), dtype=torch.int32).to(_TORCH_DTYPE[dtype])
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, (32, 16), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )

    tt_output = ttnn.experimental.quasar.pad(tt_input, padding=((0, 0), (0, 0), (0, 0), w_padding), value=3.0)

    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert torch.equal(ttnn.to_torch(tt_output), torch.nn.functional.pad(torch_input, w_padding, value=3.0))


@pytest.mark.parametrize("pad_w", [0, 32], ids=["height_only", "height_and_width"])
# FLOAT32 pads with 0 here, as in the mainline test.
@pytest.mark.parametrize("dtype, value", [(ttnn.bfloat16, 3.0), (ttnn.float32, 0.0)], ids=["bfloat16", "float32"])
def test_quasar_pad_rm_l1_height_sharded_to_dram_height_sharded(device, pad_w, dtype, value):
    # A row-major L1 HEIGHT_SHARDED input padded into a DRAM HEIGHT_SHARDED output takes the interleaved
    # factories: the sharded ones place dataflow buffers on the output buffer, which must be in L1.
    torch.manual_seed(0)
    torch_input_tensor = torch.rand((1, 1, 64, 64), dtype=torch.float32).to(
        torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    )
    expected = torch.nn.functional.pad(torch_input_tensor, (0, pad_w, 0, 64), mode="constant", value=value)
    output_width = 64 + pad_w

    compute_grid = device.compute_with_storage_grid_size()
    num_cores_x, num_cores_y = min(8, compute_grid.x), min(8, compute_grid.y)
    l1_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))}
    )
    input_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(l1_grid, (-(-64 // (num_cores_x * num_cores_y)), 64), ttnn.ShardOrientation.ROW_MAJOR),
    )
    dram_grid = device.dram_grid_size()
    dram_banks = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid.x - 1, dram_grid.y - 1))}
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            dram_banks, (-(-128 // (dram_grid.x * dram_grid.y)), output_width), ttnn.ShardOrientation.ROW_MAJOR
        ),
    )

    tt_input = ttnn.from_torch(
        torch_input_tensor, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_mem_config
    )
    tt_output = ttnn.experimental.quasar.pad(
        tt_input, padding=((0, 0), (0, 0), (0, 64), (0, pad_w)), value=value, memory_config=output_mem_config
    )

    assert tt_output.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert torch.equal(ttnn.to_torch(tt_output), expected)


# Interleaved row-major pads take the default row-major factory. Its reader builds each output row from a pad-value
# row; with front padding, or a padded row whose size isn't a multiple of the DRAM alignment, it stages each input
# row first. The last case's padded row is 48 B in bfloat16, not a multiple of the DRAM alignment on any arch (32 B on
# Wormhole, 64 B on Blackhole and Quasar).
@pytest.mark.parametrize(
    "shape, padding",
    [
        ((1, 2, 30, 64), ((0, 0), (0, 1), (0, 2), (0, 32))),
        ((1, 2, 30, 64), ((0, 0), (0, 0), (1, 1), (32, 32))),
        ((1, 2, 30, 16), ((0, 0), (0, 0), (0, 2), (0, 8))),
    ],
    ids=["back_padding", "front_padding", "unaligned_row"],
)
@pytest.mark.parametrize("dtype", _PAD_DTYPES, ids=["bfloat16", "int32"])
def test_quasar_pad_rm_interleaved_default_factory(device, shape, padding, dtype):
    torch.manual_seed(0)
    torch_input = torch.randint(-100, 100, shape, dtype=torch.int32).to(_TORCH_DTYPE[dtype])
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    tt_output = ttnn.experimental.quasar.pad(tt_input, padding=padding, value=3.0)

    torch_padding = [size for before_after in reversed(padding) for size in before_after]
    assert torch.equal(ttnn.to_torch(tt_output), torch.nn.functional.pad(torch_input, torch_padding, value=3.0))


def test_quasar_tilize_l1_output_reserved_in_budget(device):
    tile_dim, tile_bytes = 32, 2048  # bfloat16 in and out
    info = ttnn._ttnn.reports.get_device_info(device)
    free_l1, num_banks = info.cb_limit, info.l1_num_banks

    # Full-row DFBs (~0.8 of free L1) fit alone; with the L1 output (~0.3) they overflow.
    # The reservation must therefore route to the SingleCore fallback.
    Wt = (4 * free_l1 // 5) // (2 * tile_bytes)
    dfb = 2 * Wt * tile_bytes
    Ht = -(-(3 * free_l1 // 10) * num_banks // (Wt * tile_bytes))
    output = -(-Ht * Wt // num_banks) * tile_bytes

    # SingleCore's DFB size ignores the output, so check it still fits next to it.
    max_tiles = (info.worker_l1_size // 2 - info.address_at_first_l1_cb_buffer) // (2 * tile_bytes)
    tiles_per_block = next(n for n in range(min(Wt, max_tiles), 0, -1) if Wt % n == 0)
    single_core_dfb = 2 * tiles_per_block * tile_bytes

    if not (dfb < free_l1 < dfb + output and single_core_dfb + output < free_l1):
        pytest.skip(f"No shape separates the routes on this device (free_l1={free_l1}, banks={num_banks})")

    shape = (1, 1, Ht * tile_dim, Wt * tile_dim)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device)
    result = ttnn.experimental.quasar.tilize(ttnn_in, memory_config=ttnn.L1_MEMORY_CONFIG)
    got = ttnn.to_torch(result.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert_with_ulp(expected_result=x, actual_result=got, ulp_threshold=0)


# On Quasar a tilize needs a 32-bit Dest for a FLOAT32 output, since its packer can't write a 16-bit Dest into a Float32
# tile (#68925), and for an INT32 input, which it unpacks only into Dest.
_QUASAR_32_BIT_DEST_DTYPES = {
    "bfloat16_to_float32": (ttnn.bfloat16, ttnn.float32),
    "int32": (ttnn.int32, ttnn.int32),
}
_TORCH_32_BIT_DEST_OUTPUT = {ttnn.float32: torch.float32, ttnn.int32: torch.int32}


def _quasar_32_bit_dest_input(shape, input_dtype):
    torch.manual_seed(0)
    if input_dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.bfloat16)


# One case per factory the Quasar tilize selects: (shape, use_multicore, shard layout, shard shape). The sharded cases
# shard the input and the output in L1 on cores (0, 0) and (1, 0); a WIDTH_SHARDED one takes the width-sharded factory
# only with one tile row per shard.
_QUASAR_TILIZE_FACTORY_CASES = {
    "default": ((2, 3, 64, 96), True, None, None),
    "single_core": ((2, 3, 64, 96), False, None, None),
    "height_sharded": ((1, 1, 128, 64), True, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 64)),
    "width_sharded": ((1, 1, 32, 128), True, ttnn.TensorMemoryLayout.WIDTH_SHARDED, (32, 64)),
}


@pytest.mark.parametrize("dtypes", list(_QUASAR_32_BIT_DEST_DTYPES))
@pytest.mark.parametrize("case", list(_QUASAR_TILIZE_FACTORY_CASES))
def test_quasar_tilize_32_bit_dest_each_factory(device, case, dtypes):
    """A tilize that needs a 32-bit Dest on Quasar, through each factory."""
    shape, use_multicore, shard_layout, shard_shape = _QUASAR_TILIZE_FACTORY_CASES[case]
    input_dtype, output_dtype = _QUASAR_32_BIT_DEST_DTYPES[dtypes]
    memory_config = ttnn.DRAM_MEMORY_CONFIG
    if shard_layout is not None:
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
        memory_config = ttnn.MemoryConfig(
            shard_layout, ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        )
    torch_input = _quasar_32_bit_dest_input(shape, input_dtype)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )

    output = ttnn.experimental.quasar.tilize(
        input_tensor, memory_config=memory_config, dtype=output_dtype, use_multicore=use_multicore
    )

    assert output.dtype == output_dtype
    assert output.layout == ttnn.TILE_LAYOUT
    assert torch.equal(ttnn.to_torch(output), torch_input.to(_TORCH_32_BIT_DEST_OUTPUT[output_dtype]))


# One case per factory the Quasar tilize_with_val_padding selects: (input shape, output padded shape, use_multicore).
_QUASAR_TILIZE_WITH_VAL_PADDING_FACTORY_CASES = {
    "default": ((2, 3, 50, 70), (2, 3, 64, 96), True),
    "single_core": ((2, 3, 50, 70), (2, 3, 64, 96), False),
}


@pytest.mark.parametrize("dtypes", list(_QUASAR_32_BIT_DEST_DTYPES))
@pytest.mark.parametrize("case", list(_QUASAR_TILIZE_WITH_VAL_PADDING_FACTORY_CASES))
def test_quasar_tilize_with_val_padding_32_bit_dest_each_factory(device, case, dtypes):
    """A tilize_with_val_padding that needs a 32-bit Dest on Quasar, through each factory, with pad_value in the
    padding."""
    input_shape, padded_shape, use_multicore = _QUASAR_TILIZE_WITH_VAL_PADDING_FACTORY_CASES[case]
    input_dtype, output_dtype = _QUASAR_32_BIT_DEST_DTYPES[dtypes]
    torch_input = _quasar_32_bit_dest_input(input_shape, input_dtype)
    input_tensor = ttnn.from_torch(torch_input, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    pad_value = 7.0

    output = ttnn.experimental.quasar.tilize_with_val_padding(
        input_tensor, padded_shape, pad_value, dtype=output_dtype, use_multicore=use_multicore
    )

    assert output.dtype == output_dtype
    assert output.layout == ttnn.TILE_LAYOUT
    torch_output_dtype = _TORCH_32_BIT_DEST_OUTPUT[output_dtype]
    expected = torch.full(padded_shape, pad_value, dtype=torch_output_dtype)
    expected[tuple(slice(0, size) for size in input_shape)] = torch_input.to(torch_output_dtype)
    assert torch.equal(ttnn.from_device(output).to_torch_with_padded_shape(), expected)


# FP8_E4M3 has 1-byte elements, so a row of 63 elements is 63 bytes and the width padding starts at an odd address.
# That is the case where a fill that does not clamp short, unaligned ranges writes outside the padding (#70486).
# The block-interleaved reader that fill belongs to is not selected today (see the factory notes in the op), so this
# runs through the Default factory; it will cover the block reader once that factory is selected again.
@pytest.mark.skipif(not is_quasar(), reason="Quasar-only test: it uses the Quasar tilize_with_val_padding op")
def test_quasar_tilize_with_val_padding_fp8_unaligned_row_width(device):
    input_shape = [1, 1, 32, 63]
    padded_shape = [1, 1, 32, 64]
    pad_value = 2.0  # exactly representable in FP8_E4M3 (0x40), and nonzero so a missing fill is caught

    torch.manual_seed(0)
    torch_input = (torch.rand(input_shape) * 2 - 1).to(torch.float32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    tiled = ttnn.experimental.quasar.tilize_with_val_padding(input_tensor, padded_shape, pad_value, use_multicore=True)
    output = ttnn.to_torch(ttnn.untilize(tiled)).float()

    # The device-quantized FP8 values are the golden for the real data; the padding column must be exactly pad_value.
    golden = ttnn.to_torch(ttnn.to_dtype(input_tensor.cpu(), ttnn.float32)).float()
    assert torch.equal(output[..., :63], golden)
    assert torch.all(output[..., 63:] == pad_value), output[..., 63:].unique()


@pytest.mark.parametrize("dtype", _PAD_DTYPES, ids=["bf16", "int32"])
@pytest.mark.parametrize("shard_orient", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_quasar_pad_rm_sharded_height_only_non_contiguous_grid(device, shard_orient, dtype):
    """[1, 8, 8, 128] -> [1, 8, 32, 128] on a 40-core grid with column 4 missing. Deriving cores from the
    bounding box addressed the hole core (4, 0), where no kernel runs."""
    torch.manual_seed(0)
    shard_grid = _holed_grid(device)
    n, c, h, w, shard_h = 1, 8, 8, 128, 32
    x = torch.randint(-100, 100, (n, c, h, w), dtype=torch.int32).to(_TORCH_DTYPE[dtype])
    ref = torch.nn.functional.pad(x, (0, 0, 0, shard_h - h), value=0)

    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (shard_h, w), shard_orient),
    )
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    out = ttnn.experimental.quasar.pad(tt_in, padding=((0, 0), (0, shard_h - h), (0, 0)), value=0, memory_config=mc)
    got = ttnn.to_torch(ttnn.from_device(out))
    assert got.shape == ref.shape
    assert torch.equal(ref, got)


@pytest.mark.parametrize("dtype", _PAD_DTYPES, ids=["bf16", "int32"])
@pytest.mark.parametrize(
    "in_orient, out_orient",
    [
        (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.ROW_MAJOR),
        (ttnn.ShardOrientation.COL_MAJOR, ttnn.ShardOrientation.COL_MAJOR),
        (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR),
        (ttnn.ShardOrientation.COL_MAJOR, ttnn.ShardOrientation.ROW_MAJOR),
    ],
    ids=["row_row", "col_col", "in_row_out_col", "in_col_out_row"],
)
def test_quasar_pad_rm_sharded_height_only_non_contiguous_grid_straddles_hole(device, in_orient, out_orient, dtype):
    torch.manual_seed(0)
    shard_grid = _holed_grid(device)
    n, c, h, w = 1, 1, 1280, 128
    in_shard_h, out_shard_h = 32, 40
    h_padded = out_shard_h * 40
    x = torch.randint(-100, 100, (n, c, h, w), dtype=torch.int32).to(_TORCH_DTYPE[dtype])
    ref = torch.nn.functional.pad(x, (0, 0, 0, h_padded - h), value=0)

    in_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (in_shard_h, w), in_orient),
    )
    out_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (out_shard_h, w), out_orient),
    )
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.pad(
        tt_in, padding=((0, 0), (0, h_padded - h), (0, 0)), value=0, memory_config=out_mc
    )
    got = ttnn.to_torch(ttnn.from_device(out))
    assert got.shape == ref.shape
    bad = torch.nonzero(~torch.all(ref[0, 0] == got[0, 0], dim=-1)).flatten()
    assert bad.numel() == 0, f"rows differ: {bad[:16].tolist()} (of {bad.numel()})"


@pytest.mark.parametrize(
    "memory_layout, layout, shape, shard_shape, grid, orientation",
    [
        # [1,1,64,90] bf16 RM: 2x3 shards of (32,32) on a 6x2 grid -> 3 padding-only columns.
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.ROW_MAJOR_LAYOUT,
            [1, 1, 64, 90],
            (32, 32),
            (6, 2),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        # Same data on a column-major grid with spare rows.
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.ROW_MAJOR_LAYOUT,
            [1, 1, 64, 90],
            (32, 32),
            (2, 6),
            ttnn.ShardOrientation.COL_MAJOR,
        ),
        # Tile layout, 2x3 tile-shards on an oversized grid.
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.TILE_LAYOUT,
            [1, 1, 64, 96],
            (32, 32),
            (6, 2),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        # Exactly provisioned grid: no spare cores, the normal path must be unchanged.
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.ROW_MAJOR_LAYOUT,
            [1, 1, 64, 96],
            (32, 32),
            (3, 2),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        # HEIGHT_SHARDED RM: 3 data shards (32,32,16 rows, partial last) on a 4-core grid -> 1 spare core.
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.ROW_MAJOR_LAYOUT,
            [1, 1, 80, 64],
            (32, 64),
            (4, 1),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        # WIDTH_SHARDED RM: 3 data shards (64,64,32 bytes-wide partial last) on a 4-core grid -> 1 spare core.
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.ROW_MAJOR_LAYOUT,
            [1, 1, 64, 80],
            (64, 32),
            (4, 1),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        # HEIGHT_SHARDED TILE with a partial last shard on an oversized grid.
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.TILE_LAYOUT,
            [1, 1, 96, 64],
            (64, 64),
            (4, 1),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        # WIDTH_SHARDED TILE with a partial last shard on an oversized grid.
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.TILE_LAYOUT,
            [1, 1, 64, 96],
            (64, 64),
            (4, 1),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    ],
    ids=[
        "block_rm_spare_columns",
        "block_rm_col_major_spare_rows",
        "block_tile_spare_columns",
        "block_rm_exact_grid",
        "height_rm_partial_last",
        "width_rm_partial_last",
        "height_tile_partial_last",
        "width_tile_partial_last",
    ],
)
def test_quasar_s2i_oversized_grid(device, memory_layout, layout, shape, shard_shape, grid, orientation):
    compute_grid = device.compute_with_storage_grid_size()
    if grid[0] > compute_grid.x or grid[1] > compute_grid.y:
        pytest.skip(f"Device grid {compute_grid.x}x{compute_grid.y} too small for {grid}")

    torch.manual_seed(0)
    torch_input = torch.rand(shape, dtype=torch.bfloat16)

    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))})
    shard_spec = ttnn.ShardSpec(core_grid, shard_shape, orientation)
    in_mem_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)
    input_tensor = ttnn.from_torch(torch_input, device=device, layout=layout, memory_config=in_mem_config)

    # The output inherits the input's *padded* shape, which can exceed the logical shape on partial
    # shards. Run once to learn the real output footprint, then free it so the hole matches exactly.
    warmup = ttnn.experimental.quasar.sharded_to_interleaved(input_tensor, ttnn.DRAM_MEMORY_CONFIG)
    out_shape = list(warmup.padded_shape)
    ttnn.deallocate(warmup)

    # Hole of exactly the output size with a guard tensor right behind it, so an out-of-bounds
    # write lands in the guard.
    hole = ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    hole_address = hole.buffer_address()
    torch_guard = torch.full(shape, -1.0, dtype=torch.bfloat16)
    guard = ttnn.from_torch(torch_guard, device=device, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(hole)

    output = ttnn.experimental.quasar.sharded_to_interleaved(input_tensor, ttnn.DRAM_MEMORY_CONFIG)

    # Fail loudly if the guard is not directly behind the output, which would make the OOB check vacuous.
    assert output.buffer_address() == hole_address, "output must reuse the freed hole"
    assert guard.buffer_address() > output.buffer_address(), "guard must sit behind the output"

    assert_equal(torch_input, ttnn.to_torch(output))
    assert_equal(torch_guard, ttnn.to_torch(guard))


@pytest.mark.parametrize(
    "input_dtype",
    [
        pytest.param(ttnn.bfloat16, id="bf16"),
        pytest.param(
            ttnn.bfloat8_b,
            id="bf8_b",
            marks=_SKIP_BLOCK_FLOAT_ON_QUASAR,
        ),
    ],
)
def test_quasar_untilize_with_unpadding_l1_output_reserved_in_budget(device, input_dtype):
    """The L1 budget must reserve the op's own interleaved-L1 output and size it (and the output DFB)
    by the output dtype. The prim emits BFLOAT16 for a BFLOAT8_B input.

    A resident interleaved-L1 tensor leaves the free window between two thresholds for the full-row
    factory's DFBs: the one the check computes without the fix, and the correct one that also holds the
    pending L1 output.
      bf16:  the unfixed check ignores the pending output (reservation 0 B).
      bf8_b: additionally sized by the input dtype, so the output DFB estimate is a 1088 B tile and the
             reservation is 0 B (a BFLOAT8_B ROW_MAJOR spec cannot be built).
    Without the fix the window picks the full-row factory, whose DFBs clash with the L1 output; with it
    the op takes the fallback.

    Wt is fixed at 32 (and Ht at 32) so select_program_factory's independent wide-row heuristic
    (num_tiles_per_row > 32) cannot pick the block factory regardless of the budget check.
    """
    tile_dim, bf16_tile_bytes, bf8_tile_bytes, bf16_bytes = 32, 2048, 1088, 2
    in_tile_bytes = bf16_tile_bytes if input_dtype == ttnn.bfloat16 else bf8_tile_bytes
    info = ttnn._ttnn.reports.get_device_info(device)
    num_banks = info.l1_num_banks
    l1_alignment, dram_alignment = ttnn.get_l1_alignment(device), ttnn.get_dram_alignment(device)

    def align(value, alignment):
        return -(-value // alignment) * alignment

    Wt, Ht = 32, 32
    H, W = Ht * tile_dim, Wt * tile_dim
    out_w = W - 1  # non-tile-aligned

    # Mirrors get_pending_l1_output_reservation: busiest bank's alignment-padded pages, rounded up to
    # the allocator's granule.
    pages_on_fullest_bank = -(-H // num_banks)
    row_bytes = align(out_w * bf16_bytes, l1_alignment)
    pending = align(max(pages_on_fullest_bank * row_bytes, dram_alignment), dram_alignment)

    # Full-row factory DFBs: one input tile plus one output tile per Wt.
    correct_threshold = pending + Wt * (in_tile_bytes + bf16_tile_bytes)
    unfixed_threshold = Wt * 2 * in_tile_bytes
    assert unfixed_threshold < correct_threshold, "this shape does not separate the two checks"

    headroom_target = (unfixed_threshold + correct_threshold) // 2
    if info.cb_limit <= headroom_target:
        pytest.skip(f"needs more than {headroom_target} B of CB space, device offers {info.cb_limit} B")
    tiles_per_bank = (info.cb_limit - headroom_target) // bf16_tile_bytes
    if tiles_per_bank <= 0:
        pytest.skip("device L1 is too small to leave a meaningful headroom window")

    torch.manual_seed(0)
    x = torch.rand((1, 1, H, W), dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=input_dtype, device=device)
    # bfloat8_b rounds the values and untilize only relayouts them, so the host read-back is the golden.
    golden = ttnn.to_torch(ttnn_in)[..., :out_w]

    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, tile_dim * tiles_per_bank, tile_dim * num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
        assert (
            unfixed_threshold <= headroom < correct_threshold
        ), f"resident L1 buffer left {headroom} B; need [{unfixed_threshold}, {correct_threshold})"

        result = ttnn.experimental.quasar.untilize_with_unpadding(
            ttnn_in, (0, 0, H - 1, out_w - 1), memory_config=ttnn.L1_MEMORY_CONFIG, use_multicore=True
        )
        assert result.layout == ttnn.ROW_MAJOR_LAYOUT
        assert list(result.shape) == [1, 1, H, out_w]
        assert_with_ulp(expected_result=golden, actual_result=ttnn.to_torch(result.cpu()), ulp_threshold=0)
    finally:
        ttnn.deallocate(resident)


# Wt = 481 rows do not fit in L1, so both ops take the block factory. On an 8x8 grid its split gives
# full blocks of 23 tiles and a cliff-row block of 21 (coprime): one buffer shared across both widths
# would need LCM = 483 tiles per side, far beyond L1, so each width needs its own buffer pair.
@pytest.mark.parametrize("op", ["untilize", "untilize_with_unpadding"])
def test_quasar_untilize_block_coprime_block_widths(device, op):
    tile_dim, Wt, Ht = 32, 481, 48
    H, W = Ht * tile_dim, Wt * tile_dim
    torch.manual_seed(0)
    x = torch.rand((1, 1, H, W), dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    if op == "untilize":
        result = ttnn.experimental.quasar.untilize(ttnn_in, use_multicore=True)
        golden = x
    else:
        out_h, out_w = H - 5, W - 40
        result = ttnn.experimental.quasar.untilize_with_unpadding(
            ttnn_in, (0, 0, out_h - 1, out_w - 1), use_multicore=True
        )
        golden = x[..., :out_h, :out_w]
    assert result.layout == ttnn.ROW_MAJOR_LAYOUT
    assert_with_ulp(expected_result=golden, actual_result=ttnn.to_torch(result.cpu()), ulp_threshold=0)


# Rank > 4 inputs are squeezed to 4D for the device op, so output_tensor_end has to survive both the squeeze
# and the reshape back to ND.
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED], ids=["dram", "l1"])
@pytest.mark.parametrize(
    "shape, output_end",
    [
        ([2, 3, 4, 64, 64], [0, 1, 2, 31, 31]),
        ([2, 3, 4, 64, 64], [1, 2, 3, 63, 63]),
        ([2, 3, 4, 50, 50], [1, 2, 1, 20, 37]),
        ([1, 3, 4, 64, 64], [0, 1, 2, 33, 47]),
        ([2, 2, 3, 2, 64, 96], [0, 1, 2, 1, 40, 70]),
    ],
    ids=["leading_prefix_crop", "no_crop", "unaligned_inner_crop", "leading_one", "rank6_leading_prefix_crop"],
)
def test_quasar_untilize_with_unpadding_rank_gt_4_uses_output_tensor_end(device, shape, output_end, memory_config):
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)

    result = ttnn.experimental.quasar.untilize_with_unpadding(ttnn_in, output_end, memory_config=memory_config)

    assert list(result.shape) == [end + 1 for end in output_end]
    assert_equal(x[tuple(slice(0, end + 1) for end in output_end)], ttnn.to_torch(result))


# The device op unpads the leading rank - 3 dims as one fused dim and keeps a prefix of it, so once one of them
# keeps several indices, cropping a later one would select the wrong batches.
@pytest.mark.parametrize(
    "shape, output_end",
    [
        ([2, 3, 4, 64, 64], [1, 1, 3, 63, 63]),
        ([2, 2, 3, 2, 64, 96], [0, 1, 1, 1, 63, 95]),
    ],
    ids=["rank5", "rank6"],
)
def test_quasar_untilize_with_unpadding_rank_gt_4_rejects_non_prefix_crop(device, shape, output_end, expect_error):
    ttnn_in = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, "can only be cut to a prefix"):
        ttnn.experimental.quasar.untilize_with_unpadding(ttnn_in, output_end)


# An end past any dim must be rejected. On rank > 4 an overshoot on a leading dim must not be hidden by fusion:
# [0, 3, 3, 63, 63] fuses to an extent of 4, which still fits in the input's 6.
@pytest.mark.parametrize(
    "shape, output_end, bad_dim",
    [
        ([2, 3, 4, 64, 64], [0, 3, 3, 63, 63], 1),
        ([2, 3, 4, 64, 64], [0, 0, 9, 63, 63], 2),
        ([2, 3, 4, 64, 64], [0, 0, 3, 63, 64], 4),
        ([2, 4, 64, 64], [0, 4, 63, 63], 1),
        ([1, 4, 64, 64], [0, 3, 64, 63], 2),
    ],
    ids=["rank5_leading", "rank5_h", "rank5_w", "rank4_c", "rank4_h"],
)
def test_quasar_untilize_with_unpadding_rejects_out_of_range_end(device, shape, output_end, bad_dim, expect_error):
    ttnn_in = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, f"out of range for dimension {bad_dim}"):
        ttnn.experimental.quasar.untilize_with_unpadding(ttnn_in, output_end)


# output_tensor_end needs one end index per input dim, whether it is too short or too long.
@pytest.mark.parametrize(
    "shape, output_end",
    [
        ([2, 4, 64, 64], [1, 3, 63]),
        ([2, 4, 64, 64], [0, 1, 3, 63, 63]),
        ([2, 3, 4, 64, 64], [1, 2, 3, 63]),
        ([2, 3, 4, 64, 64], [0, 1, 2, 3, 63, 63]),
    ],
    ids=["rank4_short", "rank4_long", "rank5_short", "rank5_long"],
)
def test_quasar_untilize_with_unpadding_rejects_rank_mismatch(device, shape, output_end, expect_error):
    ttnn_in = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, "has rank"):
        ttnn.experimental.quasar.untilize_with_unpadding(ttnn_in, output_end)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, pytest.param(ttnn.bfloat8_b, marks=_SKIP_BLOCK_FLOAT_ON_QUASAR)])
def test_quasar_untilize_l1_output_reserved_in_budget(device, dtype):
    tile_dim, out_tile_bytes = 32, 2048  # untilize emits bfloat16 for both input dtypes
    in_tile_bytes = 2048 if dtype == ttnn.bfloat16 else 1088
    info = ttnn._ttnn.reports.get_device_info(device)
    free_l1, num_banks = info.cb_limit, info.l1_num_banks

    # The output takes OUTPUT_FRACTION_PCT % of free L1: enough that the full-row CBs no longer
    # fit beside it (so the reservation must divert to the block factory), the block factory still fits
    # in the remaining ~6% of free L1, and the input is DRAM-interleaved so it costs no L1.
    # Wt = 32 keeps num_tiles_per_row <= 32, which disables select_program_factory's second route to the block
    # factory (num_tiles_per_row > 32), so only the enough_space_height flag can pick it.
    Wt = 32
    OUTPUT_FRACTION_PCT = 94
    row_bytes = Wt * tile_dim * 2
    cbs = Wt * (in_tile_bytes + out_tile_bytes)
    rows = -(-(OUTPUT_FRACTION_PCT * free_l1 // 100) * num_banks // row_bytes)
    Ht = -(-rows // tile_dim)
    output = -(-Ht * tile_dim // num_banks) * row_bytes

    if not (cbs < free_l1 < cbs + output):
        pytest.skip(f"No shape separates the routes on this device (free_l1={free_l1}, banks={num_banks})")

    shape = (1, 1, Ht * tile_dim, Wt * tile_dim)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    ttnn_in = ttnn.from_torch(
        x,
        layout=ttnn.TILE_LAYOUT,
        dtype=dtype,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
    )
    result = ttnn.experimental.quasar.untilize(ttnn_in, memory_config=L1_INTERLEAVED)
    ref = ttnn.to_torch(ttnn_in)
    got = ttnn.to_torch(result)
    assert_with_ulp(expected_result=ref, actual_result=got, ulp_threshold=0)


# Regression for the HC sharded transpose deriving its cores from the shard-grid bounding box:
# grids not anchored at (0,0), or made of several ranges, used to abort at program build.
# The 2D grid is run with both orientations, since ROW_MAJOR and COL_MAJOR linearize multi-row grids
# differently (single-row grids cannot tell them apart).
@pytest.mark.parametrize(
    "grid_ranges, orientation",
    [
        ([((1, 0), (2, 0))], ttnn.ShardOrientation.ROW_MAJOR),  # offset single range
        ([((0, 0), (0, 0)), ((2, 0), (2, 0))], ttnn.ShardOrientation.ROW_MAJOR),  # disjoint ranges
        ([((1, 0), (2, 1))], ttnn.ShardOrientation.ROW_MAJOR),  # offset 2D grid
        ([((1, 0), (2, 1))], ttnn.ShardOrientation.COL_MAJOR),  # offset 2D grid
    ],
    ids=["offset_range", "multi_range", "offset_2d_row_major", "offset_2d_col_major"],
)
# [1, 2, 8, 128] takes the factory's special case with 2 or 4 cores. [1, 3, 4, 1024] gives shard height
# 6 (2 cores) or 3 (4 cores) with C=3, H=4, which fails the special-case divisibility checks and so takes
# the generic per-shard NoC path. The shard must stay a multiple of 1024 elements, otherwise the sharded
# HC path is not selected.
@pytest.mark.parametrize("shape", [[1, 2, 8, 128], [1, 3, 4, 1024]], ids=["special_case", "generic"])
def test_quasar_transpose_hc_sharded_non_origin_grid(device, grid_ranges, orientation, shape):
    compute_grid = device.compute_with_storage_grid_size()
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*s), ttnn.CoreCoord(*e)) for s, e in grid_ranges})
    max_x = max(e[0] for _, e in grid_ranges)
    max_y = max(e[1] for _, e in grid_ranges)
    if compute_grid.x <= max_x or compute_grid.y <= max_y:
        pytest.skip(f"needs a worker grid of at least {max_x + 1}x{max_y + 1}")
    num_cores = grid.num_cores()
    n, c, h, w = shape
    shard_h = (n * c * h) // num_cores
    mem_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (shard_h, w), orientation),
    )
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=mem_cfg)
    out = ttnn.experimental.quasar.transpose(tt_in, 1, 2)
    actual = ttnn.to_torch(out).to(torch.bfloat16)
    assert torch.equal(actual, x.transpose(1, 2))


def _width_shard_config(device, ncores, sh, sw, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    compute_grid = device.compute_with_storage_grid_size()
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has {compute_grid.x * compute_grid.y} cores, test needs {ncores}")
    spec = ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(ncores, compute_grid, True), (sh, sw), orientation)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def _block_shard_config(device, grid_x, grid_y, sh, sw):
    compute_grid = device.compute_with_storage_grid_size()
    if grid_x > compute_grid.x or grid_y > compute_grid.y:
        pytest.skip(f"needs a {grid_x}x{grid_y} compute grid, device has {compute_grid.x}x{compute_grid.y}")
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    spec = ttnn.ShardSpec(grid, (sh, sw), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


# RM BLOCK/WIDTH-sharded input or output whose shard row isn't a multiple of the 16B L1 alignment, on
# tile-multiple H/W (#62605). The sharded NoC helpers use the aligned page size as both the page stride
# and the per-page payload, so these used to return wrong data without an error.
@pytest.mark.parametrize(
    "shape, dim0, dim1, input_factory, output_factory",
    [
        pytest.param(
            (1, 1, 32, 96),
            2,
            3,
            lambda d: _width_shard_config(d, 8, 32, 12),
            lambda d: None,
            id="WH_width_in_24B_row",
        ),
        pytest.param(
            (1, 1, 64, 96),
            2,
            3,
            lambda d: _block_shard_config(d, 8, 2, 32, 12),
            lambda d: None,
            id="WH_block_in_24B_row",
        ),
        pytest.param(
            (1, 2, 32, 96),
            1,
            2,
            lambda d: _width_shard_config(d, 8, 64, 12),
            lambda d: None,
            id="HC_width_in_24B_row",
        ),
        pytest.param(
            (2, 1, 32, 96),
            0,
            1,
            lambda d: _width_shard_config(d, 8, 64, 12),
            lambda d: None,
            id="CN_width_in_24B_row",
        ),
        # Aligned 64B input row; the output shard inherited from it rescales to (256, 4), an 8B row.
        pytest.param(
            (1, 1, 32, 256),
            2,
            3,
            lambda d: _width_shard_config(d, 8, 32, 32),
            lambda d: None,
            id="WH_inherited_out_8B_row",
        ),
        # Aligned 32B input row on a non-native shard; the device op rescales the output to (128, 4).
        pytest.param(
            (1, 1, 32, 128),
            2,
            3,
            lambda d: _width_shard_config(d, 8, 32, 16),
            lambda d: None,
            id="WH_device_op_derived_out_8B_row",
        ),
        pytest.param(
            (1, 1, 32, 128),
            2,
            3,
            lambda d: _width_shard_config(d, 4, 32, 32),
            lambda d: _width_shard_config(d, 8, 128, 4),
            id="WH_explicit_out_8B_row",
        ),
        # Interleaved RM input is routed to permute, which writes the same sub-aligned output.
        pytest.param(
            (1, 1, 32, 96),
            2,
            3,
            lambda d: L1_INTERLEAVED,
            lambda d: _width_shard_config(d, 8, 96, 4),
            id="WH_interleaved_in_explicit_out_8B_row",
        ),
    ],
)
def test_quasar_transpose_rm_bw_sharded_subaligned_shard_row(shape, dim0, dim1, input_factory, output_factory, device):
    output_mem_config = output_factory(device)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=input_factory(device)
    )
    out = ttnn.experimental.quasar.transpose(tt_in, dim0, dim1, memory_config=output_mem_config)
    if output_mem_config is not None:
        requested, actual = output_mem_config.shard_spec, out.memory_config().shard_spec
        assert out.memory_config().memory_layout == output_mem_config.memory_layout
        assert tuple(actual.shape) == tuple(requested.shape), f"Expected shard {requested.shape}, got {actual.shape}"
        assert actual.grid == requested.grid, f"Expected grid {requested.grid}, got {actual.grid}"
    assert_with_ulp(expected_result=x.transpose(dim0, dim1), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# An ND-sharded input with 8-byte shard rows: the device op stages it through interleaved memory (#64020).
def test_quasar_transpose_rm_nd_sharded_subaligned_shard_row_in(device):
    torch.manual_seed(0)
    x = torch.rand((1, 1, 32, 64), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=_nd_shard_config([1, 1, 32, 4], 16),
    )
    out = ttnn.experimental.quasar.transpose(tt_in, 2, 3)
    assert_with_ulp(expected_result=x.transpose(2, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# Sub-aligned RM input staged through L1 interleaved must still seed a specless sharded output from
# the input's orientation.
def test_quasar_transpose_rm_subaligned_shard_row_specless_output_keeps_orientation(device):
    in_mc = _width_shard_config(device, 8, 32, 12, orientation=ttnn.ShardOrientation.COL_MAJOR)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1)
    torch.manual_seed(0)
    x = torch.rand((1, 1, 32, 96), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(tt_in, 2, 3, memory_config=out_mc)
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED, f"Expected WIDTH_SHARDED, got {mc.memory_layout}"
    assert mc.shard_spec is not None, "Sharded output requested but result has no shard_spec"
    assert mc.shard_spec.orientation == ttnn.ShardOrientation.COL_MAJOR, f"Got {mc.shard_spec.orientation}"
    assert_with_ulp(expected_result=x.transpose(2, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# A specless sharded output through the unshard arm is synthesized from the input's orientation and
# logical shape. NH/NW/CW and rank > 4 delegate to ttnn.permute, which rejects an explicit RM shard row
# that isn't L1-aligned in any sharded layout, so a sub-aligned synthesized row must not reach it.
@pytest.mark.parametrize(
    "shape, dim0, dim1, input_factory, out_layout",
    [
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 12, orientation=ttnn.ShardOrientation.COL_MAJOR),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            id="CW_col_major_in_block_out",
        ),
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 12),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            id="CW_subaligned_in_height_out",
        ),
        pytest.param(
            (1, 2, 7, 6),
            0,
            2,
            lambda d: _width_shard_config(d, 3, 14, 2),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            id="NH_irregular_in_height_out",
        ),
        # (32, 20) over 5 cores pads the input width to 100; the output has 96 rows.
        pytest.param(
            (1, 1, 32, 96),
            2,
            3,
            lambda d: _width_shard_config(d, 5, 32, 20),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            id="WH_partial_last_shard_width_out",
        ),
        pytest.param(
            (1, 1, 32, 96),
            2,
            3,
            lambda d: _width_shard_config(d, 5, 32, 20),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            id="WH_partial_last_shard_block_out",
        ),
        pytest.param(
            (1, 2, 7, 96),
            0,
            2,
            lambda d: _width_shard_config(d, 6, 14, 16),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            id="NH_irregular_in_block_out",
        ),
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 12),
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            id="CW_subaligned_in_block_out",
        ),
        pytest.param(
            (1, 1, 2, 7, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 6, 14, 16),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            id="rank5_irregular_in_width_out",
        ),
    ],
)
def test_quasar_transpose_rm_unshard_arm_specless_output_via_permute(
    shape, dim0, dim1, input_factory, out_layout, device
):
    in_mc = input_factory(device)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(
        tt_in, dim0, dim1, memory_config=ttnn.MemoryConfig(out_layout, ttnn.BufferType.L1)
    )
    mc = out.memory_config()
    assert mc.memory_layout == out_layout
    assert mc.shard_spec is not None, "Sharded output requested but result has no shard_spec"
    assert mc.shard_spec.orientation == in_mc.shard_spec.orientation, f"Got {mc.shard_spec.orientation}"
    assert_with_ulp(expected_result=x.transpose(dim0, dim1), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# An explicit ND-sharded output has no legacy shard_spec but is fully specified; the unshard arm must
# pass it through rather than synthesize a legacy spec over it.
@pytest.mark.parametrize(
    "shape, input_factory, nd_shard_shape, ncores",
    [
        pytest.param(
            (1, 1, 32, 96), lambda d: _width_shard_config(d, 8, 32, 12), [1, 1, 32, 32], 3, id="subaligned_in"
        ),
        pytest.param((1, 1, 32, 48), lambda d: _width_shard_config(d, 3, 32, 16), [1, 1, 16, 32], 3, id="irregular_in"),
    ],
)
def test_quasar_transpose_rm_unshard_arm_keeps_explicit_nd_output(shape, input_factory, nd_shard_shape, ncores, device):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncores - 1, 0))})
    nd_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape(nd_shard_shape), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    out_mc = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_spec)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=input_factory(device)
    )
    out = ttnn.experimental.quasar.transpose(tt_in, 2, 3, memory_config=out_mc)
    actual_nd = out.memory_config().nd_shard_spec
    assert actual_nd is not None, "Explicit ND-sharded output was dropped"
    assert (
        list(actual_nd.shard_shape) == nd_shard_shape
    ), f"Expected {nd_shard_shape}, got {list(actual_nd.shard_shape)}"
    assert_with_ulp(expected_result=x.transpose(2, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


def _dram_width_shard_config(device, nbanks, sh, sw):
    if device.dram_grid_size().x < nbanks:
        pytest.skip(f"needs {nbanks} DRAM banks, device has {device.dram_grid_size().x}")
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nbanks - 1, 0))})
    spec = ttnn.ShardSpec(grid, (sh, sw), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


_DRAM_WIDTH_SPECLESS = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM)


# A 48B shard row (24 bf16) is L1-aligned but not DRAM-aligned (32B on WH, 64B on BH/Quasar), so these
# only take the staging path if the alignment check uses the DRAM value for DRAM buffers.
@pytest.mark.parametrize(
    "shape, input_factory, output_factory",
    [
        pytest.param(
            (1, 1, 32, 192), lambda d: _dram_width_shard_config(d, 8, 32, 24), lambda d: None, id="dram_in_48B_row"
        ),
        pytest.param(
            (1, 1, 192, 32),
            lambda d: L1_INTERLEAVED,
            lambda d: _dram_width_shard_config(d, 8, 32, 24),
            id="dram_explicit_out_48B_row",
        ),
        pytest.param(
            (1, 1, 32, 96),
            lambda d: _width_shard_config(d, 8, 32, 12),
            lambda d: _DRAM_WIDTH_SPECLESS,
            id="dram_specless_out_l1_subaligned_in",
        ),
        pytest.param(
            (1, 1, 32, 192),
            lambda d: _dram_width_shard_config(d, 8, 32, 24),
            lambda d: _DRAM_WIDTH_SPECLESS,
            id="dram_specless_out_dram_48B_in",
        ),
    ],
)
def test_quasar_transpose_rm_dram_subaligned_shard_row(shape, input_factory, output_factory, device):
    output_mem_config = output_factory(device)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=input_factory(device)
    )
    out = ttnn.experimental.quasar.transpose(tt_in, 2, 3, memory_config=output_mem_config)
    if output_mem_config is not None:
        mc = out.memory_config()
        assert mc.memory_layout == output_mem_config.memory_layout
        assert mc.buffer_type == ttnn.BufferType.DRAM
        assert mc.shard_spec is not None, "Sharded output requested but result has no shard_spec"
        if output_mem_config.shard_spec is not None:
            assert tuple(mc.shard_spec.shape) == tuple(output_mem_config.shard_spec.shape)
    assert_with_ulp(expected_result=x.transpose(2, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# A specless DRAM output is synthesized in DRAM-bank coordinates: every core must have y == 0, including
# COL_MAJOR orientation and outputs wide or tall enough to need more than one compute-grid row.
@pytest.mark.parametrize(
    "shape, input_factory, out_layout",
    [
        pytest.param(
            (1, 1, 32, 96),
            lambda d: _width_shard_config(d, 8, 32, 12, orientation=ttnn.ShardOrientation.COL_MAJOR),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            id="col_major_width",
        ),
        pytest.param(
            (1, 1, 1024, 96),
            lambda d: _width_shard_config(d, 8, 1024, 12),
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            id="wide_width",
        ),
        pytest.param(
            (1, 1, 32, 1536),
            lambda d: _width_shard_config(d, 64, 32, 24),
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            id="tall_height",
        ),
    ],
)
def test_quasar_transpose_rm_specless_dram_output_uses_bank_grid(shape, input_factory, out_layout, device):
    in_mc = input_factory(device)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(
        tt_in, 2, 3, memory_config=ttnn.MemoryConfig(out_layout, ttnn.BufferType.DRAM)
    )
    mc = out.memory_config()
    assert mc.memory_layout == out_layout
    assert mc.buffer_type == ttnn.BufferType.DRAM
    assert mc.shard_spec is not None, "Sharded output requested but result has no shard_spec"
    assert mc.shard_spec.grid.bounding_box().end.y == 0, f"DRAM shard grid off the bank row: {mc.shard_spec.grid}"
    assert mc.shard_spec.orientation == in_mc.shard_spec.orientation, f"Got {mc.shard_spec.orientation}"
    assert_with_ulp(expected_result=x.transpose(2, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# An identity transpose of a sub-aligned sharded input must return the input as-is unless a different
# memory config is requested.
@pytest.mark.parametrize("dim0, dim1", [(2, 2), (0, 1)], ids=["same_dim", "size1_dims"])
def test_quasar_transpose_rm_subaligned_identity_keeps_input(dim0, dim1, device):
    in_mc = _width_shard_config(device, 8, 32, 12)
    torch.manual_seed(0)
    x = torch.rand((1, 1, 32, 96), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(tt_in, dim0, dim1)
    assert out.memory_config() == tt_in.memory_config()
    assert out.buffer_address() == tt_in.buffer_address(), "Identity transpose copied the input"
    assert_with_ulp(expected_result=x, actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)

    converted = ttnn.experimental.quasar.transpose(tt_in, dim0, dim1, memory_config=L1_INTERLEAVED)
    assert converted.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert_with_ulp(expected_result=x, actual_result=ttnn.to_torch(converted.cpu()), ulp_threshold=0)


# NH/NW/CW and rank > 4 transposes delegate to ttnn::permute, which rejects an explicit RM output whose
# shard row isn't aligned. Quasar transpose must still produce the requested spec.
@pytest.mark.parametrize(
    "shape, dim0, dim1, input_factory, output_factory",
    [
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 12),
            lambda d: _width_shard_config(d, 2, 3072, 1),
            id="CW_subaligned_in_width_out_2B_row",
        ),
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 12),
            lambda d: _explicit_height_shard_config(d, 64, 96, 2),
            id="CW_subaligned_in_height_out_4B_row",
        ),
        pytest.param(
            (1, 2, 7, 192),
            0,
            2,
            lambda d: _width_shard_config(d, 8, 14, 24),
            lambda d: _width_shard_config(d, 8, 14, 24),
            id="NH_subaligned_in_width_out_48B_row",
        ),
        pytest.param(
            (1, 1, 2, 7, 96),
            1,
            3,
            lambda d: _width_shard_config(d, 6, 14, 16),
            lambda d: _width_shard_config(d, 8, 14, 12),
            id="rank5_width_out_24B_row",
        ),
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: L1_INTERLEAVED,
            lambda d: _width_shard_config(d, 2, 3072, 1),
            id="CW_interleaved_in_width_out_2B_row",
        ),
        pytest.param(
            (1, 2, 32, 96),
            1,
            3,
            lambda d: L1_INTERLEAVED,
            lambda d: _dram_width_shard_config(d, 1, 3072, 24),
            id="CW_interleaved_in_dram_out_48B_row",
        ),
    ],
)
def test_quasar_transpose_rm_permute_path_explicit_subaligned_output(
    shape, dim0, dim1, input_factory, output_factory, device
):
    output_mem_config = output_factory(device)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=input_factory(device)
    )
    out = ttnn.experimental.quasar.transpose(tt_in, dim0, dim1, memory_config=output_mem_config)
    mc = out.memory_config()
    assert mc.memory_layout == output_mem_config.memory_layout
    assert mc.buffer_type == output_mem_config.buffer_type
    assert tuple(mc.shard_spec.shape) == tuple(output_mem_config.shard_spec.shape)
    assert mc.shard_spec.grid == output_mem_config.shard_spec.grid
    assert_with_ulp(expected_result=x.transpose(dim0, dim1), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# Aligned, tile-multiple RM sharded inputs on the permute paths: the rank-5 default output derives
# (4096, 1) shards (2B rows), and the CW permute would chain transposes through sharded 8B-row
# intermediates. A default CW output keeps the placement ttnn::permute's chain gives it: L1 interleaved
# for a non-native (BLOCK/WIDTH) RM input, sharded for a HEIGHT-sharded one.
_WIDTH = ttnn.TensorMemoryLayout.WIDTH_SHARDED
_HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
_INTERLEAVED = ttnn.TensorMemoryLayout.INTERLEAVED


@pytest.mark.parametrize(
    "shape, dim0, dim1, input_factory, output_factory, expected_layout",
    [
        pytest.param(
            (1, 1, 8, 32, 128),
            2,
            4,
            lambda d: _width_shard_config(d, 8, 256, 16),
            lambda d: None,
            _WIDTH,
            id="rank5_default_out_derived_2B_row",
        ),
        pytest.param(
            (1, 2, 32, 256),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 32),
            lambda d: _width_shard_config(d, 2, 8192, 1),
            _WIDTH,
            id="CW_aligned_in_explicit_out_2B_row",
        ),
        pytest.param(
            (1, 2, 32, 256),
            1,
            3,
            lambda d: _width_shard_config(d, 8, 64, 32),
            lambda d: None,
            _INTERLEAVED,
            id="CW_width_in_default_out",
        ),
        pytest.param(
            (1, 8, 64, 256),
            1,
            3,
            lambda d: _block_shard_config(d, 4, 2, 256, 64),
            lambda d: None,
            _INTERLEAVED,
            id="CW_block_in_default_out",
        ),
        pytest.param(
            (1, 8, 64, 256),
            1,
            3,
            lambda d: _explicit_height_shard_config(d, 8, 64, 256),
            lambda d: None,
            _HEIGHT,
            id="CW_height_in_default_out",
        ),
    ],
)
def test_quasar_transpose_rm_permute_path_aligned_sharded_input(
    shape, dim0, dim1, input_factory, output_factory, expected_layout, device
):
    in_mc = input_factory(device)
    output_mem_config = output_factory(device)
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(tt_in, dim0, dim1, memory_config=output_mem_config)
    mc = out.memory_config()
    assert mc.memory_layout == expected_layout, f"Expected {expected_layout}, got {mc.memory_layout}"
    if output_mem_config is not None:
        assert tuple(mc.shard_spec.shape) == tuple(output_mem_config.shard_spec.shape)
        assert mc.shard_spec.grid == output_mem_config.shard_spec.grid
    assert_with_ulp(expected_result=x.transpose(dim0, dim1), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# An explicit ND output on a permute path normalizes to legacy WIDTH shards; when that row is sub-aligned
# it must be staged too, and the output must keep the caller's ND shard shape.
@pytest.mark.parametrize(
    "input_factory, nd_shard_shape, ncores",
    [
        pytest.param(lambda d: L1_INTERLEAVED, [1, 96, 32, 1], 2, id="interleaved_in_2B_row"),
        pytest.param(lambda d: _width_shard_config(d, 8, 64, 12), [1, 96, 32, 1], 2, id="width_in_2B_row"),
        pytest.param(lambda d: L1_INTERLEAVED, [1, 96, 32, 8], 1, id="interleaved_in_aligned_row"),
    ],
)
def test_quasar_transpose_rm_permute_path_nd_output(input_factory, nd_shard_shape, ncores, device):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncores - 1, 0))})
    nd_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape(nd_shard_shape), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    out_mc = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_spec)
    torch.manual_seed(0)
    x = torch.rand((1, 2, 32, 96), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=input_factory(device)
    )
    out = ttnn.experimental.quasar.transpose(tt_in, 1, 3, memory_config=out_mc)
    mc = out.memory_config()
    assert mc.nd_shard_spec is not None and list(mc.nd_shard_spec.shard_shape) == nd_shard_shape
    assert_with_ulp(expected_result=x.transpose(1, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# A rank > 4 identity transpose of a sub-aligned sharded input must return the input as-is too.
def test_quasar_transpose_rm_subaligned_rank5_identity_keeps_input(device):
    in_mc = _width_shard_config(device, 8, 256, 12)
    torch.manual_seed(0)
    x = torch.rand((1, 1, 8, 32, 96), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(tt_in, 2, 2)
    assert out.memory_config() == tt_in.memory_config()
    assert out.buffer_address() == tt_in.buffer_address(), "Identity transpose copied the input"
    assert_with_ulp(expected_result=x, actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# ttnn::permute chains transposes for a HEIGHT-sharded input too; the CW chain's first WH step writes
# WIDTH shards [256, 4] (8B rows) even though the input and the output are aligned.
@pytest.mark.parametrize(
    "output_factory",
    [lambda d: L1_INTERLEAVED, lambda d: None],
    ids=["interleaved_out", "default_out"],
)
def test_quasar_transpose_rm_height_sharded_cw_chain(output_factory, device):
    in_mc = _explicit_height_shard_config(device, 8, 4, 256)
    torch.manual_seed(0)
    x = torch.rand((1, 1, 32, 256), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    out = ttnn.experimental.quasar.transpose(tt_in, 1, 3, memory_config=output_factory(device))
    assert_with_ulp(expected_result=x.transpose(1, 3), actual_result=ttnn.to_torch(out.cpu()), ulp_threshold=0)


# Unsharding an RM input whose shard is wider than the tensor and whose row isn't L1 aligned hangs
# to_memory_config, so staging must reject it up front.
def test_quasar_transpose_rm_oversized_subaligned_input_shard_raises(device, expect_error):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    in_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (32, 36), ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = torch.rand((1, 1, 32, 32), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)
    with expect_error(RuntimeError, "input shard width 36 exceeds the tensor width 32"):
        ttnn.experimental.quasar.transpose(tt_in, 2, 3)


# Resharding into an RM shard wider than the tensor whose row isn't L1 aligned hangs to_memory_config, so
# the staged reshard must reject it up front.
def test_quasar_transpose_rm_subaligned_output_wider_than_tensor_raises(device, expect_error):
    torch.manual_seed(0)
    x = torch.rand((2, 1, 32, 96), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device)
    with expect_error(RuntimeError, "exceeds the tensor width"):
        ttnn.experimental.quasar.transpose(tt_in, 0, 3, memory_config=_width_shard_config(device, 1, 3072, 4))


# The copy's host op rejects a new shape whose volume overflows.
def test_quasar_reshape_rejects_overflowing_volume(device, expect_error):
    x = ttnn.from_torch(torch.randn(1, 1, 32, 32, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "Invalid arguments to reshape: the volume of the new shape overflows"):
        ttnn.experimental.quasar.reshape(x, [-1, 65536, 65536, 65536, 65536])


# Data-moving reshapes through the Quasar copy's RM and tiled factories (interleaved DRAM).
@pytest.mark.parametrize(
    "layout, input_shape, output_shape",
    [
        (ttnn.ROW_MAJOR_LAYOUT, (1, 2, 32, 64), (1, 2, 64, 32)),
        (ttnn.ROW_MAJOR_LAYOUT, (2, 3, 10, 24), (1, 6, 24, 10)),
        (ttnn.TILE_LAYOUT, (1, 2, 64, 96), (1, 2, 96, 64)),
        (ttnn.TILE_LAYOUT, (1, 1, 64, 64), (1, 2, 32, 64)),
    ],
    ids=["rm_last_dim", "rm_unaligned", "tile_last_dim", "tile_split_rows"],
)
def test_quasar_reshape_interleaved(device, layout, input_shape, output_shape):
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tt_output = ttnn.experimental.quasar.reshape(tt_input, output_shape)
    assert torch.equal(ttnn.to_torch(tt_output), torch_input.reshape(output_shape))


# On Quasar the row-major height-sharded WH transpose always stages its output, and the writer copies each output
# row into the shard with iDMA. A row that isn't a multiple of the 16 B L1 alignment goes at the shard's aligned row
# pitch: 8 B rows at 16 B, 24 B rows at 32 B with W % 32 != 0, and 34 B rows at 48 B with H above one face. Each
# shard holds whole HxW planes, and each of the two cores holds several, so the writer crosses W tiles and planes.
@pytest.mark.skipif(not is_quasar(), reason="Quasar's iDMA staging writer")
@pytest.mark.parametrize(
    "op", [ttnn.transpose, ttnn.experimental.quasar.transpose], ids=["transpose", "quasar_transpose"]
)
@pytest.mark.parametrize("h, w, planes_per_shard", [(4, 32, 8), (12, 40, 32), (17, 32, 32)])
def test_quasar_transpose_wh_sharded_rm_unaligned_output_rows(op, h, w, planes_per_shard, device):
    torch.manual_seed(0)
    x = torch.randn((1, 2 * planes_per_shard, h, w), dtype=torch.float32).to(torch.bfloat16)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    in_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (planes_per_shard * h, w), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)

    out = op(tt_in, 2, 3)

    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert_equal(x.transpose(2, 3), ttnn.to_torch(out.cpu()))


# Row-major height-sharded WH transpose through the fork's sharded factory, with whole HxW planes in each
# shard, for output rows of every width class: H % 32 up to one face, wider than one face, above one tile,
# and W % 32 both zero and nonzero. bfloat16 only: the fork's sharded factory takes no Float32 output.
@pytest.mark.parametrize("w", [32, 40, 64])
@pytest.mark.parametrize("h", [4, 8, 12, 16, 17, 20, 24, 28, 31, 32, 40, 50])
def test_quasar_transpose_wh_sharded_rm_output_row_widths(h, w, device):
    # The sharded row-major factory needs shard elements to be a multiple of a tile.
    planes_per_shard = 1024 // math.gcd(h * w, 1024)
    torch.manual_seed(0)
    x = torch.randn((1, 2 * planes_per_shard, h, w), dtype=torch.float32).to(torch.bfloat16)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    in_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (planes_per_shard * h, w), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)

    out = ttnn.experimental.quasar.transpose(tt_in, 2, 3)

    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert_equal(x.transpose(2, 3), ttnn.to_torch(out.cpu()))


# Row-major WH transpose through the fork's sharded factory of one [h, w] plane, height sharded on one core, into a
# WIDTH_SHARDED output on the same core. Each output row of h datums is 8704 or 9216 B, more than one NoC burst on
# Wormhole (8192 B).
@pytest.mark.parametrize("h, w", [(4352, 8), (4608, 8)])
def test_quasar_transpose_wh_sharded_rm_output_rows_longer_than_a_noc_burst(h, w, device):
    torch.manual_seed(0)
    x = torch.randn((1, 1, h, w), dtype=torch.float32).to(torch.bfloat16)
    core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    in_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, (h, w), ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, (w, h), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_in = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=in_mc)

    out = ttnn.experimental.quasar.transpose(tt_in, 2, 3, memory_config=out_mc)

    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert_equal(x.transpose(2, 3), ttnn.to_torch(out.cpu()))


# ND-sharded DRAM input runs on the optimal worker cores of the DRAM banks. The per-core block count must come from
# the shards each core processes, not from looking the worker up among the bank coordinates, or every count is 0 and
# the writer waits forever (the same fix as the mainline factory, #64777).
@pytest.mark.parametrize("tensor_shape", [[1, 1, 64, 64], [2, 1, 96, 128]])
@pytest.mark.parametrize("output_kind", ["interleaved_dram", "nd_dram", "interleaved_l1"])
@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["round_robin_1d", "contiguous_1d"],
)
def test_quasar_untilize_nd_shard_dram_input(device, tensor_shape, output_kind, distribution_strategy):
    torch.manual_seed(0)
    num_banks = min(4, device.dram_grid_size().x)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})
    nd_shard_spec = ttnn.NdShardSpec(
        ttnn.Shape([1, 1, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR, distribution_strategy
    )
    nd_dram_config = ttnn.MemoryConfig(ttnn.BufferType.DRAM, nd_shard_spec)

    torch_input = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=nd_dram_config
    )
    output_memory_config = {
        "interleaved_dram": ttnn.DRAM_MEMORY_CONFIG,
        "nd_dram": nd_dram_config,
        "interleaved_l1": ttnn.L1_MEMORY_CONFIG,
    }[output_kind]

    output_tensor = ttnn.experimental.quasar.untilize(input_tensor, memory_config=output_memory_config)
    assert_equal(torch_input, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize("height", [127, 129])
@pytest.mark.parametrize(
    "output_kind, output_shard_height",
    [
        ("interleaved", None),
        ("height", "padded"),
        ("height", 160),
        ("width", None),
        ("block", None),
    ],
)
def test_quasar_untilize_nd_l1_unaligned_height(device, height, output_kind, output_shard_height):
    torch.manual_seed(0)
    tensor_shape = [4, height, 128]
    column = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    square = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([3, 96, 96]), grid=column, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )
    # distinct, bfloat16-exact values that differ between neighbouring rows
    b, r, c = torch.meshgrid(torch.arange(4), torch.arange(height), torch.arange(128), indexing="ij")
    torch_input = ((b * 137 + r * 7 + c) % 251 + 1).to(torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, spec=tensor_spec, device=device)

    # Untilize retains tile padding in the output.
    padded_height = input_tensor.padded_shape[-2]
    if output_kind == "interleaved":
        output_memory_config = ttnn.L1_MEMORY_CONFIG
    elif output_kind == "height":
        shard_height = padded_height if output_shard_height == "padded" else output_shard_height
        output_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(column, (shard_height, 128), ttnn.ShardOrientation.ROW_MAJOR),
        )
    elif output_kind == "width":
        output_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(column, (4 * padded_height, 32), ttnn.ShardOrientation.ROW_MAJOR),
        )
    else:
        output_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(square, (2 * padded_height, 64), ttnn.ShardOrientation.ROW_MAJOR),
        )

    output_tensor = ttnn.experimental.quasar.untilize(input_tensor, memory_config=output_memory_config)
    assert_equal(torch_input, ttnn.to_torch(output_tensor))
