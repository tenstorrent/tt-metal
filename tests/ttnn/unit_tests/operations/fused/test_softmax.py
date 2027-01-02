# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import os
import torch
import torch.nn.functional as F

import ttnn
from tests.ttnn.utils_for_testing import assert_numeric_metrics, assert_with_pcc, merge_gate_subset
from tt_py_test_utils_common.utility_functions import torch_random

TEST_PADDING_VALUE = -42

LARGE_SOFTMAX_NIGHTLY_SHAPES = [
    (1, 128, 128000, -1),
    (1, 32, 128000, -1),
    (1, 2048, 32000, -1),
    (1, 512, 32000, -1),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, h, w, dim",
    [
        (1, 32, 32000, -1),  # base case
        (1, 24, 42, -1),
    ],
)
def test_large_softmax(device, batch_size, h, w, dim):
    torch.manual_seed(0)

    torch_input_tensor = torch_random((batch_size, h, w), -1, 1, dtype=torch.bfloat16)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=dim, dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)

    input_tensor = ttnn.to_device(input_tensor, device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim=dim, numeric_stable=True)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.10,
        atol=0.04,
        frobenius_threshold=0.050,
    )


@pytest.mark.parametrize(
    "input_vector",
    [
        [100.0, 101.0],
        [100.0, 1000.0],
        [-100.0, -99.0],
        [-100.0, -101.0],
        [-1000.0, -100.0],
        [-100, -108, -99, -100, -101, -98],
    ],
)
@pytest.mark.parametrize("math_approx", [True, False])
@pytest.mark.parametrize("fp32_acc_en", [True, False])
def test_softmax_stable_neg_values(device, input_vector, math_approx, fp32_acc_en):
    torch.manual_seed(0)

    torch_input_tensor = torch.tensor([[[input_vector]]], dtype=torch.bfloat16)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=-1, dtype=torch.bfloat16)

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx,
        fp32_dest_acc_en=fp32_acc_en,
        packer_l1_acc=False,
    )

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim=-1, compute_kernel_config=compute_kernel_config, numeric_stable=True)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.040,
        atol=0.035,
        frobenius_threshold=0.035,
        ulp_threshold=10,
        check_ulp=True,
    )


def run_softmax_stable_with_program_cache(
    device, batch_size, h, w, skip_scale_mask, math_approx, fp32_acc_en, in_dtype
):
    torch.manual_seed(0)

    scale = 1.0
    attention_mask = torch.rand(batch_size, 1, 1, w)
    attention_mask = (attention_mask > 0.5).float()
    attention_mask = attention_mask.masked_fill(attention_mask == 0, torch.tensor(float("-inf"), dtype=torch.bfloat16))
    attention_mask = attention_mask.masked_fill(attention_mask == 1, 0)
    attention_mask_t = ttnn.from_torch(
        attention_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True
    )

    torch_input_tensor = torch_random((batch_size, 1, h, w), -1000, 1000, dtype=torch.bfloat16)
    if not skip_scale_mask:
        torch_output_tensor = torch_input_tensor * scale + attention_mask
    else:
        torch_output_tensor = torch_input_tensor
    torch_output_tensor = F.softmax(torch_output_tensor, dim=-1, dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True
    )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx,
        fp32_dest_acc_en=fp32_acc_en,
        packer_l1_acc=False,
    )

    with device.cache_entries_counter.measure():
        if not skip_scale_mask:
            output_tensor = ttnn.scale_mask_softmax(
                input_tensor, scale, attention_mask_t, compute_kernel_config=compute_kernel_config, numeric_stable=True
            )
        else:
            output_tensor = ttnn.softmax(
                input_tensor, dim=-1, compute_kernel_config=compute_kernel_config, numeric_stable=True
            )
    output_tensor = ttnn.to_torch(output_tensor)
    if in_dtype == ttnn.bfloat16:
        assert_numeric_metrics(
            torch_output_tensor,
            output_tensor,
            pcc_threshold=0.999,
            rtol=0.030,
            atol=0.020,
            frobenius_threshold=0.030,
        )
    else:
        assert_numeric_metrics(
            torch_output_tensor,
            output_tensor,
            pcc_threshold=0.999,
            rtol=0.120,
            atol=0.040,
            frobenius_threshold=0.032,
        )


@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("h", [32, 128])
@pytest.mark.parametrize("w", [1024, 1500])
@pytest.mark.parametrize("skip_scale_mask", [True, False])
@pytest.mark.parametrize("math_approx", [True, False])
@pytest.mark.parametrize("fp32_acc_en", [True, False])
@pytest.mark.parametrize("in_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_softmax_stable_with_program_cache(
    device, batch_size, h, w, skip_scale_mask, math_approx, fp32_acc_en, in_dtype
):
    for _ in range(2):
        run_softmax_stable_with_program_cache(
            device, batch_size, h, w, skip_scale_mask, math_approx, fp32_acc_en, in_dtype
        )
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.cache_entries_counter.total == 1


def run_softmax_sharded_stable(
    device, batch_size, num_heads, h, w, skip_scale_mask, math_approx, fp32_acc_en, in_dtype
):
    torch.manual_seed(0)

    grid_size = (batch_size, num_heads)

    scale = 1.0
    attention_mask = torch.rand(batch_size, 1, 1, w)
    attention_mask = (attention_mask > 0.5).float()
    attention_mask = attention_mask.masked_fill(attention_mask == 0, torch.tensor(float("-inf"), dtype=torch.bfloat16))
    attention_mask = attention_mask.masked_fill(attention_mask == 1, 0)
    attention_mask_t = ttnn.from_torch(attention_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    torch_input_tensor = torch_random((batch_size, num_heads, h, w), -1000, 1000, dtype=torch.bfloat16)
    if not skip_scale_mask:
        torch_output_tensor = torch_input_tensor * scale + attention_mask
    else:
        torch_output_tensor = torch_input_tensor
    torch_output_tensor = F.softmax(torch_output_tensor, dim=-1, dtype=torch.bfloat16)

    memory_config = ttnn.create_sharded_memory_config(
        torch_input_tensor.shape,
        core_grid=ttnn.CoreGrid(y=grid_size[1], x=grid_size[0]),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid_size,
        subblock_w=6 if not fp32_acc_en else 3,
        block_h=h // 32,
        block_w=w // 32,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx,
        fp32_dest_acc_en=fp32_acc_en,
        packer_l1_acc=False,
    )

    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )
    with device.cache_entries_counter.measure():
        if not skip_scale_mask:
            output_tensor = ttnn.scale_mask_softmax_in_place(
                input_tensor,
                scale,
                attention_mask_t,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                numeric_stable=True,
            )
        else:
            output_tensor = ttnn.scale_mask_softmax_in_place(
                input_tensor,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                numeric_stable=True,
            )
    output_tensor = ttnn.to_torch(output_tensor)

    if in_dtype == ttnn.bfloat8_b:
        assert_numeric_metrics(
            torch_output_tensor,
            output_tensor,
            pcc_threshold=0.999,
            rtol=0.400,
            atol=0.570,
            frobenius_threshold=0.035,
        )
    else:
        assert_numeric_metrics(
            torch_output_tensor,
            output_tensor,
            pcc_threshold=0.999,
            rtol=0.066,
            atol=0.043,
            frobenius_threshold=0.034,
        )


# Mask on: bf16 with approx off and fp32 acc on and off, plus bf8 with fp32 acc and approx on.
_SOFTMAX_SHARDED_STABLE_MERGE_GATE = {
    (False, False, True, ttnn.bfloat16),
    (False, False, False, ttnn.bfloat16),
    (False, True, True, ttnn.bfloat8_b),
}


@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("num_heads", [4])
@pytest.mark.parametrize("h", [384])
@pytest.mark.parametrize("w", [384])
@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "in_dtype": [ttnn.bfloat8_b, ttnn.bfloat16],
            "fp32_acc_en": [True, False],
            "math_approx": [True, False],
            "skip_scale_mask": [True, False],
        },
        keep=lambda skip_scale_mask, math_approx, fp32_acc_en, in_dtype: (
            (skip_scale_mask, math_approx, fp32_acc_en, in_dtype) in _SOFTMAX_SHARDED_STABLE_MERGE_GATE
        ),
    )
)
def test_softmax_sharded_stable_with_program_cache(
    device, batch_size, num_heads, h, w, skip_scale_mask, math_approx, fp32_acc_en, in_dtype
):
    for _ in range(2):
        run_softmax_sharded_stable(
            device, batch_size, num_heads, h, w, skip_scale_mask, math_approx, fp32_acc_en, in_dtype
        )
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.cache_entries_counter.total == 1


# The sharded compute kernel sizes its Dest blocks from subblock_w. It used to keep all subblock_w tiles
# live in Dest at once, so a value above the capacity of the compute config (8 tiles by default, 4 with
# fp32_dest_acc_en, 16 with dst_full_sync_en) ran to completion and returned wrong numbers, PCC 0.01 at 16
# on the default config. The kernel now clamps the block to the capacity and handles a tail block, so every
# value above capacity, and one that does not divide block_w, has to match torch. subblock_w = 0 is
# rejected on the host, because the mask branch of validation takes block_w % subblock_w.
@pytest.mark.parametrize(
    "fp32_acc_en, dst_full_sync_en, subblock_w",
    [
        (False, False, 0),
        (False, False, 8),
        (False, False, 16),
        (False, False, 6),
        (True, False, 4),
        (True, False, 8),
        (False, True, 16),
    ],
)
def test_softmax_sharded_subblock_w_dest_capacity(device, expect_error, fp32_acc_en, dst_full_sync_en, subblock_w):
    torch.manual_seed(0)
    grid_size = (8, 4)
    batch_size, num_heads, h, w = 8, 4, 128, 512

    torch_input_tensor = torch_random((batch_size, num_heads, h, w), -10, 10, dtype=torch.bfloat16)
    memory_config = ttnn.create_sharded_memory_config(
        torch_input_tensor.shape,
        core_grid=ttnn.CoreGrid(y=grid_size[1], x=grid_size[0]),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid_size,
        subblock_w=subblock_w,
        block_h=batch_size * num_heads * h // 32 // (grid_size[0] * grid_size[1]),
        block_w=w // 32,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32_acc_en,
        packer_l1_acc=False,
        dst_full_sync_en=dst_full_sync_en,
    )
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    if subblock_w == 0:
        with expect_error(RuntimeError, "subblock_w must be greater than 0"):
            ttnn.softmax_in_place(
                input_tensor, program_config=program_config, compute_kernel_config=compute_kernel_config
            )
        return

    output_tensor = ttnn.softmax_in_place(
        input_tensor, program_config=program_config, compute_kernel_config=compute_kernel_config
    )
    torch_output_tensor = F.softmax(torch_input_tensor.float(), dim=-1)
    assert_with_pcc(torch_output_tensor, ttnn.to_torch(output_tensor).float(), 0.999)


# subblock_w = 0 with a mask present used to reach `block_w % subblock_w` in the mask branch of
# validate_on_program_cache_miss, which is a modulo by zero, before any check on subblock_w itself
# ran. The zero check is hoisted ahead of both branches, so this path raises like the unmasked one.
def test_softmax_sharded_masked_subblock_w_zero(device, expect_error):
    torch.manual_seed(0)
    grid_size = (8, 4)
    batch_size, num_heads, h, w = 8, 4, 128, 512

    torch_input_tensor = torch_random((batch_size, num_heads, h, w), -10, 10, dtype=torch.bfloat16)
    attention_mask = torch.zeros(batch_size, 1, 1, w, dtype=torch.bfloat16)
    attention_mask_t = ttnn.from_torch(attention_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    memory_config = ttnn.create_sharded_memory_config(
        torch_input_tensor.shape,
        core_grid=ttnn.CoreGrid(y=grid_size[1], x=grid_size[0]),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid_size,
        subblock_w=0,
        block_h=batch_size * num_heads * h // 32 // (grid_size[0] * grid_size[1]),
        block_w=w // 32,
    )
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    with expect_error(RuntimeError, "subblock_w must be greater than 0"):
        ttnn.scale_mask_softmax_in_place(input_tensor, 1.0, attention_mask_t, program_config=program_config)


def _offset_shard_grid(start, grid_size, ranges):
    """A grid_size block of cores at `start`, as one range or one range per row; the buffer places shards range by
    range, so the two give different shard orders under COL_MAJOR."""
    x0, y0 = start
    rows = [(y0, y0 + grid_size[1] - 1)] if ranges == "one" else [(y, y) for y in range(y0, y0 + grid_size[1])]
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(x0, ya), ttnn.CoreCoord(x0 + grid_size[0] - 1, yb)) for ya, yb in rows}
    )


def _assert_every_shard_matches(expected, actual, num_shards):
    """Each shard's rows must be finite and match, so a shard left with its input or scaled wrongly fails."""
    expected = expected.float().reshape(num_shards, -1, expected.shape[-1])
    actual = actual.float().reshape(num_shards, -1, actual.shape[-1])
    for shard in range(num_shards):
        assert torch.isfinite(actual[shard]).all(), f"shard {shard} has non-finite values"
        assert_with_pcc(expected[shard], actual[shard], 0.999)
        max_error = (actual[shard] - expected[shard]).abs().max()
        assert max_error < 3e-2, f"shard {shard}: max abs error {max_error}"


# Shard grids at and away from core (0, 0). Each core holds one batch, so a kernel on the wrong core or a mask from
# the wrong batch shows up in that batch's rows.
@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "ranges": ["one", "per_row"],
            "masked": [False, True],
            "orientation": [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR],
            "start": [(0, 0), (1, 0), (0, 1)],
        },
        # With a mask a batch read from the wrong shard shows up; one range under COL_MAJOR checks the orientation,
        # per_row under COL_MAJOR the range-by-range order
        keep=lambda ranges, masked, orientation, start: masked,
    )
)
def test_softmax_sharded_offset_grid(device, ranges, masked, orientation, start):
    torch.manual_seed(0)
    grid_size = (2, 2)
    batch_size, h, w = grid_size[0] * grid_size[1], 32, 256
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_offset_shard_grid(start, grid_size, ranges), [h, w], orientation),
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid_size, subblock_w=4, block_h=h // 32, block_w=w // 32
    )

    torch_input_tensor = torch_random((batch_size, 1, h, w), -10, 10, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )
    if masked:
        attention_mask = torch_random((batch_size, 1, 1, w), -10, 0, dtype=torch.bfloat16)
        attention_mask_t = ttnn.from_torch(attention_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.scale_mask_softmax_in_place(
            input_tensor, 0.5, attention_mask_t, program_config=program_config
        )
        torch_output_tensor = torch.softmax(torch_input_tensor.float() * 0.5 + attention_mask.float(), dim=-1)
    else:
        output_tensor = ttnn.softmax_in_place(input_tensor, program_config=program_config)
        torch_output_tensor = torch.softmax(torch_input_tensor.float(), dim=-1)

    _assert_every_shard_matches(torch_output_tensor, ttnn.to_torch(output_tensor), batch_size)


# The other mask paths on offset grids, each run twice on fresh values to check that the cached program is reused
# and still correct: a causal mask in DRAM and one resident on the input's grid (two tile rows per shard), and a
# [B, 1, 1, W] mask with two cores per batch, where the mask moves to the next batch every second core.
@pytest.mark.parametrize("mask", ["causal_interleaved", "causal_sharded", "two_cores_per_batch"])
@pytest.mark.parametrize("orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("start", [(1, 0), (0, 1)])
def test_softmax_sharded_offset_grid_mask_paths(device, start, orientation, mask):
    torch.manual_seed(0)
    grid_size = (2, 2)
    batch, heads, h = (2, 2, 32) if mask == "two_cores_per_batch" else (4, 1, 64)
    w = 256
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_offset_shard_grid(start, grid_size, "one"), [h, w], orientation),
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid_size, subblock_w=4, block_h=h // 32, block_w=w // 32
    )
    mask_shape = (batch, 1, 1, w) if mask == "two_cores_per_batch" else (batch, 1, h, w)
    mask_memory_config = memory_config if mask == "causal_sharded" else ttnn.DRAM_MEMORY_CONFIG

    entries = []
    for _ in range(2):
        torch_input_tensor = torch_random((batch, heads, h, w), -10, 10, dtype=torch.bfloat16)
        attention_mask = torch_random(mask_shape, -10, 0, dtype=torch.bfloat16)
        input_tensor = ttnn.from_torch(
            torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )
        attention_mask_t = ttnn.from_torch(
            attention_mask,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mask_memory_config,
        )
        output_tensor = ttnn.scale_mask_softmax_in_place(
            input_tensor,
            0.5,
            attention_mask_t,
            program_config=program_config,
            is_causal_mask=mask != "two_cores_per_batch",
        )
        torch_output_tensor = torch.softmax(torch_input_tensor.float() * 0.5 + attention_mask.float(), dim=-1)
        _assert_every_shard_matches(torch_output_tensor, ttnn.to_torch(output_tensor), batch * heads)
        entries.append(device.num_program_cache_entries())
    assert entries[1] == entries[0], f"second call built a new program: cache entries {entries}"


@pytest.mark.merge_gate
@pytest.mark.parametrize("batch_size", [1, 16])
@pytest.mark.parametrize("h", [24, 32, 64])
@pytest.mark.parametrize("w", [42, 32, 64])
@pytest.mark.parametrize("dim", [-1, -2, -3])
def test_softmax(device, batch_size, h, w, dim):
    torch.manual_seed(0)

    torch_input_tensor = torch_random((batch_size, h, w), -1, 1, dtype=torch.bfloat16)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=dim, dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)

    input_tensor = ttnn.to_device(input_tensor, device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim=dim)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    dim_size = torch_output_tensor.shape[dim]
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.998,
        rtol=0.088,
        atol=0.009,
        frobenius_threshold=0.030,
        # PCC undefined when softmax axis has size 1 (constant output).
        check_pcc=(dim_size > 1),
    )


# Not in the Merge Gate: fails sporadically on wh_n150, see #58082.
# @pytest.mark.merge_gate
def test_softmax_with_3D(device):
    torch.manual_seed(0)
    torch_input_tensor = torch_random((8, 1500, 1500), -10, 10, dtype=torch.bfloat16)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=-1, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim=-1)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.158,
        atol=0.010,
        frobenius_threshold=0.028,
    )


def test_softmax_with_padded_tile_layout(device):
    torch.manual_seed(0)
    torch_input_tensor = torch_random((8, 2, 2), -10, 10, dtype=torch.bfloat16)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=-1, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_layout(input_tensor, ttnn.TILE_LAYOUT)
    input_tensor = ttnn.to_device(input_tensor, device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim=-1)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.044,
        atol=0.043,
        frobenius_threshold=0.035,
        ulp_threshold=10,
        check_ulp=True,
    )


def test_softmax_with_padded_tile_layout_large(device):
    torch.manual_seed(0)
    torch_input_tensor = torch_random((8, 100, 1200), -10, 10, dtype=torch.bfloat16)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=-1, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_layout(input_tensor, ttnn.TILE_LAYOUT)
    input_tensor = ttnn.to_device(input_tensor, device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim=-1)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.148,
        atol=0.010,
        frobenius_threshold=0.034,
    )


@pytest.mark.skip(reason="#4629: softmax pcc at 0.948 when comparing to torch")
def test_specific_tensor_combination(device):
    current_dir = os.path.dirname(os.path.realpath(__file__))
    tensor_file = os.path.join(current_dir, "softmax_weights.pt")
    torch_input_tensor = torch.load(tensor_file)

    torch_output_tensor = torch.softmax(torch_input_tensor, -1)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.softmax(input_tensor, -1)
    output = ttnn.from_device(output)
    output = ttnn.to_torch(output)

    assert len(output.shape) == len(torch_output_tensor.shape)
    assert output.shape == torch_output_tensor.shape
    assert_numeric_metrics(
        torch_output_tensor,
        output,
        pcc_threshold=0.999,
        rtol=0.015,
        atol=0.012,
        frobenius_threshold=0.012,
    )


# Every dim other than the last two runs the same general-C factory whatever the size. Sanity runs dim=-5 on a
# small input; the (32, 32, 32, 32, 32) input runs nightly (#62486).
SOFTMAX_5D_CASES = [
    ((1, 3, 56, 56, 3), -1),
    ((3, 5, 63, 56, 33), -2),
    ((7, 2, 56, 67, 31), -3),
    ((4, 9, 6, 86, 13), -4),
    ((5, 3, 6, 56, 33), -5),
    ((32, 32, 32, 32, 32), -5),
]
SOFTMAX_5D_NIGHTLY_CASES = [((32, 32, 32, 32, 32), -5)]


@pytest.mark.parametrize("input_shape, dim", [c for c in SOFTMAX_5D_CASES if c not in SOFTMAX_5D_NIGHTLY_CASES])
def test_5d_softmax(device, input_shape, dim):
    torch.manual_seed(0)
    torch_input_tensor = torch.rand(input_shape, dtype=torch.float32)
    torch_output_tensor = torch.softmax(torch_input_tensor, dim)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.softmax(input_tensor, dim)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.061,
        atol=0.023,
        frobenius_threshold=0.019,
    )


@pytest.mark.parametrize("input_shape", [(16, 7, 7), (16, 24, 42)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("dlayout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dim", [-1])
@pytest.mark.parametrize("numeric_stable", [True])
@pytest.mark.parametrize(
    "fill_value",
    [
        -338953138925153547590470800371487866880.00000,  # 7E,7M
        -337623910929368631717566993311207522304.00000,  # 7E,6M
        -329648542954659136480144150949525454848.00000,  # 7E,4M
        -297747071055821155530452781502797185024.00000,  # 7E,2M
        -255211775190703847597530955573826158592.00000,  # 7E,1M
        -170141183460469231731687303715884105728.00000,  # 7E,0M
        -84738284731288386897617700092871966720.00000,  # 6E,7M
        -42535295865117307932921825928971026432.00000,  # 6E,0M
    ],
)
def test_large_fill_softmax(device, input_shape, dtype, dlayout, dim, numeric_stable, fill_value):
    """
    Test softmax with specific fill values.
    This test is designed to check the stability of the softmax operation
    when using specific fill values that may cause overflow or underflow.
    Addresses bug #19781.
    """
    torch_input_tensor = torch.full(
        size=input_shape, fill_value=fill_value, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    )
    torch_output_tensor = torch.softmax(torch_input_tensor, dim)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=dlayout, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.softmax(input_tensor, dim, numeric_stable=numeric_stable)
    output_tensor = ttnn.to_torch(output_tensor)

    assert len(output_tensor.shape) == len(torch_output_tensor.shape)
    assert output_tensor.shape == torch_output_tensor.shape

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        rtol=0.008,
        atol=0.002,
        frobenius_threshold=0.008,
        check_pcc=False,
    )


def test_softmax_sd(device):
    torch.manual_seed(0)
    shape = (1, 16, 256, 256)

    input = torch.randn(shape, dtype=torch.bfloat16).float() * 10

    out_torch = ttnn.softmax_in_place.golden_function(input)

    softmax_program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(8, 8),
        subblock_w=1,
        block_h=2,
        block_w=8,
    )

    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))}),
            [64, 256],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    input = ttnn.from_torch(input, device=device, layout=ttnn.Layout.TILE, memory_config=mem_config)

    out = ttnn.softmax_in_place(
        input,
        program_config=softmax_program_config,
    )

    assert_numeric_metrics(
        out_torch,
        ttnn.to_torch(out),
        pcc_threshold=0.999,
        rtol=0.330,
        atol=0.086,
        frobenius_threshold=0.025,
    )


@pytest.mark.parametrize(
    "shape, dim, dtype",
    [
        ([32, 32], -1, [torch.bfloat16, ttnn.bfloat16]),
        ([32, 32], -1, [torch.float32, ttnn.float32]),
        ([32, 32], 0, [torch.bfloat16, ttnn.bfloat16]),
        ([32, 32], 0, [torch.float32, ttnn.float32]),
        ([32, 32, 32, 32], -1, [torch.bfloat16, ttnn.bfloat16]),
        ([32, 32, 32, 32], -1, [torch.float32, ttnn.float32]),
        ([32, 32, 32, 32], -2, [torch.bfloat16, ttnn.bfloat16]),
        ([32, 32, 32, 32], -2, [torch.float32, ttnn.float32]),
        ([32, 32, 32, 32], -3, [torch.bfloat16, ttnn.bfloat16]),
        ([32, 32, 32, 32], -3, [torch.float32, ttnn.float32]),
        (
            [23, 42],
            -1,
            [torch.bfloat16, ttnn.bfloat16],
        ),
    ],
)
def test_softmax_dtypes(device, shape, dim, dtype):
    torch.manual_seed(0)

    torch_dtype, ttnn_dtype = dtype

    torch_tensor = torch.rand(shape, dtype=torch_dtype)
    ttnn_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn_dtype)
    ttnn_tensor = ttnn.fill_implicit_tile_padding(ttnn_tensor, TEST_PADDING_VALUE)

    torch_output = torch.softmax(
        torch_tensor,
        dim=dim,
    )
    ttnn_output = ttnn.softmax(ttnn_tensor, dim=dim)
    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.997,
        rtol=0.063,
        atol=0.003,
        frobenius_threshold=0.021,
    )


@pytest.mark.parametrize(
    "shape, dim, dtype",
    [
        ([32, 32], -1, [torch.bfloat16, ttnn.bfloat8_b]),  # GeneralW path (rank!=4)
        ([32, 32, 32, 32], 0, [torch.bfloat16, ttnn.bfloat8_b]),  # GeneralCLarge path
        ([32, 32, 32, 32], 1, [torch.bfloat16, ttnn.bfloat8_b]),  # GeneralCLarge path
        ([32, 32, 32, 32], 3, [torch.bfloat16, ttnn.bfloat8_b]),  # AttentionOptimized path
        ([32, 32], 0, [torch.bfloat16, ttnn.bfloat8_b]),  # GeneralH path (issue #32934)
        ([32, 32, 32, 32], 2, [torch.bfloat16, ttnn.bfloat8_b]),  # GeneralH path (issue #32934)
        (
            [1, 1, 32, 32, 32],
            -1,
            [torch.bfloat16, ttnn.bfloat8_b],
        ),  # GeneralW path (rank>4 bypasses AttentionOptimized)
        ([1, 1, 32, 32, 32], 3, [torch.bfloat16, ttnn.bfloat8_b]),  # GeneralH path via rank>4
        ([23, 42], -1, [torch.bfloat16, ttnn.bfloat16]),
    ],
)
def test_softmax_bfloat8_dims(device, shape, dim, dtype):
    """Regression test for issue #32934: softmax bfloat8 fails for certain dims (output all zeros)."""
    torch.manual_seed(0)

    torch_dtype, ttnn_dtype = dtype

    torch_tensor = torch.rand(shape, dtype=torch_dtype)
    ttnn_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn_dtype)
    ttnn_tensor = ttnn.fill_implicit_tile_padding(ttnn_tensor, TEST_PADDING_VALUE)

    torch_output = torch.softmax(
        torch_tensor,
        dim=dim,
    )
    ttnn_output = ttnn.softmax(ttnn_tensor, dim=dim)
    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.996,
        rtol=0.088,
        atol=0.009,
        frobenius_threshold=0.060,
    )


@pytest.mark.parametrize(
    "fp32_acc_en, math_approx_mode, expected_ulp, numeric_stable",
    [
        (True, False, 3, False),
        (True, False, 3, True),
        (False, True, 11, False),
        (False, True, 13, True),
        (True, True, 9, False),
        (True, True, 9, True),
        (False, False, 7, False),
        (False, False, 7, True),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1, 16384, 256)])
def test_softmax_accuracy(device, shape, fp32_acc_en, math_approx_mode, expected_ulp, numeric_stable):
    torch.manual_seed(0)

    # Reference output
    torch_tensor = torch.rand(shape, dtype=torch.bfloat16)
    torch_output = torch.ops.aten._softmax.default(torch_tensor, dim=-1, half_to_float=False)

    # TTNN Softmax
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx_mode,
        fp32_dest_acc_en=fp32_acc_en,
        packer_l1_acc=True,
    )

    ttnn_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_output = ttnn.softmax(
        ttnn_tensor, dim=-1, compute_kernel_config=compute_kernel_config, numeric_stable=numeric_stable
    )

    output_torch = ttnn_output.cpu().to_torch()
    assert_numeric_metrics(
        torch_output,
        output_torch,
        pcc_threshold=0.997,
        rtol=0.080,
        atol=0.001,
        frobenius_threshold=0.022,
        ulp_threshold=expected_ulp,
        check_ulp=True,
    )


def _softmax_fp32(device, variant, x, compute_kernel_config, numeric_stable=True, **kwargs):
    """Runs one FP32 softmax variant; returns (device output, fp64 reference)."""
    scale = 0.125
    W = x.shape[-1]
    if variant.startswith("softmax"):
        out = ttnn.softmax(
            ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device),
            dim=-1,
            numeric_stable=numeric_stable,
            compute_kernel_config=compute_kernel_config,
            **kwargs,
        )
        return ttnn.to_torch(out).double(), torch.softmax(x.double(), dim=-1)
    if variant == "causal":
        mask = torch.triu(torch.full(x.shape, float("-inf")), diagonal=1)
    else:
        # identical rows: the 32-row mask is broadcast over H
        mask = torch.zeros(1, 1, 1, W)
        mask[torch.rand_like(mask) < 0.2] = float("-inf")
        mask = mask.expand(x.shape[0], 1, 32, W).contiguous()
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    tm = ttnn.from_torch(mask, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)
    if variant == "causal":
        out = ttnn.scale_mask_softmax_in_place(
            tx,
            scale,
            tm,
            is_causal_mask=True,
            numeric_stable=numeric_stable,
            compute_kernel_config=compute_kernel_config,
            **kwargs,
        )
    else:
        out = ttnn.scale_mask_softmax(
            tx, scale, tm, numeric_stable=numeric_stable, compute_kernel_config=compute_kernel_config, **kwargs
        )
        mask = mask[:, :, :1, :]
    return ttnn.to_torch(out).double(), torch.softmax(x.double() * scale + mask.double(), dim=-1)


def _fp32_config(device, approx=False, fp32_dest_acc_en=True):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=False,
    )


def _fp32_tol(fast_and_approximate_mode):
    # The fast mode sums and normalizes through TF32, a floor that does not grow with the shift.
    return 2e-3 if fast_and_approximate_mode else 1e-6


def _skip_fp32_sfpu_on_quasar(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("ttnn.softmax computes FLOAT32 on the FPU on Quasar")


# Through the FPU's TF32 source registers the error grows with the shift (about 3e-2 at 4096 for W=1024).
@pytest.mark.parametrize(
    "variant, W",
    [
        ("softmax", 1024),
        ("softmax_padded", 1000),
        ("scale_mask", 1024),
        ("scale_mask_padded", 1000),
        ("causal", 1024),
        # rows too wide for L1: the large-row kernel
        ("softmax", 16384),
        ("softmax_padded", 16000),
        ("scale_mask", 16384),
        ("scale_mask_padded", 16000),
        ("causal", 16384),
    ],
)
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_softmax_fp32_shift_invariant(device, variant, W, fast_and_approximate_mode):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, W) + 4096.0
    out, ref = _softmax_fp32(
        device, variant, x, _fp32_config(device), fast_and_approximate_mode=fast_and_approximate_mode
    )
    assert (out - ref).abs().max().item() < _fp32_tol(fast_and_approximate_mode)


# Without the max subtraction exp(x) overflows FP32 past x ~ 88, so the shift stays small.
@pytest.mark.parametrize(
    "variant, W",
    [("softmax", 1024), ("softmax_padded", 1000), ("scale_mask_padded", 1000), ("causal", 1024), ("causal", 16384)],
)
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_softmax_fp32_not_numeric_stable(device, variant, W, fast_and_approximate_mode):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, W) + 64.0
    out, ref = _softmax_fp32(
        device,
        variant,
        x,
        _fp32_config(device),
        numeric_stable=False,
        fast_and_approximate_mode=fast_and_approximate_mode,
    )
    assert (out - ref).abs().max().item() < _fp32_tol(fast_and_approximate_mode)


# -4096 checks that padded H rows stay out of the max; at 131072 a TF32-truncated max overflows the exp.
_GENERAL_DIM_CASES = [
    ((2, 3, 4, 64, 1000), -1),  # rank 5, W
    ((2, 3, 4, 500, 64), -2),  # rank 5, H
    ((1, 2, 500, 40), -2),  # small H kernel, padded H and W
    ((1, 1, 1000, 40), -2),  # large H kernel, padded H and W
    ((3, 50, 30, 40), 1),  # C, padded H and W
    ((50, 3, 30, 40), 0),  # N
    ((2, 3, 4, 64, 64), 0),  # rank 5, outer dim
]


@pytest.mark.parametrize("shape, dim", _GENERAL_DIM_CASES)
@pytest.mark.parametrize("shift", [-4096.0, 131072.0])
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_softmax_fp32_general_dims_shift_invariant(device, shape, dim, shift, fast_and_approximate_mode):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    x = torch.randn(shape) + shift
    out = ttnn.softmax(
        ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device),
        dim=dim,
        compute_kernel_config=_fp32_config(device),
        fast_and_approximate_mode=fast_and_approximate_mode,
    )
    ref = torch.softmax(x.double(), dim=dim)
    assert (ttnn.to_torch(out).double() - ref).abs().max().item() < _fp32_tol(fast_and_approximate_mode)


# Large H kernel with several column groups per core; each column max sits only in the last H tile, 200 above the
# rest, so a wrong max overflows the exp.
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_softmax_fp32_large_h_many_columns(device, fast_and_approximate_mode):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    x = torch.randn(1, 1, 1000, 5120)
    x[..., 995, :] += 200.0
    out = ttnn.softmax(
        ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device),
        dim=-2,
        compute_kernel_config=_fp32_config(device),
        fast_and_approximate_mode=fast_and_approximate_mode,
    )
    ref = torch.softmax(x.double(), dim=-2)
    assert (ttnn.to_torch(out).double() - ref).abs().max().item() < _fp32_tol(fast_and_approximate_mode)


# No compute config: FP32 input defaults to an FP32 Dest. Logits near 2**17 one 1/32 step apart, which TF32 rounds away.
def test_softmax_fp32_large_logits_default_config(device):
    _skip_fp32_sfpu_on_quasar(device)
    r = torch.arange(32).reshape(32, 1)
    c = torch.arange(32).reshape(1, 32)
    x = (131072.0 + ((r % 4) + c) / 32.0).reshape(1, 1, 32, 32)
    out, ref = _softmax_fp32(device, "softmax", x, None)
    assert (out - ref).abs().max().item() < 1e-6


# Approximate exp sets the error floor.
def test_softmax_fp32_approx(device):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 1024) + 4096.0
    out, ref = _softmax_fp32(device, "softmax", x, _fp32_config(device, approx=True))
    assert (out - ref).abs().max().item() < 5e-3


# Without the max subtraction the shift stays small, as in test_softmax_fp32_not_numeric_stable.
@pytest.mark.parametrize("numeric_stable, shift", [(True, 4096.0), (False, 64.0)], ids=lambda v: str(v))
@pytest.mark.parametrize("mask_kind", ["none", "row", "causal", "causal_sharded"])
@pytest.mark.parametrize("W", [512, 1000])
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_softmax_sharded_fp32_shift_invariant(device, W, mask_kind, numeric_stable, shift, fast_and_approximate_mode):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    H, Wp, scale = 64, (W + 31) // 32 * 32, 0.125
    x = torch.randn(1, 1, H, W) + shift
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [H, Wp], ttnn.ShardOrientation.ROW_MAJOR),
    )
    kwargs = dict(
        program_config=ttnn.SoftmaxShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(1, 1), subblock_w=1, block_h=H // 32, block_w=Wp // 32
        ),
        compute_kernel_config=_fp32_config(device),
        numeric_stable=numeric_stable,
        fast_and_approximate_mode=fast_and_approximate_mode,
    )
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=shard_config)
    if mask_kind == "none":
        out = ttnn.softmax_in_place(tx, **kwargs)
        ref = torch.softmax(x.double(), dim=-1)
    else:
        if mask_kind == "row":
            mask = torch.zeros(1, 1, 1, W)
            mask[torch.rand_like(mask) < 0.2] = float("-inf")
        else:
            mask = torch.triu(torch.full((1, 1, H, W), float("-inf")), diagonal=1)
        tm = ttnn.from_torch(
            mask,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=shard_config if mask_kind == "causal_sharded" else ttnn.DRAM_MEMORY_CONFIG,
            preserve_nan_values=True,
        )
        out = ttnn.scale_mask_softmax_in_place(tx, scale, tm, is_causal_mask=mask_kind != "row", **kwargs)
        ref = torch.softmax(x.double() * scale + mask.double(), dim=-1)
    out = ttnn.to_torch(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)).double()
    assert (out - ref).abs().max().item() < _fp32_tol(fast_and_approximate_mode)


def test_softmax_fp32_without_fp32_dest(device, expect_error):
    _skip_fp32_sfpu_on_quasar(device)
    tx = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "requires fp32_dest_acc_en"):
        ttnn.softmax(tx, dim=-1, compute_kernel_config=_fp32_config(device, fp32_dest_acc_en=False))


def test_softmax_fp32_fast_and_approximate_mode_program_cache(device):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    tx = ttnn.from_torch(
        torch.randn(1, 1, 64, 1024) + 4096.0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    outs = []
    for fast in (False, True):
        entries = device.num_program_cache_entries()
        out = ttnn.softmax(tx, dim=-1, compute_kernel_config=_fp32_config(device), fast_and_approximate_mode=fast)
        outs.append(ttnn.to_torch(out))
        assert device.num_program_cache_entries() == entries + 1
    assert not torch.equal(outs[0], outs[1])


def test_softmax_bf16_fast_and_approximate_mode_shares_program(device):
    tx = ttnn.from_torch(torch.randn(1, 1, 64, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.softmax(tx, dim=-1)
    entries = device.num_program_cache_entries()
    ttnn.softmax(tx, dim=-1, fast_and_approximate_mode=True)
    assert device.num_program_cache_entries() == entries


# The FP32 W softmax folds rank 5 into 4D on the device; the caller still gets the input's shape.
def test_attention_softmax_fp32_rank5_keeps_shape(device):
    _skip_fp32_sfpu_on_quasar(device)
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, 64, 96)
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.transformer.attention_softmax(tx, head_size=None, attention_mask=None)
    assert tuple(out.shape) == tuple(x.shape)
    assert (ttnn.to_torch(out).double() - torch.softmax(x.double(), dim=-1)).abs().max().item() < 1e-6


@pytest.mark.parametrize(
    "Wt",
    [
        193,  # block_size=1
        194,  # block_size=2
        195,  # block_size=3
        196,  # block_size=4
    ],
)
def test_softmax_large_kernel_block_size(device, Wt):
    """Large tensors trigger a large-kernel code path that caps CB sizes.
    The capped size must be rounded to a multiple of block_size.
    Regression test for block_size values that do not evenly divide 80.
    """
    torch.manual_seed(0)

    W = Wt * 32
    shape = (1, 1, 32, W)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = F.softmax(torch_input, dim=-1, dtype=torch.bfloat16)

    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
    )

    ttnn_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_output = ttnn.softmax(ttnn_input, dim=-1, compute_kernel_config=compute_config, numeric_stable=True)
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.999,
        rtol=0.053,
        atol=0.001,
        frobenius_threshold=0.021,
        ulp_threshold=10,
        check_ulp=True,
    )


def _run_softmax_non_divisible_width(device, Wt, fp32_acc_en, numeric_stable):
    torch.manual_seed(0)

    W = Wt * 32
    shape = (1, 1, 64, W)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = F.softmax(torch_input, dim=-1, dtype=torch.bfloat16)

    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32_acc_en,
    )

    ttnn_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_output = ttnn.softmax(ttnn_input, dim=-1, compute_kernel_config=compute_config, numeric_stable=numeric_stable)
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.999,
        rtol=0.09,
        atol=0.01,
        frobenius_threshold=0.05,
    )


@pytest.mark.parametrize(
    "Wt",
    [
        5,
        7,
        11,
        13,
        47,
    ],
)
@pytest.mark.parametrize("fp32_acc_en", [True, False])
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_softmax_non_divisible_width(device, Wt, fp32_acc_en, numeric_stable):
    _run_softmax_non_divisible_width(device, Wt, fp32_acc_en, numeric_stable)


@pytest.mark.parametrize(
    "Wt",
    [
        # Wide enough for the large-kernel path; Wt % 80 (capped CB length) is not a
        # multiple of block_size either.
        637,
        703,
        1001,
    ],
)
def test_softmax_large_non_divisible_width(device, Wt):
    _run_softmax_non_divisible_width(device, Wt, fp32_acc_en=True, numeric_stable=True)


# broadcast mask: batch * Ht = 128 tile rows, so every core gets more than one row
_SCALE_MASK_UNPADDED_CASES = [
    (64, False, 5, 0),
    (64, False, 7, 0),
    (64, False, 13, 0),
    (64, False, 47, 0),
    # causal mask: re-read for every row rather than once per batch, square Wt*32 mask
    (16, True, 5, 0),
    (16, True, 7, 0),
    (16, True, 13, 0),
    # wide enough to select the streaming large kernel, which pads c_4 per pass; the other large-kernel
    # cases are in SCALE_MASK_SOFTMAX_NON_DIVISIBLE_WIDTH_NIGHTLY_CASES
    (1, False, 637, 0),
]
# W not a multiple of 32: the mask's zero tile padding must not reach the row sum
_SCALE_MASK_PADDED_CASES = [
    (64, False, 1, 15),
    (64, False, 4, 30),
    (64, False, 7, 15),
    (16, True, 2, 15),
    (16, True, 4, 30),
]
SCALE_MASK_SOFTMAX_NON_DIVISIBLE_WIDTH_CASES = _SCALE_MASK_UNPADDED_CASES + _SCALE_MASK_PADDED_CASES

# Large-kernel masked cases that run nightly only (tests/ttnn/nightly/unit_tests/operations/fused/test_softmax.py):
# the Wt=637 pad=15 one is 2.5 min on the simulator (#62486).
SCALE_MASK_SOFTMAX_NON_DIVISIBLE_WIDTH_NIGHTLY_CASES = [
    (1, False, 1001, 0),
    # large kernel with a mask and a padded last tile
    (1, False, 637, 15),
]


# Unpadded rows with fp32 acc and numeric stable on, plus causal Wt=13 with both off.
@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "numeric_stable": [True, False],
            "fp32_acc_en": [True, False],
            "batch, causal, Wt, pad": SCALE_MASK_SOFTMAX_NON_DIVISIBLE_WIDTH_CASES,
        },
        keep=lambda batch, causal, Wt, pad, fp32_acc_en, numeric_stable: (
            ((batch, causal, Wt, pad) in _SCALE_MASK_UNPADDED_CASES and fp32_acc_en and numeric_stable)
            or ((batch, causal, Wt, pad, fp32_acc_en, numeric_stable) == (16, True, 13, 0, False, False))
        ),
    )
)
def test_scale_mask_softmax_non_divisible_width(device, batch, causal, Wt, pad, fp32_acc_en, numeric_stable):
    """Issue #39050: the fused scale/mask path streams the attention mask (c_4) in blocks of the
    fixed block_size. Its CB is sized round_up(Wt, block_size), so a row of Wt tiles leaves the fifo
    mid-cycle and a missing realignment shows up as a wrapped mask read on a later row."""
    torch.manual_seed(0)

    W = Wt * 32 - pad
    scale = 0.75
    mask_shape = (batch, 1, W, W) if causal else (batch, 1, 32, W)

    torch_input = torch.randn((batch, 1, W if causal else 64, W), dtype=torch.bfloat16)
    attention_mask = torch.zeros(mask_shape, dtype=torch.bfloat16)
    attention_mask[torch.rand_like(attention_mask, dtype=torch.float32) < 0.2] = float("-inf")

    # a broadcast mask only contributes its first row to every input row
    golden_mask = attention_mask if causal else attention_mask[:, :, :1, :]
    torch_output = F.softmax(torch_input * scale + golden_mask, dim=-1, dtype=torch.bfloat16)

    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32_acc_en,
    )

    ttnn_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)
    ttnn_mask = ttnn.from_torch(attention_mask, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)
    if causal:
        # scale_mask_softmax rejects a square mask; the causal path is reachable in place only
        ttnn_output = ttnn.scale_mask_softmax_in_place(
            ttnn_input,
            scale,
            ttnn_mask,
            is_causal_mask=True,
            compute_kernel_config=compute_config,
            numeric_stable=numeric_stable,
        )
    else:
        ttnn_output = ttnn.scale_mask_softmax(
            ttnn_input,
            scale,
            ttnn_mask,
            compute_kernel_config=compute_config,
            numeric_stable=numeric_stable,
        )
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.999,
        rtol=0.09,
        atol=0.01,
        frobenius_threshold=0.05,
    )


# Any row too wide for L1 selects the large kernel: Wt = 256 already does (see
# test_scale_mask_softmax_causal_mask_height_differs_from_width). Sanity runs Wt = 256; the original
# Wt = 637 runs nightly (#62486).
CAUSAL_LARGE_KERNEL_WTS = [256, 637]
CAUSAL_LARGE_KERNEL_SANITY_WTS = [256]


@pytest.mark.parametrize("Wt", CAUSAL_LARGE_KERNEL_SANITY_WTS)
def test_scale_mask_softmax_causal_large_kernel(device, Wt):
    # #51231: the large-kernel reader must read each row's own causal mask row, not row 0's.
    # A wide row (Wt tiles) selects the large kernel; 256 tile-rows give every core 2+ rows to expose a stale mask.
    torch.manual_seed(0)
    shape = (1, 1, 256 * 32, Wt * 32)
    scale = 0.75
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    attention_mask = torch.zeros(shape, dtype=torch.bfloat16)
    attention_mask[torch.rand_like(attention_mask, dtype=torch.float32) < 0.2] = float("-inf")
    torch_output = F.softmax(torch_input * scale + attention_mask, dim=-1, dtype=torch.bfloat16)

    ttnn_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)
    ttnn_mask = ttnn.from_torch(attention_mask, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)
    ttnn_output = ttnn.to_torch(ttnn.scale_mask_softmax_in_place(ttnn_input, scale, ttnn_mask, is_causal_mask=True))

    assert_numeric_metrics(
        torch_output, ttnn_output, pcc_threshold=0.999, rtol=0.09, atol=0.01, frobenius_threshold=0.05
    )


@pytest.mark.parametrize("W", [17, 98])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("in_dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("mask_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32])
def test_attention_softmax_non_tile_aligned_width(device, W, causal, in_dtype, mask_dtype):
    torch.manual_seed(0)

    head_size = 64
    torch_dtype = torch.float32 if in_dtype == ttnn.float32 else torch.bfloat16
    torch_input = torch.randn((2, 1, W if causal else 64, W), dtype=torch_dtype)
    # bfloat8_b has no inf
    masked = -1e4 if mask_dtype == ttnn.bfloat8_b else float("-inf")
    attention_mask = torch.zeros((2, 1, W, W) if causal else (2, 1, 32, W), dtype=torch.bfloat16)
    attention_mask[torch.rand_like(attention_mask, dtype=torch.float32) < 0.2] = masked

    golden_mask = attention_mask if causal else attention_mask[:, :, :1, :]
    torch_output = F.softmax(torch_input.float() / head_size**0.5 + golden_mask.float(), dim=-1)

    ttnn_input = ttnn.from_torch(torch_input, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_mask = ttnn.from_torch(
        attention_mask, dtype=mask_dtype, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True
    )
    ttnn_output = ttnn.transformer.attention_softmax_(
        ttnn_input, head_size=head_size, attention_mask=ttnn_mask, causal_mask=causal
    )
    ttnn_output = ttnn.to_torch(ttnn_output).float()

    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.999,
        rtol=0.09,
        atol=0.01,
        frobenius_threshold=0.05,
    )


@pytest.mark.parametrize("W", [17, 100])
@pytest.mark.parametrize("mask_kind", ["none", "broadcast", "row_major", "causal", "causal_sharded", "causal_hw_dims"])
@pytest.mark.parametrize("numeric_stable", [False, True])
@pytest.mark.parametrize("in_dtype", [ttnn.bfloat16, ttnn.float32])
def test_softmax_sharded_non_tile_aligned_width(device, W, mask_kind, numeric_stable, in_dtype):
    """The sharded softmax must keep the tile padding of a last dimension that is not a multiple of 32 out of
    the row max and sum, like the interleaved path does, on every reader (default, row-major mask, hw-dims causal)
    and both compute branches (no mask, fused scale-mask)."""
    torch.manual_seed(0)

    H, Wp = 64, (W + 31) // 32 * 32
    scale = 0.125
    torch_dtype = torch.float32 if in_dtype == ttnn.float32 else torch.bfloat16
    torch_input = torch.randn((1, 1, H, W), dtype=torch_dtype) * 4
    if mask_kind == "none":
        # No scale on this path: keep the inputs small so a leaked exp(0) = 1 per padding column shows in the sum.
        torch_input = torch_input * scale
        torch_mask = torch.zeros((1, 1, 1, W))
        golden_scale = 1.0
    elif mask_kind in ("broadcast", "row_major"):
        torch_mask = torch.zeros((1, 1, 1, W))
        torch_mask[..., W * 4 // 5 :] = -1e4
        golden_scale = scale
    else:
        # every row keeps at least one column, so no row is fully masked
        torch_mask = torch.triu(torch.full((H, W), -1e4), diagonal=max(1, 1 + W - H)).reshape(1, 1, H, W)
        golden_scale = scale
    torch_mask = torch_mask.to(torch.bfloat16)
    torch_output = F.softmax(torch_input.float() * golden_scale + torch_mask.float(), dim=-1)

    # one core with both tile rows, so block_h is a multiple of the causal mask's tile rows
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [H, Wp], ttnn.ShardOrientation.ROW_MAJOR),
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(1, 1), subblock_w=1, block_h=H // 32, block_w=Wp // 32
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=in_dtype == ttnn.float32
    )
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=shard_config
    )

    def put_mask(mask, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config)

    kwargs = dict(program_config=program_config, compute_kernel_config=compute_kernel_config)
    if mask_kind == "none":
        ttnn_output = ttnn.softmax_in_place(ttnn_input, numeric_stable=numeric_stable, **kwargs)
    elif mask_kind == "broadcast":
        ttnn_output = ttnn.scale_mask_softmax_in_place(
            ttnn_input, scale, put_mask(torch_mask), numeric_stable=numeric_stable, **kwargs
        )
    elif mask_kind == "row_major":
        # [batch, 1, Wt, 32]: row t holds the 32 mask values of tile t
        rm_mask = F.pad(torch_mask.reshape(-1), (0, Wp - W)).reshape(1, 1, Wp // 32, 32)
        ttnn_output = ttnn.scale_mask_softmax_in_place(
            ttnn_input, scale, put_mask(rm_mask, layout=ttnn.ROW_MAJOR_LAYOUT), numeric_stable=numeric_stable, **kwargs
        )
    elif mask_kind == "causal":
        ttnn_output = ttnn.scale_mask_softmax_in_place(
            ttnn_input, scale, put_mask(torch_mask), is_causal_mask=True, numeric_stable=numeric_stable, **kwargs
        )
    elif mask_kind == "causal_sharded":
        ttnn_output = ttnn.scale_mask_softmax_in_place(
            ttnn_input,
            scale,
            put_mask(torch_mask, memory_config=shard_config),
            is_causal_mask=True,
            numeric_stable=numeric_stable,
            **kwargs,
        )
    else:
        ttnn_output = ttnn.scale_causal_mask_hw_dims_softmax_in_place(
            ttnn_input, scale, put_mask(torch_mask), numeric_stable=numeric_stable, **kwargs
        )
    ttnn_output = ttnn.to_torch(ttnn.to_memory_config(ttnn_output, ttnn.DRAM_MEMORY_CONFIG)).float()

    row_sums = ttnn_output.sum(dim=-1)
    assert torch.allclose(
        row_sums, torch.ones_like(row_sums), atol=0.02
    ), f"row sums {row_sums.min()}..{row_sums.max()}"
    # Without a mask the small inputs give nearly uniform rows, where bfloat16 rounding alone keeps the PCC near
    # 0.999 (the interleaved softmax matches it bit for bit). A padding leak still fails the row sums above.
    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.998 if mask_kind == "none" and in_dtype == ttnn.bfloat16 else 0.999,
        rtol=0.09,
        atol=0.01,
        frobenius_threshold=0.05,
    )


@pytest.mark.parametrize(
    "mask_h, mask_w, valid",
    [
        (128, 96, False),  # Width mismatch only.
        (96, 128, True),  # A partial repeat across two shards.
        (64, 128, True),  # A complete repeat across two shards.
    ],
)
def test_scale_causal_mask_hw_dims_validates_mask_geometry(device, mask_h, mask_w, valid, expect_error):
    """The hw-dims reader repeats complete mask rows across flattened heads."""
    torch.manual_seed(0)
    H, W = 128, 128
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    shard_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [H // 2, W], ttnn.ShardOrientation.ROW_MAJOR),
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(2, 1), subblock_w=4, block_h=H // 64, block_w=W // 32
    )
    torch_input = torch.randn((1, 1, H, W), dtype=torch.bfloat16) * 4
    torch_mask = torch.randn((1, 1, mask_h, mask_w), dtype=torch.bfloat16)

    ttnn_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=shard_config
    )
    ttnn_mask = ttnn.from_torch(torch_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    if valid:
        result = ttnn.scale_causal_mask_hw_dims_softmax_in_place(
            ttnn_input, 0.125, ttnn_mask, program_config=program_config
        )
        repeated_mask = torch_mask.float().repeat(1, 1, (H + mask_h - 1) // mask_h, 1)[..., :H, :]
        expected = torch.softmax(torch_input.float() * 0.125 + repeated_mask, dim=-1)
        torch.testing.assert_close(ttnn.to_torch(result).float(), expected, atol=0.002, rtol=0.06)
    else:
        with expect_error(RuntimeError, "Mask width must match the input and mask height must be positive"):
            ttnn.scale_causal_mask_hw_dims_softmax_in_place(ttnn_input, 0.125, ttnn_mask, program_config=program_config)


@pytest.mark.parametrize(
    "W, block_h, subblock_w",
    [
        (100, 2, 2),  # 4 tiles per row in 2 subblocks: the padding sits in the second
        (100, 2, 4),
        (197, 14, 7),  # the sharded ViT attention scores: 197 tokens padded to 224, block 14 x 7
    ],
)
@pytest.mark.parametrize("mask_kind", ["none", "broadcast"])
@pytest.mark.parametrize("in_dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
def test_softmax_sharded_non_tile_aligned_width_multi_core(device, W, block_h, subblock_w, mask_kind, in_dtype):
    """Same as test_softmax_sharded_non_tile_aligned_width on 2 cores, with subblock_w below block_w and bfloat8_b
    input, as the sharded ViT runs it (softmax_in_place on bfloat8_b scores of width 197, subblock_w = block_w = 7).
    """
    torch.manual_seed(0)

    num_cores = 2
    H, Wp = 32 * block_h * num_cores, (W + 31) // 32 * 32
    scale = 0.125
    torch_input = torch.randn((1, 1, H, W), dtype=torch.bfloat16) * 4
    if mask_kind == "none":
        torch_input = torch_input * scale
    torch_mask = torch.zeros((1, 1, 1, W))
    torch_mask[..., W * 4 // 5 :] = -1e4
    torch_mask = torch_mask.to(torch.bfloat16)

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [H // num_cores, Wp], ttnn.ShardOrientation.ROW_MAJOR),
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(num_cores, 1), subblock_w=subblock_w, block_h=block_h, block_w=Wp // 32
    )
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=shard_config
    )
    # The golden takes the input as the device holds it (bfloat8_b rounds it), so only the softmax is compared.
    device_input = ttnn.to_torch(ttnn.to_memory_config(ttnn_input, ttnn.DRAM_MEMORY_CONFIG)).float()
    if mask_kind == "none":
        torch_output = F.softmax(device_input, dim=-1)
        ttnn_output = ttnn.softmax_in_place(ttnn_input, program_config=program_config)
    else:
        torch_output = F.softmax(device_input * scale + torch_mask.float(), dim=-1)
        ttnn_mask = ttnn.from_torch(torch_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_output = ttnn.scale_mask_softmax_in_place(ttnn_input, scale, ttnn_mask, program_config=program_config)
    ttnn_output = ttnn.to_torch(ttnn.to_memory_config(ttnn_output, ttnn.DRAM_MEMORY_CONFIG)).float()

    row_sums = ttnn_output.sum(dim=-1)
    atol = 0.05 if in_dtype == ttnn.bfloat8_b else 0.02
    assert torch.allclose(
        row_sums, torch.ones_like(row_sums), atol=atol
    ), f"row sums {row_sums.min()}..{row_sums.max()}"
    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.99 if in_dtype == ttnn.bfloat8_b else 0.999,
        rtol=0.2 if in_dtype == ttnn.bfloat8_b else 0.09,
        atol=0.02 if in_dtype == ttnn.bfloat8_b else 0.01,
        frobenius_threshold=0.1 if in_dtype == ttnn.bfloat8_b else 0.05,
    )


def test_softmax_4096x4096_fp32(device):
    torch.manual_seed(0)
    torch_input_tensor = torch.rand((1, 1, 4096, 4096), dtype=torch.float32)
    torch_output = torch.ops.aten._softmax.default(torch_input_tensor, dim=3, half_to_float=False)

    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_output_tensor = ttnn.softmax(ttnn_input_tensor, dim=3)
    output_torch = ttnn_output_tensor.cpu().to_torch()
    assert_numeric_metrics(
        torch_output,
        output_torch,
        pcc_threshold=0.997,
        rtol=0.044,
        atol=0.001,
        frobenius_threshold=0.019,
    )


@pytest.mark.parametrize(
    "n",
    [32, 1024, 4096],
)
def test_softmax_float32_default_uses_accurate_exp(device, n):
    """Regression test for issue #57633: a float32 input must default to the accurate exp
    (fast_and_approximate_mode=False), matching ttnn.exp's own default. Previously the default
    compute kernel config hard-coded math_approx_mode=True for every dtype, so an all-ones row
    (every softmax output is exactly 1/n) came back ~2.9% low and rows summed to ~0.97."""
    torch_input_tensor = torch.ones((1, 1, 32, n), dtype=torch.float32)
    torch_output_tensor = F.softmax(torch_input_tensor, dim=-1, dtype=torch.float32)

    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_output_tensor = ttnn.softmax(ttnn_input_tensor, dim=-1)
    output_torch = ttnn.to_torch(ttnn_output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_torch,
        pcc_threshold=0.999,
        rtol=0.01,
        atol=1e-5,
        frobenius_threshold=0.01,
    )


@pytest.mark.parametrize(
    "shape, dim",
    [
        ((1, 100, 6800), -1),
    ],
)
def test_softmax_large_kernel_mask_padded(device, shape, dim):
    """Regression test for issue #42555: softmax deadlocks in the large-kernel path when a
    non-tile-aligned H combines with a Wt not divisible by the capped CB length."""
    torch.manual_seed(0)

    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = F.softmax(torch_input, dim=dim, dtype=torch.bfloat16)

    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
    )

    ttnn_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_output = ttnn.softmax(
        ttnn_input,
        dim=dim,
        compute_kernel_config=compute_config,
        numeric_stable=True,
    )
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_numeric_metrics(
        torch_output,
        ttnn_output,
        pcc_threshold=0.999,
        rtol=0.03,
        atol=0.001,
        frobenius_threshold=0.02,
        ulp_threshold=15,
        check_ulp=True,
    )


# The dim range check used size_t arithmetic and ran before the rank-0 exit, so a 0-D input always
# threw with a wrapped dim, and an out-of-range dim was reported as 18446744073709551613.
@pytest.mark.parametrize("op", [ttnn.softmax, ttnn.softmax_in_place], ids=["softmax", "softmax_in_place"])
@pytest.mark.parametrize("dim", [0, -1])
def test_softmax_rank_0_returns_one(device, op, dim):
    torch_input = torch.randn(())
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    tt_output = op(tt_input, dim=dim)
    assert tt_output.memory_config().buffer_type == ttnn.BufferType.L1
    tt_output = ttnn.to_torch(tt_output)
    assert tt_output.shape == torch.Size([])
    assert tt_output.item() == 1.0


@pytest.mark.parametrize("op", [ttnn.softmax, ttnn.softmax_in_place], ids=["softmax", "softmax_in_place"])
@pytest.mark.parametrize("dim", [1, -2])
def test_softmax_rank_0_rejects_out_of_range_dim(device, expect_error, op, dim):
    tt_input = ttnn.from_torch(torch.randn(()), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, rf"expected to be in range of \[-1, 0\], but got {dim}"):
        op(tt_input, dim=dim)


@pytest.mark.parametrize("op", [ttnn.softmax, ttnn.softmax_in_place], ids=["softmax", "softmax_in_place"])
def test_softmax_dim_out_of_range_reports_caller_dim(device, expect_error, op):
    tt_input = ttnn.from_torch(torch.randn((1, 1, 32, 32)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, r"expected to be in range of \[-4, 3\], but got -7"):
        op(tt_input, dim=-7)


def test_softmax_explicit_fp32_acc_keeps_fp32_intermediates(device):
    """An explicit fp32_dest_acc_en keeps the attention-optimized factory's bulk buffers in Float32,
    so exp(x - max) is not rounded to bfloat16 before the sum and the final multiply. The defaulted
    config (fp32 accumulation with 16-bit bulk buffers since #53643) is a different program and
    must not share its cache entry with an explicit config, even one that matches the default."""
    torch.manual_seed(0)
    # Attention-score shape from Qwen3-TTS's talker (16 heads, T = 26), a short causal row.
    torch_input = torch.randn((1, 16, 26, 26), dtype=torch.bfloat16) * 4
    golden = F.softmax(torch_input.float(), dim=-1).to(torch.bfloat16)

    explicit_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    explicit_out = ttnn.to_torch(ttnn.softmax(tt_input, dim=-1, compute_kernel_config=explicit_config))

    # An explicit config with the same values as the softmax default still gets its own program.
    is_wormhole = device.arch() == ttnn.device.Arch.WORMHOLE_B0
    default_equal_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi3 if is_wormhole else ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    ttnn.softmax(tt_input, dim=-1, compute_kernel_config=default_equal_config)
    entries_explicit = device.num_program_cache_entries()
    ttnn.softmax(tt_input, dim=-1)
    assert device.num_program_cache_entries() == entries_explicit + 1, "defaulted call reused the explicit program"

    # Measured: 0.810 of outputs match the correctly rounded result with Float32 bulk buffers (WH N150 and
    # BH P150), 0.728 when exp(x - max) is rounded to bfloat16 first (main after #53643, WH N150).
    correctly_rounded = (explicit_out == golden).float().mean().item()
    assert correctly_rounded >= 0.77, f"only {correctly_rounded:.3f} of outputs are correctly rounded"


ROW_MAJOR_MASK_NIGHTLY_WIDTHS = [2048]


# The documented unsharded ROW_MAJOR mask form [B, 1, W/32, 32] must give the same result as the same mask as a
# TILE [B, 1, 1, W] tensor. The in-place path used to hand it to the interleaved factory, which reads every mask
# page as a tile (wrong result); for W < 1024 the mask height also made mask_Ht zero, a host divide-by-zero that
# killed the process.
@pytest.mark.parametrize("W", [384, 1024])  # W=2048 runs nightly (ROW_MAJOR_MASK_NIGHTLY_WIDTHS)
@pytest.mark.parametrize("api", ["scale_mask_softmax_in_place", "attention_softmax_"])
def test_scale_mask_softmax_in_place_row_major_mask(device, W, api):
    torch.manual_seed(0)
    B, C, H = 2, 4, 64
    head_size = 64
    scale = 1 / head_size**0.5
    torch_input = torch.randn((B, C, H, W), dtype=torch.bfloat16)
    mask = torch.where(torch.rand((B, 1, 1, W)) > 0.5, 0.0, -10000.0)
    torch_output = F.softmax(torch_input.float() * scale + mask, dim=-1)

    def run(ttnn_mask):
        ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        if api == "scale_mask_softmax_in_place":
            ttnn_output = ttnn.scale_mask_softmax_in_place(ttnn_input, scale, ttnn_mask)
        else:
            ttnn_output = ttnn.transformer.attention_softmax_(ttnn_input, head_size=head_size, attention_mask=ttnn_mask)
        return ttnn.to_torch(ttnn_output).float()

    row_major_mask = ttnn.from_torch(
        mask.reshape(B, 1, W // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    tile_mask = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output = run(row_major_mask)

    assert torch.equal(output, run(tile_mask)), "ROW_MAJOR mask result differs from the same mask as TILE"
    pcc = torch.corrcoef(torch.stack([output.flatten(), torch_output.flatten()]))[0, 1].item()
    assert pcc > 0.998, f"pcc {pcc} against torch"


# A ROW_MAJOR mask that is not in the documented [B, 1, W/32, 32] form must still be rejected.
def test_scale_mask_softmax_in_place_row_major_mask_wrong_shape_rejected(device, expect_error):
    B, C, H, W = 2, 4, 64, 2048
    ttnn_input = ttnn.from_torch(torch.randn((B, C, H, W)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_mask = ttnn.from_torch(
        torch.zeros((B, 1, 32, W)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    with expect_error(RuntimeError, "Non-sharded mask shape must match expected shape"):
        ttnn.scale_mask_softmax_in_place(ttnn_input, 0.125, ttnn_mask)


@pytest.mark.parametrize(
    "op, batch, heads, sq, sk",
    [
        # one-tile mask [batch, 1, 32, W] shared by every head (the height the out-of-place ops accept)
        ("scale_mask_softmax", 1, 160, 32, 128),
        ("scale_mask_softmax", 2, 96, 32, 128),
        ("attention_softmax", 1, 160, 32, 128),
        # Wt = 256 selects the streaming large kernel
        ("scale_mask_softmax", 1, 160, 32, 8192),
        # taller mask with fewer query rows than keys, shared by every head (in place only)
        ("scale_mask_softmax_in_place", 1, 160, 64, 128),
        ("scale_mask_softmax_in_place", 1, 46, 96, 256),
        ("attention_softmax_", 1, 160, 64, 128),
        # two batches with a taller mask, where one core's rows cross the batch boundary
        ("scale_mask_softmax_in_place", 2, 37, 96, 128),
        # mask with more query rows than keys
        ("scale_mask_softmax_in_place", 1, 64, 256, 64),
        ("scale_mask_softmax_in_place", 1, 1, 8448, 64),
        # square mask, unchanged
        ("scale_mask_softmax_in_place", 1, 160, 64, 64),
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_scale_mask_softmax_causal_mask_height_differs_from_width(device, op, batch, heads, sq, sk, dtype):
    """The causal-mask reader must rewind to the mask's first row every mask-height tile rows, as the
    host assigns each core its starting mask row. It rewound every Wt rows instead, so a core whose rows
    crossed into the next head read the wrong mask rows whenever the mask was not square."""
    if dtype == ttnn.float32 and sk > 1024:
        pytest.skip("the large-kernel case is covered in bfloat16")
    torch.manual_seed(0)
    scale = 1.0 if op.startswith("attention_softmax") else 0.75

    torch_input = torch.randn((batch, heads, sq, sk), dtype=torch.bfloat16)
    attention_mask = torch.zeros((batch, 1, sq, sk), dtype=torch.bfloat16)
    attention_mask[torch.rand_like(attention_mask, dtype=torch.float32) < 0.2] = float("-inf")
    torch_output = F.softmax(torch_input.float() * scale + attention_mask.float(), dim=-1)

    ttnn_input = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_mask = ttnn.from_torch(attention_mask, layout=ttnn.TILE_LAYOUT, device=device, preserve_nan_values=True)

    if op == "scale_mask_softmax":
        ttnn_output = ttnn.scale_mask_softmax(ttnn_input, scale, ttnn_mask, is_causal_mask=True)
    elif op == "scale_mask_softmax_in_place":
        ttnn_output = ttnn.scale_mask_softmax_in_place(ttnn_input, scale, ttnn_mask, is_causal_mask=True)
    elif op == "attention_softmax":
        ttnn_output = ttnn.transformer.attention_softmax(
            ttnn_input, head_size=None, attention_mask=ttnn_mask, causal_mask=True
        )
    else:
        ttnn_output = ttnn.transformer.attention_softmax_(
            ttnn_input, head_size=None, attention_mask=ttnn_mask, causal_mask=True
        )

    assert_numeric_metrics(
        torch_output,
        ttnn.to_torch(ttnn_output).float(),
        pcc_threshold=0.999,
        rtol=0.09,
        atol=0.01,
        frobenius_threshold=0.05,
    )


@pytest.mark.parametrize(
    "input_shape, mask_shape, grid, block_h, error",
    [
        # block_h is smaller than the mask's tile rows, or not a multiple of them: the reader would hang
        ((2, 2, 128, 128), (2, 1, 128, 128), (4, 2), 2, "positive multiple of the causal mask height"),
        ((3, 1, 64, 128), (3, 1, 64, 128), (2, 1), 3, "positive multiple of the causal mask height"),
        ((2, 1, 96, 128), (2, 1, 96, 128), (3, 1), 2, "positive multiple of the causal mask height"),
        # one mask for a batch of two: the reader would step past the mask for batch 1
        ((2, 2, 64, 128), (1, 1, 64, 128), (2, 2), 2, "Input and mask batch sizes must match"),
        # valid: block_h is a multiple of the mask's tile rows
        ((2, 2, 96, 128), (2, 1, 96, 128), (2, 1), 6, None),
    ],
)
@pytest.mark.parametrize("orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_sharded_scale_mask_softmax_causal_mask_validation(
    device, expect_error, input_shape, mask_shape, grid, block_h, error, orientation
):
    torch.manual_seed(0)
    scale = 0.125
    W = input_shape[-1]
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_mask = (torch.rand(mask_shape) > 0.5).float() * -4.0
    torch_mask = torch_mask.to(torch.bfloat16)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))})
    shard_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, [block_h * 32, W], orientation),
    )
    program_config = ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid, subblock_w=1, block_h=block_h, block_w=W // 32
    )
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=shard_config
    )
    ttnn_mask = ttnn.from_torch(torch_mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    if error is not None:
        with expect_error(RuntimeError, error):
            ttnn.scale_mask_softmax_in_place(
                ttnn_input, scale, ttnn_mask, program_config=program_config, is_causal_mask=True
            )
        return

    torch_output = F.softmax(torch_input.float() * scale + torch_mask.float(), dim=-1)
    ttnn_output = ttnn.scale_mask_softmax_in_place(
        ttnn_input, scale, ttnn_mask, program_config=program_config, is_causal_mask=True
    )
    assert_with_pcc(torch_output, ttnn.to_torch(ttnn_output).float(), 0.999)


@pytest.mark.parametrize("scale", [0.1, 128**-0.5])
def test_scale_mask_softmax_scale_not_exact_in_float32(device, scale):
    torch.manual_seed(0)
    torch_input = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
    mask = torch.where(torch.rand((1, 1, 1, 128)) > 0.5, 0.0, -10000.0)
    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_mask = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.to_torch(ttnn.scale_mask_softmax(ttnn_input, scale, ttnn_mask)).float()
    expected = ttnn.to_torch(
        ttnn.scale_mask_softmax(ttnn_input, torch.tensor(scale, dtype=torch.float32).item(), ttnn_mask)
    ).float()
    torch_output = torch.softmax(torch_input.float() * scale + mask, dim=-1)

    assert torch.equal(output, expected)
    assert torch.allclose(output, torch_output, atol=1e-2)


@pytest.mark.parametrize("mask_w", [32, 96, 128])
def test_scale_mask_softmax_in_place_rejects_mask_width_mismatch(device, mask_w, expect_error):
    """A TILE mask whose inner dim differs from the input's must be rejected like scale_mask_softmax does,
    not read past the mask buffer (narrower) or silently truncated (wider)."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64).bfloat16()
    mask = (torch.randn(1, 1, 1, mask_w) * 3).bfloat16()
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    mask_tt = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "inner dimensions must match"):
        ttnn.scale_mask_softmax_in_place(x_tt, 0.5, mask_tt)


def test_scale_mask_softmax_in_place_matching_mask_width(device):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64).bfloat16()
    mask = (torch.randn(1, 1, 1, 64) * 3).bfloat16()
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    mask_tt = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.scale_mask_softmax_in_place(x_tt, 0.5, mask_tt)
    ref = torch.softmax(x.float() * 0.5 + mask.float(), dim=-1)
    assert (ttnn.to_torch(x_tt).float() - ref).abs().max().item() < 0.05


def _sharded_softmax_memory(layout, shard, start, end):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end))})
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


def _sharded_softmax_config(shard, end):
    return ttnn.SoftmaxShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(end[0] + 1, end[1] + 1),
        subblock_w=1,
        block_h=shard[0] // 32,
        block_w=shard[1] // 32,
    )


def _sharded_softmax_case(device, case):
    HS, WS, BS = (
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    )
    causal = torch.triu(torch.full((64, 64), -16.0), diagonal=1).reshape(1, 1, 64, 64)

    def put(host, memory_config, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            host.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config
        )

    if case in ("hw_dims_origin_grid", "hw_dims_offset_grid"):
        start, end = ((0, 0), (0, 1)) if case == "hw_dims_origin_grid" else ((1, 1), (1, 2))
        x_host = torch.zeros((1, 1, 64, 64))
        x = put(x_host, _sharded_softmax_memory(HS, [32, 64], start, end))
        mask = put(causal, ttnn.DRAM_MEMORY_CONFIG)
        pc = _sharded_softmax_config([32, 64], end)
        expected = torch.softmax(x_host * 0.125 + causal, dim=-1)
        return expected, lambda: ttnn.scale_causal_mask_hw_dims_softmax_in_place(x, 0.125, mask, program_config=pc)

    if case == "hw_dims_multi_range":
        # Six shards on a 2x2 block then a 2x1 row: the shard order differs from row-major over the 4x2 program grid
        grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1)),
                ttnn.CoreRange(ttnn.CoreCoord(2, 0), ttnn.CoreCoord(3, 0)),
            }
        )
        memory_config = ttnn.MemoryConfig(
            HS, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [32, 64], ttnn.ShardOrientation.ROW_MAJOR)
        )
        x_host = ((torch.arange(192 * 64).reshape(1, 1, 192, 64) * 7 + 3) % 33 - 16) / 8
        # Each shard's block of mask rows differs, so a shard given another shard's rows shows up
        mask_host = -(((torch.arange(192 * 64).reshape(1, 1, 192, 64) * 5 + 1) % 17) / 2)
        x = put(x_host, memory_config)
        mask = put(mask_host, ttnn.DRAM_MEMORY_CONFIG)
        pc = ttnn.SoftmaxShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(4, 2), subblock_w=2, block_h=1, block_w=2
        )
        expected = torch.softmax(x_host * 0.125 + mask_host, dim=-1)
        return expected, lambda: ttnn.scale_causal_mask_hw_dims_softmax_in_place(x, 0.125, mask, program_config=pc)

    if case in ("batch_per_shard", "batches_per_shard"):
        cores = 4 if case == "batch_per_shard" else 2
        shard, end = [128 // cores, 64], (cores - 1, 0)
        x_host = ((torch.arange(8192).reshape(4, 1, 32, 64) * 7 + 5) % 33 - 16) / 8
        mask_host = torch.full((4, 1, 1, 64), -16.0)
        for batch in range(4):
            mask_host[batch, 0, 0, batch * 8] = 0.0
        x = put(x_host, _sharded_softmax_memory(HS, shard, (0, 0), end))
        mask = put(mask_host, ttnn.DRAM_MEMORY_CONFIG)
        pc = _sharded_softmax_config(shard, end)
        expected = torch.softmax(x_host + mask_host, dim=-1)
        return expected, lambda: ttnn.scale_mask_softmax_in_place(x, 1.0, mask, program_config=pc)

    if case in ("height_shards", "full_width_shard", "width_shards", "block_shards"):
        layout, shard, end = {
            "height_shards": (HS, [32, 128], (1, 0)),
            "full_width_shard": (WS, [64, 128], (0, 0)),
            "width_shards": (WS, [64, 64], (1, 0)),
            "block_shards": (BS, [32, 64], (1, 1)),
        }[case]
        x_host = torch.zeros((1, 1, 64, 128))
        x_host[..., 0] = 4.0
        x_host[..., 64] = 4.0
        x = put(x_host, _sharded_softmax_memory(layout, shard, (0, 0), end))
        pc = _sharded_softmax_config(shard, end)
        return torch.softmax(x_host, dim=-1), lambda: ttnn.softmax_in_place(x, program_config=pc)

    if case in ("causal_mask_taller_than_shard", "causal_mask_per_shard"):
        # A [64, 64] causal mask over two heads: two 32-row shards per head, or one 64-row shard per head.
        x_host = ((torch.arange(8192).reshape(1, 2, 64, 64) * 7 + 3) % 33 - 16) / 8
        shard = [32, 64] if case == "causal_mask_taller_than_shard" else [64, 64]
        end = (128 // shard[0] - 1, 0)
        x = put(x_host, _sharded_softmax_memory(HS, shard, (0, 0), end))
        mask = put(causal, ttnn.DRAM_MEMORY_CONFIG)
        pc = _sharded_softmax_config(shard, end)
        expected = torch.softmax(x_host + causal, dim=-1)
        return expected, lambda: ttnn.scale_mask_softmax_in_place(x, 1.0, mask, program_config=pc, is_causal_mask=True)

    if case in ("height_sharded_causal_mask", "width_sharded_causal_mask"):
        x_host = torch.zeros((1, 1, 64, 64))
        x = put(x_host, _sharded_softmax_memory(HS, [32, 64], (0, 0), (1, 0)))
        if case == "width_sharded_causal_mask":
            mask_memory = _sharded_softmax_memory(WS, [64, 32], (0, 0), (1, 0))
        else:
            mask_memory = _sharded_softmax_memory(HS, [32, 64], (0, 0), (1, 0))
        mask = put(causal, mask_memory)
        pc = _sharded_softmax_config([32, 64], (1, 0))
        expected = torch.softmax(x_host + causal, dim=-1)
        return expected, lambda: ttnn.scale_mask_softmax_in_place(x, 1.0, mask, program_config=pc, is_causal_mask=True)

    # ROW_MAJOR mask [1, 1, Wt, 32] on one [64, 64] shard
    x_host = ((torch.arange(4096).reshape(1, 1, 64, 64) * 7 + 11) % 33 - 16) / 8
    mask_host = torch.zeros((1, 1, 1, 64))
    mask_host[..., 48:] = -128.0
    x = put(x_host, _sharded_softmax_memory(HS, [64, 64], (0, 0), (0, 0)))
    mask = put(mask_host.reshape(1, 1, 2, 32), ttnn.DRAM_MEMORY_CONFIG, layout=ttnn.ROW_MAJOR_LAYOUT)
    pc = _sharded_softmax_config([64, 64], (0, 0))
    expected = torch.softmax(x_host * 0.5 + mask_host, dim=-1)
    return expected, lambda: ttnn.scale_mask_softmax_in_place(
        x, 0.5, mask, program_config=pc, is_causal_mask=case == "row_major_causal_mask"
    )


@pytest.mark.parametrize(
    "case, error",
    [
        ("causal_mask_taller_than_shard", "needs block_h to be a multiple of it"),
        ("row_major_causal_mask", "A causal mask needs TILE layout"),
        ("batches_per_shard", "each input shard must lie within one batch"),
        ("width_shards", "every shard must hold whole rows"),
        ("block_shards", "every shard must hold whole rows"),
        ("width_sharded_causal_mask", "must be sharded like the input"),
    ],
)
def test_sharded_softmax_rejects_unsupported_geometry(device, expect_error, case, error):
    _, run = _sharded_softmax_case(device, case)
    with expect_error(RuntimeError, error):
        run()


@pytest.mark.parametrize(
    "case",
    [
        "row_major_mask",
        "hw_dims_origin_grid",
        "hw_dims_offset_grid",
        "hw_dims_multi_range",
        "batch_per_shard",
        "height_shards",
        "full_width_shard",
        "height_sharded_causal_mask",
        "causal_mask_per_shard",
    ],
)
def test_sharded_softmax_supported_geometry(device, case):
    expected, run = _sharded_softmax_case(device, case)
    actual = ttnn.to_torch(run()).float()
    assert torch.allclose(actual, expected.float(), atol=2e-2), f"max error {(actual - expected).abs().max()}"
