# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""#58046 in the Quasar copy of the 1D and 2D multicast factories: a sharded output with out_block_w < per_core_N
(allowed when out_block_h == 1) must not share the output shard with the partials when a core computes more than
one output block.

#62465 in the Quasar 1D mcast_in1 factory: the in0 buffer may point straight at a height-sharded in0 only when no
row-block is read twice. With in0_block_w == K and more than one row-block and column-block per core, each row-block
is consumed once per column-block, so in0 must be copied per block instead.

A height-sharded in0 is also copied per block (and not read in place) when its last K tile is padded or its tiles are
transposed (1D mcast_in1 factory), and when the 2D factory runs on a single column."""

import math

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_allclose, assert_with_pcc

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device

qsr = ttnn._ttnn.operations.experimental.quasar


@pytest.mark.parametrize("mcast_in0", [True, False], ids=["in0_mcast", "in1_mcast"])
@pytest.mark.parametrize("out_block_w", [4, 2, 1])
def test_quasar_matmul_1d_sharded_output_narrow_out_block(device, out_block_w, mcast_in0):
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    per_core_N = 4
    if mcast_in0:  # one row of tiles, N split across the cores
        M, K, N = 32, 1024, 32 * per_core_N * num_cores
        memory_config = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    else:  # one row of tiles per core, the whole N on every core
        M, K, N = 32 * num_cores, 1024, 32 * per_core_N
        memory_config = ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG
    torch_input_a = torch.randn(1, 1, M, K, dtype=torch.bfloat16)
    torch_input_b = torch.randn(1, 1, K, N, dtype=torch.bfloat16)
    torch_output = torch_input_a.float() @ torch_input_b.float()
    ttnn_input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = qsr.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=out_block_w,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=mcast_in0,
    )
    output = ttnn.experimental.quasar.matmul(
        ttnn_input_a, ttnn_input_b, program_config=program_config, memory_config=memory_config
    )
    assert_with_pcc(torch_output, ttnn.to_torch(output).float(), 0.999)


@pytest.mark.parametrize(
    "out_block_h, out_block_w",
    [(4, 4), (8, 4), (4, 8)],
    ids=["2_row_x_2_col_blocks", "1_row_block", "1_col_block"],
)
def test_quasar_matmul_1d_height_sharded_in0_multi_block(device, out_block_h, out_block_w):
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    num_cores = 4
    if grid.x * grid.y < num_cores:
        pytest.skip(f"needs {num_cores} cores")
    per_core_M, per_core_N = 8, 8
    M, K, N = 32 * per_core_M * num_cores, 128, 32 * per_core_N
    in0_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True),
            [32 * per_core_M, K],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    torch_input_a = torch.randn(1, 1, M, K, dtype=torch.bfloat16)
    torch_input_b = torch.randn(1, 1, K, N, dtype=torch.bfloat16)
    torch_output = torch_input_a.float() @ torch_input_b.float()
    ttnn_input_a = ttnn.from_torch(
        torch_input_a, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in0_memory_config
    )
    ttnn_input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = qsr.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=K // 32,
        out_subblock_h=1,
        out_subblock_w=4,
        out_block_h=out_block_h,
        out_block_w=out_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=False,
    )
    output = ttnn.experimental.quasar.matmul(
        ttnn_input_a, ttnn_input_b, program_config=program_config, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output = ttnn.to_torch(output).float()
    assert_with_pcc(torch_output, output, 0.999)
    # A single row read from the wrong row-block barely moves the PCC over 1024 rows, so also bound each element.
    assert_allclose(torch_output, output, rtol=0, atol=0.1 * torch_output.abs().max().item())


@pytest.mark.parametrize("out_block_w", [4, 2, 1])
def test_quasar_matmul_2d_sharded_output_narrow_out_block(device, out_block_w):
    torch.manual_seed(0)
    grid_x, grid_y = 4, 4
    per_core_M, per_core_N = 1, 4  # per_core_M == out_block_h: only the N split separates the blocks
    M, K, N = 32 * per_core_M * grid_y, 512, 32 * per_core_N * grid_x
    torch_input_a = torch.randn(1, 1, M, K, dtype=torch.bfloat16)
    torch_input_b = torch.randn(1, 1, K, N, dtype=torch.bfloat16)
    torch_output = torch_input_a.float() @ torch_input_b.float()
    ttnn_input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = qsr.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=out_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=None,
    )
    output_memory_config = ttnn.create_sharded_memory_config(
        (M, N),
        core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    output = ttnn.experimental.quasar.matmul(
        ttnn_input_a, ttnn_input_b, program_config=program_config, memory_config=output_memory_config
    )
    assert_with_pcc(torch_output, ttnn.to_torch(output).float(), 0.999)


def _with_tile_padding(device, values, pad_value, memory_config=None):
    """`values` on the device as a tile-layout tensor whose tile padding holds `pad_value` instead of zeros."""
    padded_shape = [*values.shape[:-2], *(math.ceil(dim / 32) * 32 for dim in values.shape[-2:])]
    stored = torch.full(padded_shape, pad_value, dtype=torch.bfloat16)
    stored[..., : values.shape[-2], : values.shape[-1]] = values
    tensor = ttnn.from_torch(stored, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    return ttnn.experimental.quasar.reshape(tensor, list(values.shape), padded_shape)


@pytest.mark.parametrize(
    "m, k, transpose_a",
    [(64, 48, False), (32, 16, True), (32, 32, True)],
    ids=["k_padding", "in0_transposed_k_padding", "in0_transposed"],
)
def test_quasar_matmul_1d_height_sharded_in0_copied(device, m, k, transpose_a):
    """The in0 sender copies a height-sharded in0 block by block when the last K tile is padded (the padding is zeroed
    in the copy, not in the caller's tensor) or the tiles are transposed (compute transposes out of the in0 buffer).

    Both inputs carry non-zero tile padding. Left in, it adds the same constant to every output value, which PCC
    cannot see: the check is on absolute error. A transposed sharded in0 keeps the stored tile order, hence one tile
    per batch."""
    torch.manual_seed(0)
    batch, n = 2, 64
    grid = device.compute_with_storage_grid_size()
    torch_input_a = torch.randn(batch, 1, m, k, dtype=torch.bfloat16) * 0.5
    torch_input_b = torch.randn(1, 1, k, n, dtype=torch.bfloat16) * 0.5
    torch_output = torch_input_a.float() @ torch_input_b.float()
    stored_a = torch_input_a.transpose(-1, -2) if transpose_a else torch_input_a
    in0_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(batch, grid, row_wise=True),
            [math.ceil(dim / 32) * 32 for dim in stored_a.shape[-2:]],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    ttnn_input_a = _with_tile_padding(device, stored_a, 1.0, in0_memory_config)
    ttnn_input_b = _with_tile_padding(device, torch_input_b, 2.0)
    logical_a_before = ttnn.to_torch(ttnn_input_a)
    program_config = qsr.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=math.ceil(k / 32),
        out_subblock_h=1,
        out_subblock_w=n // 32,
        out_block_h=m // 32,
        out_block_w=n // 32,
        per_core_M=m // 32,
        per_core_N=n // 32,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=False,
    )
    output = ttnn.experimental.quasar.matmul(
        ttnn_input_a,
        ttnn_input_b,
        transpose_a=transpose_a,
        program_config=program_config,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output = ttnn.to_torch(output).float().reshape(torch_output.shape)
    assert (output - torch_output).abs().max().item() < 1.0
    assert torch.equal(ttnn.to_torch(ttnn_input_a), logical_a_before)


def test_quasar_matmul_transpose_a_sharded_in0_above_one_tile_is_rejected(device):
    """A sharded in0 keeps the stored tile order (only the inside of each tile is transposed), so transpose_a with more
    than one tile per batch gave wrong values: the op rejects it, as the legacy op does."""
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    in0_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(1, grid, row_wise=True), [64, 64], ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    ttnn_input_a = ttnn.from_torch(
        torch.randn(1, 1, 64, 64, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in0_memory_config,
    )
    ttnn_input_b = ttnn.from_torch(
        torch.randn(1, 1, 64, 64, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device
    )
    program_config = qsr.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=2,
        out_block_w=2,
        per_core_M=2,
        per_core_N=2,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
        gather_in0=False,
    )
    with pytest.raises(RuntimeError, match="transpose_a with an L1-sharded input A supports one tile per batch"):
        ttnn.experimental.quasar.matmul(
            ttnn_input_a,
            ttnn_input_b,
            transpose_a=True,
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


def test_quasar_matmul_2d_height_sharded_in0_single_column(device):
    """2D factory on one column with a height-sharded in0: there is no other column to multicast in0 to, and the in0
    sender copies each in0 block out of the shard into its own buffer."""
    torch.manual_seed(0)
    grid_y, per_core_M, per_core_N = 2, 2, 2
    M, K, N = 32 * per_core_M * grid_y, 64, 32 * per_core_N
    in0_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, grid_y - 1))}),
            [32 * per_core_M, K],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    torch_input_a = torch.randn(1, 1, M, K, dtype=torch.bfloat16)
    torch_input_b = torch.randn(1, 1, K, N, dtype=torch.bfloat16)
    torch_output = torch_input_a.float() @ torch_input_b.float()
    ttnn_input_a = ttnn.from_torch(
        torch_input_a, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in0_memory_config
    )
    ttnn_input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = qsr.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(1, grid_y),
        in0_block_w=K // 32,
        out_subblock_h=1,
        out_subblock_w=per_core_N,
        out_block_h=per_core_M,
        out_block_w=per_core_N,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=None,
    )
    output = ttnn.experimental.quasar.matmul(
        ttnn_input_a, ttnn_input_b, program_config=program_config, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output = ttnn.to_torch(output).float()
    assert_with_pcc(torch_output, output, 0.999)
    assert_allclose(torch_output, output, rtol=0, atol=0.1 * torch_output.abs().max().item())


def test_quasar_linear_2d_fused_activation_after_post_processed_bias(device):
    """On Quasar the 2D multicast config adds the bias after the matmul, so the config's fused ReLU has to run after
    that add too: relu(a @ b + bias), not relu(a @ b) + bias. The bias is as large as the product, so a wrong order
    cannot hide in the PCC."""
    torch.manual_seed(0)
    grid_x, grid_y = 4, 4
    per_core_M, per_core_N = 1, 4
    M, K, N = 32 * per_core_M * grid_y, 512, 32 * per_core_N * grid_x
    torch_input_a = torch.randn(1, 1, M, K, dtype=torch.bfloat16)
    torch_input_b = torch.randn(1, 1, K, N, dtype=torch.bfloat16)
    torch_bias = torch.randn(1, 1, 1, N, dtype=torch.bfloat16) * K**0.5
    torch_output = torch.relu(torch_input_a.float() @ torch_input_b.float() + torch_bias.float())
    program_config = qsr.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=per_core_N,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
    )
    output = ttnn.experimental.quasar.linear(
        ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, device=device),
        bias=ttnn.from_torch(torch_bias, layout=ttnn.TILE_LAYOUT, device=device),
        program_config=program_config,
    )
    assert_with_pcc(torch_output, ttnn.to_torch(output).float(), 0.999)
