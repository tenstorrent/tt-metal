# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from tt_py_test_utils_common.nlp_create_qkv_heads_decode import run_test_create_min_width_shard

import pytest
from loguru import logger
import torch
from torch import nn
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import (
    comp_allclose,
    comp_pcc,
)

from models.common.utility_functions import (
    torch2tt_tensor,
    tt2torch_tensor,
    nearest_32,
)


def run_test_create_head_interleaved(device, n_local_heads, n_local_kv_heads, head_dim, batch, is_dram):
    ## Split Heads
    seq_len = 1
    total_heads = n_local_heads + n_local_kv_heads * 2
    input_memory_config = ttnn.DRAM_MEMORY_CONFIG if is_dram else ttnn.L1_MEMORY_CONFIG
    # Prepare input
    proj_output = torch.rand(1, seq_len, batch, head_dim * total_heads)
    proj_output_tt = ttnn.from_torch(proj_output, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    proj_output_tt = proj_output_tt.to(device=device, mem_config=input_memory_config)

    HEIGHT_SHARDED_MEMCFG = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    # tt operation
    (
        q_heads_tt,  # [seqlen, n_local_heads, bsz, head_dim]
        k_heads_tt,  # [seqlen, n_local_kv_heads, bsz, head_dim]
        v_heads_tt,  # [seqlen, n_local_kv_heads, bsz, head_dim]
    ) = ttnn.experimental.nlp_create_qkv_heads_decode(
        proj_output_tt,
        num_heads=n_local_heads,
        num_kv_heads=n_local_kv_heads,
        memory_config=HEIGHT_SHARDED_MEMCFG,
    )
    logger.info(f"q_heads_tt: {q_heads_tt.shape}, {q_heads_tt.memory_config()}")
    logger.info(f"k_heads_tt: {k_heads_tt.shape}, {k_heads_tt.memory_config()}")
    logger.info(f"v_heads_tt: {v_heads_tt.shape}, {v_heads_tt.memory_config()}")

    # torch operation
    q_heads_torch = proj_output[:, :, :batch, : head_dim * n_local_heads].view(seq_len, batch, n_local_heads, head_dim)
    k_heads_torch = proj_output[
        :, :, :batch, head_dim * n_local_heads : head_dim * (n_local_heads + n_local_kv_heads)
    ].view(seq_len, batch, n_local_kv_heads, head_dim)
    v_heads_torch = proj_output[:, :, :batch, head_dim * (n_local_heads + n_local_kv_heads) :].view(
        seq_len, batch, n_local_kv_heads, head_dim
    )

    # compare
    q_heads_tt_cpu = ttnn.to_torch(q_heads_tt)
    out_pass_q, output_pcc_q = comp_pcc(q_heads_tt_cpu, q_heads_torch, pcc=0.9999)
    logger.info(f"PCC value: {output_pcc_q}")

    k_heads_tt_cpu = ttnn.to_torch(k_heads_tt)
    out_pass_k, output_pcc_k = comp_pcc(k_heads_tt_cpu, k_heads_torch, pcc=0.9999)
    logger.info(f"PCC value: {output_pcc_k}")

    v_heads_tt_cpu = ttnn.to_torch(v_heads_tt)
    out_pass_v, output_pcc_v = comp_pcc(v_heads_tt_cpu, v_heads_torch, pcc=0.9999)
    logger.info(f"PCC value: {output_pcc_v}")

    assert out_pass_q and out_pass_k and out_pass_v


@pytest.mark.parametrize("core_x, core_y", ((1, 0), (0, 1)))
def test_create_head_interleaved_offset_output_grid(device, core_x, core_y):
    """Interleaved decode with the output height-shard grid off (0, 0).

    Per-core batch offsets must land on the cores that actually run. With batch 8 on a grid that
    starts at (1, 0), the Q cores wrap onto a second row, so the batch order is checked too.
    """
    grid = device.compute_with_storage_grid_size()
    batch = 8
    if core_x >= grid.x or core_y >= grid.y or (grid.x - core_x) * (grid.y - core_y) < batch:
        pytest.skip(f"Grid {grid.x}x{grid.y} cannot hold {batch} cores from ({core_x}, {core_y})")

    torch.manual_seed(0)
    seq_len = 1
    n_local_heads = 8
    n_local_kv_heads = 1
    head_dim = 64
    total_heads = n_local_heads + n_local_kv_heads * 2
    proj_output = torch.rand(1, seq_len, batch, head_dim * total_heads)
    proj_output_tt = ttnn.from_torch(proj_output, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    proj_output_tt = proj_output_tt.to(device=device, mem_config=ttnn.L1_MEMORY_CONFIG)

    out_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(core_x, core_y), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
    )
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(out_grid, [32, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )
    q_heads_tt, k_heads_tt, v_heads_tt = ttnn.experimental.nlp_create_qkv_heads_decode(
        proj_output_tt,
        num_heads=n_local_heads,
        num_kv_heads=n_local_kv_heads,
        memory_config=memory_config,
    )
    assert q_heads_tt.memory_config().shard_spec.grid.bounding_box().start == ttnn.CoreCoord(core_x, core_y)

    q_heads_torch = proj_output[:, :, :batch, : head_dim * n_local_heads].view(seq_len, batch, n_local_heads, head_dim)
    k_heads_torch = proj_output[
        :, :, :batch, head_dim * n_local_heads : head_dim * (n_local_heads + n_local_kv_heads)
    ].view(seq_len, batch, n_local_kv_heads, head_dim)
    v_heads_torch = proj_output[:, :, :batch, head_dim * (n_local_heads + n_local_kv_heads) :].view(
        seq_len, batch, n_local_kv_heads, head_dim
    )
    for name, got, ref in (
        ("Q", ttnn.to_torch(q_heads_tt), q_heads_torch),
        ("K", ttnn.to_torch(k_heads_tt), k_heads_torch),
        ("V", ttnn.to_torch(v_heads_tt), v_heads_torch),
    ):
        passing, output_pcc = comp_pcc(got, ref, pcc=0.9999)
        logger.info(f"{name} PCC value: {output_pcc}")
        assert passing, f"{name} mismatch on output grid ({core_x}, {core_y})"


@pytest.mark.parametrize("overlap_qk_coregrid", (True, False))
@pytest.mark.parametrize("out_x, out_y", ((1, 0), (0, 2)))
def test_create_head_sharded_offset_output_grid(device, overlap_qk_coregrid, out_x, out_y):
    """Width-sharded input at (0, 0) with the output height-shard grid off the origin.

    An origin-anchored single-range input selects the plain sharded factory (not the
    subcoregrid one), so this covers index_in_cores on offset output workers there.
    The input is a 5x2 rectangle (two tiles per core) so source walks also cross rows.
    """
    grid = device.compute_with_storage_grid_size()
    in_cols, in_rows = 5, 2
    batch = 8
    # Non-overlapped K starts one core past the batch Q cores: 2 * batch + 1 output cores.
    out_cores_needed = 2 * batch + 1 if not overlap_qk_coregrid else batch
    out_cols, out_rows = grid.x - out_x, grid.y - out_y
    if grid.x < in_cols or grid.y < in_rows or out_cols * out_rows < out_cores_needed:
        pytest.skip(f"Grid {grid.x}x{grid.y} too small for this layout")

    torch.manual_seed(0)
    seq_len = 1
    n_local_heads = 8
    n_local_kv_heads = 1
    head_dim = 64
    total_heads = n_local_heads + 2 * n_local_kv_heads
    in_shard_width = head_dim * total_heads // (in_cols * in_rows)

    in_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(in_cols - 1, in_rows - 1))})
    in_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(in_grid, [32, in_shard_width], ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(out_x, out_y), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    out_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(out_grid, [32, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )

    proj_output = torch.rand(1, seq_len, batch, head_dim * total_heads)
    proj_output_tt = ttnn.from_torch(
        proj_output, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_mem_config
    )
    q_heads_tt, k_heads_tt, v_heads_tt = ttnn.experimental.nlp_create_qkv_heads_decode(
        proj_output_tt,
        num_heads=n_local_heads,
        num_kv_heads=n_local_kv_heads,
        overlap_qk_coregrid=overlap_qk_coregrid,
        memory_config=out_mem_config,
    )
    assert q_heads_tt.memory_config().shard_spec.grid.bounding_box().start == ttnn.CoreCoord(out_x, out_y)

    q_heads_torch = proj_output[:, :, :batch, : head_dim * n_local_heads].view(seq_len, batch, n_local_heads, head_dim)
    k_heads_torch = proj_output[
        :, :, :batch, head_dim * n_local_heads : head_dim * (n_local_heads + n_local_kv_heads)
    ].view(seq_len, batch, n_local_kv_heads, head_dim)
    v_heads_torch = proj_output[:, :, :batch, head_dim * (n_local_heads + n_local_kv_heads) :].view(
        seq_len, batch, n_local_kv_heads, head_dim
    )
    for name, got, ref in (
        ("Q", ttnn.to_torch(q_heads_tt), q_heads_torch),
        ("K", ttnn.to_torch(k_heads_tt), k_heads_torch),
        ("V", ttnn.to_torch(v_heads_tt), v_heads_torch),
    ):
        passing, output_pcc = comp_pcc(got, ref, pcc=0.9999)
        logger.info(f"{name} PCC value: {output_pcc}")
        assert passing, f"{name} mismatch on output grid ({out_x}, {out_y}), overlap={overlap_qk_coregrid}"


@pytest.mark.parametrize(
    "n_q_heads, n_kv_heads, head_dim",
    (
        (64, 8, 128),
        (32, 8, 128),
        (8, 4, 96),
        (32, 8, 64),
    ),
    ids=["n64_8_128", "n32_8_128", "n8_4_96", "n32_8_64"],
)
@pytest.mark.parametrize("batch", (1, 2, 4, 8, 16, 32), ids=["b1", "b2", "b4", "b8", "b16", "b32"])
@pytest.mark.parametrize("parallel_factor", (1, 2, 4, 8), ids=["pf1", "pf2", "pf4", "pf8"])
@pytest.mark.parametrize("is_dram", (False, True), ids=["L1", "DRAM"])
def test_create_head_interleaved(
    n_q_heads,
    n_kv_heads,
    head_dim,
    batch,
    parallel_factor,
    device,
    is_dram,
):
    torch.manual_seed(0)
    n_local_heads = n_q_heads // parallel_factor
    n_local_kv_heads = n_kv_heads // parallel_factor
    if n_local_heads > 32 or n_local_kv_heads == 0:
        pytest.skip("Skipping due to impossible parallelization")
    for i in range(3):
        # multiple loops to test program caching
        run_test_create_head_interleaved(device, n_local_heads, n_local_kv_heads, head_dim, batch, is_dram)


def run_test_create_head_max_width_shard(device, n_local_heads, n_local_kv_heads, head_dim, batch):
    ## Split Heads
    seq_len = 1
    total_heads = n_local_heads + n_local_kv_heads * 2
    # Prepare input
    proj_output = torch.rand(1, seq_len, batch, head_dim * total_heads)
    proj_output_tt = ttnn.from_torch(
        proj_output,
        layout=ttnn.TILE_LAYOUT,
    )
    # Use ttnn shape to get padding of batch
    padded_batch = proj_output_tt.padded_shape[2]
    shard_spec_1_cores_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(0, 0),
            ),
        }
    )
    CREATE_HEAD_INPUT_MEMCFG = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            shard_spec_1_cores_grid,
            [
                padded_batch,
                head_dim * total_heads,
            ],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    HEIGHT_SHARDED_MEMCFG = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)

    proj_output_tt = proj_output_tt.to(device=device, mem_config=CREATE_HEAD_INPUT_MEMCFG)

    # tt operation
    (
        q_heads_tt,  # [seqlen, n_local_heads, bsz, head_dim]
        k_heads_tt,  # [seqlen, n_local_kv_heads, bsz, head_dim]
        v_heads_tt,  # [seqlen, n_local_kv_heads, bsz, head_dim]
    ) = ttnn.experimental.nlp_create_qkv_heads_decode(
        proj_output_tt,
        num_heads=n_local_heads,
        num_kv_heads=n_local_kv_heads,
        memory_config=HEIGHT_SHARDED_MEMCFG,
        # unpadded_batch_size=batch if batch != padded_batch else None,
    )
    logger.info(f"q_heads_tt: {q_heads_tt.shape}, {q_heads_tt.memory_config()}")
    logger.info(f"k_heads_tt: {k_heads_tt.shape}, {k_heads_tt.memory_config()}")
    logger.info(f"v_heads_tt: {v_heads_tt.shape}, {v_heads_tt.memory_config()}")

    # torch operation
    q_heads_torch = proj_output[:, :, :batch, : head_dim * n_local_heads].view(seq_len, batch, n_local_heads, head_dim)
    k_heads_torch = proj_output[
        :, :, :batch, head_dim * n_local_heads : head_dim * (n_local_heads + n_local_kv_heads)
    ].view(seq_len, batch, n_local_kv_heads, head_dim)
    v_heads_torch = proj_output[:, :, :batch, head_dim * (n_local_heads + n_local_kv_heads) :].view(
        seq_len, batch, n_local_kv_heads, head_dim
    )

    # compare
    q_heads_tt_cpu = ttnn.to_torch(q_heads_tt)
    out_pass_q, output_pcc_q = comp_pcc(q_heads_tt_cpu, q_heads_torch, pcc=0.9999)
    logger.info(f"PCC value: {output_pcc_q}")

    k_heads_tt_cpu = ttnn.to_torch(k_heads_tt)
    out_pass_k, output_pcc_k = comp_pcc(k_heads_tt_cpu, k_heads_torch, pcc=0.9999)
    logger.info(f"PCC value: {output_pcc_k}")

    v_heads_tt_cpu = ttnn.to_torch(v_heads_tt)
    out_pass_v, output_pcc_v = comp_pcc(v_heads_tt_cpu, v_heads_torch, pcc=0.9999)
    logger.info(f"PCC value: {output_pcc_v}")

    assert out_pass_q and out_pass_k and out_pass_v


@pytest.mark.parametrize(
    "n_local_heads, n_local_kv_heads, head_dim, batch",
    (
        (8, 1, 128, 32),
        (8, 4, 96, 32),
        (16, 2, 64, 32),
        (8, 1, 128, 16),
        (8, 1, 128, 8),
        (32, 8, 128, 4),
        (64, 8, 96, 1),
    ),
)
def test_create_head_max_width_shard(
    n_local_heads,
    n_local_kv_heads,
    head_dim,
    batch,
    device,
):
    torch.manual_seed(0)

    for i in range(3):
        # multiple loops to test program caching
        run_test_create_head_max_width_shard(device, n_local_heads, n_local_kv_heads, head_dim, batch)


@pytest.mark.parametrize("batch", (1, 8, 16, 32))
@pytest.mark.parametrize(
    "n_local_heads, n_local_kv_heads, head_dim",
    # (10, 7, 32): 24 input cores (8x3). With overlap_coregrid=False the Q/V reader skips K from
    # x=2 over 7 cores, so x has to carry into the next row.
    ((8, 1, 128), (8, 4, 96), (16, 2, 64), (10, 7, 32)),
)
@pytest.mark.parametrize("overlap_coregrid", (True, False))
def test_create_min_width_shard(
    batch,
    n_local_heads,
    n_local_kv_heads,
    head_dim,
    device,
    overlap_coregrid,
):
    torch.manual_seed(0)

    for i in range(3):
        # multiple loops to test program caching
        run_test_create_min_width_shard(
            device=device,
            batch=batch,
            n_local_heads=n_local_heads,
            n_local_kv_heads=n_local_kv_heads,
            head_dim=head_dim,
            overlap_coregrid=overlap_coregrid,
        )

    expected_entries = 1
    assert device.num_program_cache_entries() == expected_entries


@pytest.mark.parametrize("batch", (32,))
@pytest.mark.parametrize(
    "n_local_heads, n_local_kv_heads, head_dim",
    ((8, 1, 128),),
)
@pytest.mark.parametrize("overlap_coregrid", (True, False))
@pytest.mark.parametrize("batch_offset", (0, 8, 16, 24))
@pytest.mark.parametrize("slice_size", (8,))
def test_create_heads_with_slice(
    batch,
    n_local_heads,
    n_local_kv_heads,
    head_dim,
    device,
    overlap_coregrid,
    batch_offset,
    slice_size,
):
    torch.manual_seed(0)
    batch_offset_tensor = torch.tensor([batch_offset], dtype=torch.int32)
    # convert to tt tensor
    batch_offset_tensor_tt = ttnn.from_torch(batch_offset_tensor, device=device, layout=ttnn.TILE_LAYOUT)

    for i in range(3):
        # multiple loops to test program caching
        run_test_create_min_width_shard(
            device=device,
            batch=batch,
            n_local_heads=n_local_heads,
            n_local_kv_heads=n_local_kv_heads,
            head_dim=head_dim,
            overlap_coregrid=overlap_coregrid,
            batch_offset=batch_offset_tensor_tt,
            slice_size=slice_size,
        )
    # BH does s2i and i2s inside of to_device and from_device as device ops
    expected_entries = 1
    assert device.num_program_cache_entries() == expected_entries


@pytest.mark.parametrize("device_params", [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}], indirect=True)
@pytest.mark.parametrize("batch", (1, 8, 16))
@pytest.mark.parametrize(
    "n_local_heads, n_local_kv_heads, head_dim",
    ((8, 1, 128), (16, 2, 64)),
)
@pytest.mark.parametrize("overlap_coregrid", (True, False))
@pytest.mark.parametrize(
    "sub_core_grids",
    (
        ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 9)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 9)),
            }
        ),
    ),
)
def test_create_min_width_shard_subcoregrid(
    device,
    batch,
    n_local_heads,
    n_local_kv_heads,
    head_dim,
    overlap_coregrid,
    sub_core_grids,
):
    torch.manual_seed(0)

    for i in range(3):
        # multiple loops to test program caching
        run_test_create_min_width_shard(
            device=device,
            batch=batch,
            n_local_heads=n_local_heads,
            n_local_kv_heads=n_local_kv_heads,
            head_dim=head_dim,
            overlap_coregrid=overlap_coregrid,
            sub_core_grids=sub_core_grids,
        )
    assert device.num_program_cache_entries() == 1, "Only one Op program cache should exist"


def run_test_create_width_shard_by_head(
    device,
    n_local_heads,
    n_local_kv_heads,
    head_dim,
):
    ## Split Heads
    batch = 16
    seq_len = 1
    total_heads = n_local_heads + n_local_kv_heads * 2
    total_cores = total_heads
    core_x = min(total_cores, 8)
    core_y = max(1, total_cores // core_x)
    # Prepare input
    proj_output = torch.rand(1, seq_len, batch, head_dim * total_heads)

    # TT configs
    shard_spec_n_cores_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(core_x - 1, core_y - 1),
            ),
        }
    )
    CREATE_HEAD_INPUT_MEMCFG = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            shard_spec_n_cores_grid,
            [
                32,
                head_dim,
            ],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    HEIGHT_SHARDED_MEMCFG = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)

    # Prepare tt input
    proj_output_tt = ttnn.from_torch(proj_output, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16).to(
        device=device, mem_config=CREATE_HEAD_INPUT_MEMCFG
    )

    # tt operation
    (
        q_heads_tt,  # [seqlen, n_local_heads, bsz, head_dim]
        k_heads_tt,  # [seqlen, n_local_kv_heads, bsz, head_dim]
        v_heads_tt,  # [seqlen, n_local_kv_heads, bsz, head_dim]
    ) = ttnn.experimental.nlp_create_qkv_heads_decode(
        proj_output_tt,
        num_heads=n_local_heads,
        num_kv_heads=n_local_kv_heads,
        memory_config=HEIGHT_SHARDED_MEMCFG,
    )
    logger.info(f"q_heads_tt: {q_heads_tt.shape}, {q_heads_tt.memory_config()}")
    logger.info(f"k_heads_tt: {k_heads_tt.shape}, {k_heads_tt.memory_config()}")
    logger.info(f"v_heads_tt: {v_heads_tt.shape}, {v_heads_tt.memory_config()}")

    # torch operation
    q_heads_torch = proj_output[:, :, :, : head_dim * n_local_heads].view(seq_len, batch, n_local_heads, head_dim)
    k_heads_torch = proj_output[:, :, :, head_dim * n_local_heads : head_dim * (n_local_heads + n_local_kv_heads)].view(
        seq_len, batch, n_local_kv_heads, head_dim
    )
    v_heads_torch = proj_output[:, :, :, head_dim * (n_local_heads + n_local_kv_heads) :].view(
        seq_len, batch, n_local_kv_heads, head_dim
    )

    # compare
    q_heads_tt_cpu = ttnn.to_torch(q_heads_tt)
    out_pass_q, output_pcc_q = comp_pcc(q_heads_tt_cpu, q_heads_torch)
    logger.info(f"PCC value: {output_pcc_q}")

    k_heads_tt_cpu = ttnn.to_torch(k_heads_tt)
    out_pass_k, output_pcc_k = comp_pcc(k_heads_tt_cpu, k_heads_torch)
    logger.info(f"PCC value: {output_pcc_k}")

    v_heads_tt_cpu = ttnn.to_torch(v_heads_tt)
    out_pass_v, output_pcc_v = comp_pcc(v_heads_tt_cpu, v_heads_torch)
    logger.info(f"PCC value: {output_pcc_v}")

    assert out_pass_q and out_pass_k and out_pass_v


@pytest.mark.parametrize(
    "n_local_heads, n_local_kv_heads, head_dim",
    ((32, 8, 128),),
)
def test_create_width_shard_by_head(
    n_local_heads,
    n_local_kv_heads,
    head_dim,
    device,
):
    torch.manual_seed(0)

    for i in range(3):
        # multiple loops to test program caching
        run_test_create_width_shard_by_head(
            device,
            n_local_heads,
            n_local_kv_heads,
            head_dim,
        )


@pytest.mark.parametrize("device_params", [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}], indirect=True)
@pytest.mark.parametrize("n_local_heads, n_local_kv_heads, head_dim", ((36, 2, 32), (34, 2, 32)))
@pytest.mark.parametrize("overlap_coregrid", (True, False))
def test_create_min_width_shard_subcoregrid_more_than_32_q_heads(
    device, n_local_heads, n_local_kv_heads, head_dim, overlap_coregrid
):
    """Q and KV heads pad to different tile counts once there are more than 32 Q heads."""
    torch.manual_seed(0)
    sub_core_grids = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 7)),
            ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 7)),
        }
    )
    run_test_create_min_width_shard(
        device=device,
        batch=8,
        n_local_heads=n_local_heads,
        n_local_kv_heads=n_local_kv_heads,
        head_dim=head_dim,
        overlap_coregrid=overlap_coregrid,
        sub_core_grids=sub_core_grids,
    )


@pytest.mark.parametrize("batch_offset", (0, 8))
def test_create_head_interleaved_rejects_batch_offset(device, batch_offset, expect_error):
    # The interleaved path reads every user from row 0, so a slice would silently return the wrong users.
    proj_output = torch.rand(1, 1, 32, 64 * (16 + 2 * 4)).bfloat16()
    proj_output_tt = ttnn.from_torch(proj_output, device=device, layout=ttnn.TILE_LAYOUT)
    batch_offset_tt = ttnn.from_torch(
        torch.tensor([batch_offset], dtype=torch.int32), device=device, layout=ttnn.TILE_LAYOUT
    )
    with expect_error(RuntimeError, "require a sharded input"):
        ttnn.experimental.nlp_create_qkv_heads_decode(
            proj_output_tt,
            num_heads=16,
            num_kv_heads=4,
            batch_offset=batch_offset_tt,
            slice_size=8,
            memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        )


@pytest.mark.parametrize("offset_dtype", (ttnn.bfloat16, ttnn.float32))
def test_create_heads_with_slice_rejects_float_batch_offset(device, offset_dtype, expect_error):
    batch, n_local_heads, n_local_kv_heads, head_dim, slice_size = 32, 8, 1, 128, 8
    batch_offset_tt = ttnn.from_torch(
        torch.tensor([8], dtype=torch.float32), dtype=offset_dtype, device=device, layout=ttnn.TILE_LAYOUT
    )
    with expect_error(RuntimeError, "batch_offset must be an integer tensor"):
        run_test_create_min_width_shard(
            device=device,
            batch=batch,
            n_local_heads=n_local_heads,
            n_local_kv_heads=n_local_kv_heads,
            head_dim=head_dim,
            overlap_coregrid=True,
            batch_offset=batch_offset_tt,
            slice_size=slice_size,
        )


@pytest.mark.parametrize("offset_dtype", (ttnn.int32, ttnn.uint32, ttnn.uint16))
def test_create_heads_with_slice_integer_batch_offset(device, offset_dtype):
    torch.manual_seed(0)
    n_local_heads, n_local_kv_heads, head_dim, batch, offset, slice_size = 8, 1, 128, 32, 8, 8
    total_heads = n_local_heads + 2 * n_local_kv_heads
    grid_size = device.compute_with_storage_grid_size()

    in_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(total_heads, grid_size, True),
            [32, head_dim],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    out_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(batch, grid_size, True),
            [32, head_dim],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    proj_output = torch.rand(1, 1, batch, total_heads * head_dim)
    proj_output_tt = ttnn.from_torch(
        proj_output, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_memcfg
    )
    batch_offset_tt = ttnn.from_torch(
        torch.tensor([offset], dtype=torch.int32), dtype=offset_dtype, device=device, layout=ttnn.TILE_LAYOUT
    )

    q, _, _ = ttnn.experimental.nlp_create_qkv_heads_decode(
        proj_output_tt,
        num_heads=n_local_heads,
        num_kv_heads=n_local_kv_heads,
        memory_config=out_memcfg,
        batch_offset=batch_offset_tt,
        slice_size=slice_size,
    )
    q_torch = ttnn.to_torch(q).float()[:, :slice_size, :n_local_heads, :]
    ref = proj_output[0, 0].reshape(batch, -1, head_dim).float()
    assert torch.allclose(q_torch, ref[offset : offset + slice_size, :n_local_heads].unsqueeze(0), atol=1e-2)


@pytest.mark.parametrize(
    "num_shard_cores, shard_tiles, covers_width",
    (
        (5, 2, True),  # 5 x 2 tiles == 10 tiles
        (1, 12, True),  # a single shard wider than the 10 tile input
        (4, 3, False),  # 4 x 3 tiles == 12 tiles, last shard is partial
        (3, 4, False),  # 3 x 4 tiles == 12 tiles, last shard is partial
        (6, 2, False),  # 5 shards cover 10 tiles, the sixth shard is empty
    ),
)
def test_create_heads_width_shard_must_cover_fused_width(
    device, expect_error, num_shard_cores, shard_tiles, covers_width
):
    torch.manual_seed(0)
    n_local_heads, n_local_kv_heads, head_dim, batch = 6, 2, 32, 8
    fused_width = (n_local_heads + 2 * n_local_kv_heads) * head_dim
    grid_size = device.compute_with_storage_grid_size()

    in_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_shard_cores - 1, 0))})
    in_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(in_grid, [32, shard_tiles * 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))}),
            [32, head_dim],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    proj_output = torch.rand(1, 1, batch, fused_width)
    proj_output_tt = ttnn.from_torch(
        proj_output, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_memcfg
    )

    def run():
        return ttnn.experimental.nlp_create_qkv_heads_decode(
            proj_output_tt,
            num_heads=n_local_heads,
            num_kv_heads=n_local_kv_heads,
            overlap_qk_coregrid=True,
            memory_config=out_memcfg,
        )

    if not covers_width:
        with expect_error(RuntimeError, "covered exactly by its shards"):
            run()
        return

    q, k, v = run()
    q_torch = ttnn.to_torch(q).float()[:, :batch, :n_local_heads, :]
    k_torch = ttnn.to_torch(k).float()[:, :batch, :n_local_kv_heads, :]
    v_torch = ttnn.to_torch(v).float()[:, :batch, :n_local_kv_heads, :]
    ref = proj_output[0, 0].reshape(batch, -1, head_dim).float()
    assert torch.allclose(q_torch, ref[:, :n_local_heads].unsqueeze(0), atol=1e-2)
    assert torch.allclose(k_torch, ref[:, n_local_heads : n_local_heads + n_local_kv_heads].unsqueeze(0), atol=1e-2)
    assert torch.allclose(v_torch, ref[:, n_local_heads + n_local_kv_heads :].unsqueeze(0), atol=1e-2)
