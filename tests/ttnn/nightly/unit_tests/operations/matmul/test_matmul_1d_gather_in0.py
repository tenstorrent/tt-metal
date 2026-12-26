# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
from loguru import logger
import ttnn
from tt_py_test_utils_common.utility_functions import is_wormhole_b0, is_blackhole, skip_for_slow_dispatch
import torch
import itertools
from tests.ttnn.utils_for_testing import assert_numeric_metrics
import random
import math
from tracy import signpost

from models.demos.llama3_70b_galaxy.tt.model_config import (
    PREFETCHER_NOC1_GRID,
    PREFETCHER_NOC1_GRID_BH,
)


random.seed(10)


def num_cores_to_rectangle_grid(num_cores, device):
    """
    Find a rectangular core grid size, given an number of cores.

    Return None if rectangle grid is not possible.
    """
    x = device.compute_with_storage_grid_size().x
    while x > 0 and num_cores % x != 0:
        x -= 1

    if x == 0:
        return None

    y = num_cores // x
    return (x, y)


def get_physical_to_logical_core_mapping(device):
    """
    Get a mapping from physical core coords to logical core coords

    Returns a dictionary.
    """
    mapping = {}
    grid = device.compute_with_storage_grid_size()
    for x in range(grid.x):
        for y in range(grid.y):
            physical_core = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            mapping[(physical_core.x, physical_core.y)] = (x, y)
    return mapping


def round_up(a, b):
    """
    Round up a to the nearest multiple of b
    """
    return b * math.ceil(a / b)


# physical coords
PREFETCHER_GRID = [
    (8, 11),
    (8, 9),
    (8, 8),
    (8, 7),
    (8, 5),
    (8, 3),
    (8, 2),
    (8, 1),
    (7, 1),
    (7, 2),
    (7, 3),
    (7, 5),
    (7, 7),
    (7, 8),
    (7, 9),
    (7, 11),
    (3, 11),
    (3, 7),
    (3, 5),
    (3, 1),
    (2, 1),
    (2, 5),
    (2, 7),
    (2, 11),
]

# dram sharded MM output logical coords
PREFETCHER_NOC1_OUTPUT_GRID = [
    (1, 9),
    (2, 9),
    (1, 0),
    (2, 0),
    (1, 4),
    (2, 4),
    (1, 5),
    (2, 5),
    (5, 0),
    (6, 0),
    (5, 9),
    (6, 9),
    (5, 1),
    (6, 1),
    (5, 7),
    (6, 7),
    (5, 6),
    (6, 6),
    (5, 2),
    (6, 2),
    (5, 4),
    (6, 4),
    (5, 5),
    (6, 5),
]

LM_HEAD_32_GRID = list(
    itertools.chain(
        itertools.product([1, 2, 3], range(10)),  # Generates (1,0)-(1,9), (2,0)-(2,9), (3,0)-(3,9)
        itertools.product([5], range(2)),  # Generates (5,0), (5,1)
    )
)


def run_multi_core_matmul_1d(
    device,
    in0_dtype,
    in1_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    activation,
    grid,
    use_arbitrary_cores,
    num_iters,
    output_dtype=None,
    max_dst_tiles=8,
    pcc_threshold=0.98,
    use_physical_to_logical_mapping=True,
    hop_grid=None,
    in1_is_dram_interleaved=False,
    in1_is_in_dram=False,
    untilize_out=False,
):
    assert not has_bias, "Bias not supported for gather_in0 mode."
    if not isinstance(grid, tuple) and not use_arbitrary_cores:
        pytest.skip("Grid is not a tuple and not using arbitrary cores")

    if output_dtype is None:
        output_dtype = in0_dtype

    in0_shape = [1, B, M, K]
    in1_shape = [1, 1, K, N]
    num_cores = grid[0] * grid[1] if isinstance(grid, tuple) else len(grid)

    storage_grid = num_cores_to_rectangle_grid(num_cores, device)
    if storage_grid is None:
        pytest.skip(f"Could not find a rectangle grid for num_cores: {num_cores}")

    M *= B  # Fuse batch always enabled

    K_per_shard = round_up(math.ceil(K / num_cores), ttnn.TILE_SIZE)
    K_padded = K_per_shard * num_cores
    N_per_shard = round_up(math.ceil(N / num_cores), ttnn.TILE_SIZE)
    N_per_shard_in_dram = N_per_shard * 2
    N_padded = N_per_shard * num_cores

    logger.info(f"K_per_shard {K_per_shard}")
    logger.info(f"K_padded {K_padded}")
    logger.info(f"N_per_shard {N_per_shard}")
    logger.info(f"N_padded {N_padded}")

    in0_block_h = M // ttnn.TILE_SIZE
    in0_block_w = K // num_cores // ttnn.TILE_SIZE
    while (K / ttnn.TILE_SIZE) % in0_block_w != 0:
        in0_block_w -= 1

    out_block_h = M // ttnn.TILE_SIZE
    out_block_w = N_padded // num_cores // ttnn.TILE_SIZE

    num_blocks_y = (M // ttnn.TILE_SIZE - 1) // out_block_h + 1
    num_blocks_x = (N_padded // ttnn.TILE_SIZE - 1) // out_block_w + 1
    num_blocks_total = num_blocks_y * num_blocks_x

    if num_blocks_total != num_cores:
        pytest.skip(f"num_blocks_total {num_blocks_total} != num_cores {num_cores}")

    out_subblock_h = 1
    out_subblock_w = max_dst_tiles
    while out_block_w % out_subblock_w != 0:
        out_subblock_w -= 1

    logger.debug("in0 block h w " + str(in0_block_h) + " " + str(in0_block_w))
    logger.debug("in1 block h w " + str(in0_block_w) + " " + str(out_block_w))
    logger.debug("out block h w " + str(out_block_h) + " " + str(out_block_w))
    logger.debug("out subblock h w " + str(out_subblock_h) + " " + str(out_subblock_w))

    if use_arbitrary_cores:
        # x, y
        if isinstance(grid, tuple):  # Generate random grid
            CORE_RANGE = [(x, y) for y in range(storage_grid[1]) for x in range(storage_grid[0])]
            random.shuffle(CORE_RANGE)
        else:  # Use custom grid
            if use_physical_to_logical_mapping:
                mapping = get_physical_to_logical_core_mapping(device)
                CORE_RANGE = [mapping[physical_coord] for physical_coord in grid]
            else:
                CORE_RANGE = grid

        core_range_set = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(
                    ttnn.CoreCoord(x, y),
                    ttnn.CoreCoord(x, y),
                )
                for x, y in CORE_RANGE
            ]
        )
    else:
        core_range_set = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(storage_grid[0] - 1, storage_grid[1] - 1),
                ),
            }
        )

    hop_core_range_set = ttnn.CoreRangeSet([])
    if hop_grid is not None:
        hop_core_range_set = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(x, y),
                    ttnn.CoreCoord(x, y),
                )
                for x, y in hop_grid
            }
        )

    in0_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            core_range_set,
            [M, K_per_shard],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    if in1_is_in_dram:
        if in1_is_dram_interleaved:
            in1_sharded_mem_config = ttnn.DRAM_MEMORY_CONFIG
        else:
            in1_shard_grid = ttnn.CoreCoord(device.dram_grid_size().x - 1, device.dram_grid_size().y - 1)
            in1_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), in1_shard_grid)})
            in1_sharded_mem_config = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.DRAM,
                ttnn.ShardSpec(
                    in1_shard_grid,
                    [K, N_per_shard_in_dram],
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            )
    else:
        in1_sharded_mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                core_range_set,
                [K, N_per_shard],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )

    dram_sharded_output_core_range_set = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(
                ttnn.CoreCoord(x, y),
                ttnn.CoreCoord(x, y),
            )
            for x, y in PREFETCHER_NOC1_OUTPUT_GRID
        ]
    )

    output_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            dram_sharded_output_core_range_set if (in1_is_in_dram and not in1_is_dram_interleaved) else core_range_set,
            [M, N_per_shard],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    in0 = torch.randn(in0_shape)
    in1 = torch.randn(in1_shape)

    in0_t = ttnn.from_torch(
        in0,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=in0_dtype,
        memory_config=in0_sharded_mem_config,
    )
    in1_t = ttnn.from_torch(
        in1,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=in1_dtype,
        memory_config=in1_sharded_mem_config,
    )

    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=storage_grid,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=out_block_h,
        per_core_N=out_block_w,
        fuse_batch=True,
        fused_activation=activation,
        mcast_in0=False,
        gather_in0=True,
        hop_cores=hop_core_range_set,
        untilize_out=untilize_out,
    )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=True,
        fp32_dest_acc_en=fp32_acc_mode,
        packer_l1_acc=packer_l1_acc,
        dst_full_sync_en=True,
    )

    signpost("start")
    with device.cache_entries_counter.measure():
        for _ in range(num_iters):
            output_t = ttnn.matmul(
                in0_t,
                in1_t,
                program_config=program_config,
                memory_config=output_sharded_mem_config,
                compute_kernel_config=compute_kernel_config,
                dtype=output_dtype,
            )
    signpost("stop")
    tt_out = ttnn.to_torch(output_t)
    pt_out = in0 @ in1

    if activation:
        # Map ttnn activation types to PyTorch functions
        if activation == ttnn.UnaryOpType.SILU:
            pt_out = torch.nn.functional.silu(pt_out)
        elif activation == ttnn.UnaryOpType.RELU:
            pt_out = torch.nn.functional.relu(pt_out)
        elif activation == ttnn.UnaryOpType.GELU:
            pt_out = torch.nn.functional.gelu(pt_out)
        elif activation == ttnn.UnaryOpType.TANH:
            pt_out = torch.tanh(pt_out)
        else:
            raise ValueError(f"Unsupported activation type: {activation}")

    if in0_dtype == ttnn.bfloat4_b or in1_dtype == ttnn.bfloat4_b or output_dtype == ttnn.bfloat4_b:
        if activation == ttnn.UnaryOpType.TANH and packer_l1_acc and fp32_acc_mode:
            # See issue #42856
            pcc_threshold = 0.913
        else:
            pcc_threshold = 0.99

        assert_numeric_metrics(
            pt_out,
            tt_out,
            atol=0.049 * K,
            rtol=39.159 * K,
            frobenius_threshold=0.002 * K,
            pcc_threshold=pcc_threshold,
            check_ulp=False,
        )
    elif in0_dtype == ttnn.bfloat8_b or in1_dtype == ttnn.bfloat8_b or output_dtype == ttnn.bfloat8_b:
        assert_numeric_metrics(
            pt_out,
            tt_out,
            atol=0.013 * K,
            rtol=9.439 * K,
            frobenius_threshold=0.001 * K,
            pcc_threshold=0.99,
            check_ulp=False,
        )
    else:
        assert_numeric_metrics(
            pt_out, tt_out, check_allclose=False, check_frobenius=False, pcc_threshold=0.99, check_ulp=False
        )

    # Check program cache
    assert device.cache_entries_counter.total == 1  # Only 1 op


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid",
    [
        (1, 32, 2048, 3584, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, (8, 3)),
        (1, 32, 2048, 16 * 1024, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, False, False, (8, 4)),
        (1, 32, 7520, 8192, ttnn.bfloat8_b, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, True, True, (6, 7)),
    ],
)
@pytest.mark.parametrize(
    "activation",
    [
        None,
    ],
)
@pytest.mark.parametrize(
    "use_arbitrary_cores, hop_grid",
    [
        (False, None),
        (False, [(3, 6)]),
        (True, None),
    ],
)
@pytest.mark.parametrize(
    "in1_is_dram_interleaved",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "num_iters",
    [
        3,
    ],
)
def test_multi_core_matmul_1d_in1_dram_wh(
    device,
    in0_dtype,
    in1_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    activation,
    grid,
    hop_grid,
    use_arbitrary_cores,
    in1_is_dram_interleaved,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        activation,
        grid,
        use_arbitrary_cores,
        num_iters,
        hop_grid=hop_grid,
        in1_is_dram_interleaved=in1_is_dram_interleaved,
        in1_is_in_dram=True,
    )


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid",
    [
        (1, 32, 2048, 1280, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, True, True, (8, 3)),
        (1, 32, 1280, 2048, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, True, True, (8, 3)),
        (1, 32, 2048, 3584, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, False, (8, 3)),
        (1, 32, 2048, 3584, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, False, (8, 3)),
        (1, 32, 3584, 2048, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, True, False, (8, 3)),
        (1, 32, 96, 64, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, (2, 1)),
    ],
)
@pytest.mark.parametrize(
    "activation",
    [
        None,
    ],
)
@pytest.mark.parametrize(
    "use_arbitrary_cores, hop_grid",
    [
        (False, None),
        (False, [(3, 6)]),
    ],
)
@pytest.mark.parametrize(
    "num_iters",
    [
        1,
    ],
)
def test_multi_core_matmul_1d_pad_wh(
    device,
    in0_dtype,
    in1_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    activation,
    grid,
    hop_grid,
    use_arbitrary_cores,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        activation,
        grid,
        use_arbitrary_cores,
        num_iters,
        hop_grid=hop_grid,
    )


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid",
    [
        # # 32, 2304, 3840 (PREFETCHER), only works on TG
        # (1, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, PREFETCHER_GRID),
        # 32, 2304, 3840
        (1, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.LoFi, False, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, False, True, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, True, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, True, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, True, (8, 3)),
        # 256, 1024, 8192
        (1, 256, 1024, 8192, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi4, True, True, (8, 4)),
        # 256, 1024, 8192
        (1, 256, 1024, 8192, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi4, True, True, (8, 4)),
        # # 128, 8192, 2048
        # (1, 128, 8192, 2048, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi2, True, True, (8, 8)),
        # # 128, 8192, 2048
        # (1, 128, 8192, 2048, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi2, True, False, (8, 8)),
        # # 128, 8192, 2048
        # (1, 128, 8192, 2048, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi2, False, True, (8, 8)), # Fails with 0.98 PCC
        # 32, 64, 64
        (1, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, True, True, (2, 1)),
        # 32, 64, 64
        (11, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, True, True, (2, 1)),
        (1, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, True, True, (1, 1)),
        (1, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, False, (1, 1)),
    ],
)
@pytest.mark.parametrize(
    "activation",
    [
        None,
        ttnn.UnaryOpType.SILU,
        ttnn.UnaryOpType.RELU,
        ttnn.UnaryOpType.GELU,
        ttnn.UnaryOpType.TANH,
    ],
)
@pytest.mark.parametrize(
    "use_arbitrary_cores",
    [False, True],
)
@pytest.mark.parametrize(
    "num_iters",
    [1, 3],
)
def test_multi_core_matmul_1d_wh(
    device,
    in0_dtype,
    in1_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    activation,
    grid,
    use_arbitrary_cores,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        activation,
        grid,
        use_arbitrary_cores,
        num_iters,
    )


@pytest.mark.skipif(is_blackhole(), reason="Test suite for WH only")
@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid",
    [
        # Disabled for post-commit
        # (1, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, PREFETCHER_NOC1_GRID),
        (1, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, True, True, (8, 3)),
    ],
)
@pytest.mark.parametrize(
    "hop_grid",
    [
        # [
        #     (3, 6),
        # ],
        [
            (6, 3),
        ],
    ],
)
@pytest.mark.parametrize(
    "activation",
    [
        None,
        ttnn.UnaryOpType.SILU,
        ttnn.UnaryOpType.RELU,
        ttnn.UnaryOpType.GELU,
        ttnn.UnaryOpType.TANH,
    ],
)
@pytest.mark.parametrize(
    "use_arbitrary_cores",
    [False],
)
@pytest.mark.parametrize(
    "num_iters",
    [1, 3],
)
def test_multi_core_matmul_1d_ring_hop_wh(
    device,
    in0_dtype,
    in1_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    activation,
    grid,
    hop_grid,
    use_arbitrary_cores,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        activation,
        grid,
        use_arbitrary_cores,
        num_iters,
        use_physical_to_logical_mapping=False,
        hop_grid=hop_grid,
    )


@pytest.mark.skipif(is_wormhole_b0(), reason="Test suite for GS only")
@pytest.mark.skipif(is_blackhole(), reason="Test suite for GS only")
@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid",
    [
        # 32, 2304, 3840
        (1, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, False, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.LoFi, False, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, False, False, (8, 3)),
        # 32, 2304, 3840
        (3, 32, 2304, 3840, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, False, (8, 3)),
        # 256, 1024, 8192
        (1, 256, 1024, 8192, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi4, False, False, (8, 4)),
        # 128, 8192, 2048
        (1, 128, 4096, 2048, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi2, False, False, (8, 8)),
        # 32, 64, 64
        (1, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, False, (2, 1)),
        # 32, 64, 64
        (11, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, False, (2, 1)),
        (1, 32, 64, 64, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi4, False, False, (1, 1)),
    ],
)
@pytest.mark.parametrize(
    "activation",
    [
        None,
        ttnn.UnaryOpType.SILU,
        ttnn.UnaryOpType.RELU,
        ttnn.UnaryOpType.GELU,
        ttnn.UnaryOpType.TANH,
    ],
)
@pytest.mark.parametrize(
    "use_arbitrary_cores",
    [False, True],
)
@pytest.mark.parametrize(
    "num_iters",
    [1, 3],
)
def test_multi_core_matmul_1d_gs(
    device,
    in0_dtype,
    in1_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    activation,
    grid,
    use_arbitrary_cores,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        activation,
        grid,
        use_arbitrary_cores,
        num_iters,
        pcc_threshold=0.96,
    )


@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, output_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid, in1_is_dram_interleaved, untilize_out",
    [
        (
            1,
            32,
            2048,
            1280,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat16,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            True,
        ),
        (
            1,
            32,
            2048,
            1280,
            ttnn.bfloat16,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            1280,
            2048,
            ttnn.bfloat16,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            2048,
            3584,
            ttnn.bfloat16,
            ttnn.bfloat4_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.LoFi,
            True,
            False,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            3584,
            2048,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            2048,
            16 * 1024,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            LM_HEAD_32_GRID,
            True,
            False,
        ),
    ],
    ids=[
        "qkv_rm",
        "qkv",
        "do",
        "ff13",
        "ff2",
        "lm_head",
    ],
)
@pytest.mark.parametrize(
    "num_iters",
    [50],
)
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_matmul_1d_ring_llama_perf(
    device,
    in0_dtype,
    in1_dtype,
    output_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    grid,
    in1_is_dram_interleaved,
    untilize_out,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    # Only run these tests on unharvested TG
    device_grid = (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y)
    if device_grid != (7, 10):
        pytest.skip("Skipping test_run_prefetcher because it only works with a 7x10 grid")

    if in1_is_dram_interleaved:
        hop_grid = None
    else:
        hop_grid = [
            (3, 6),
        ]

    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        None,  # activation,
        grid,
        True,
        num_iters,
        output_dtype=output_dtype,
        use_physical_to_logical_mapping=False,
        hop_grid=hop_grid,
        in1_is_dram_interleaved=in1_is_dram_interleaved,
        untilize_out=untilize_out,
    )


@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, output_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid, in1_is_dram_interleaved, untilize_out",
    [
        (
            1,
            32,
            1280,
            1280,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat16,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            True,
        ),
        (
            1,
            32,
            1280,
            1280,
            ttnn.bfloat16,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            1024,
            1280,
            ttnn.bfloat16,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            1280,
            3200,
            ttnn.bfloat16,
            ttnn.bfloat4_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.LoFi,
            True,
            False,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            3200,
            1280,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            False,
        ),
        (
            1,
            32,
            2048,
            19456,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            LM_HEAD_32_GRID,
            True,
            False,
        ),
    ],
    ids=[
        "qkv_rm",
        "qkv",
        "do",
        "ff13",
        "ff2",
        "lm_head",
    ],
)
@pytest.mark.parametrize(
    "num_iters",
    [50],
)
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_matmul_1d_ring_qwen_perf(
    device,
    in0_dtype,
    in1_dtype,
    output_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    grid,
    in1_is_dram_interleaved,
    untilize_out,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    # Only run these tests on unharvested TG
    device_grid = (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y)
    if device_grid != (7, 10):
        pytest.skip("Skipping test_run_prefetcher because it only works with a 7x10 grid")

    if in1_is_dram_interleaved:
        hop_grid = None
    else:
        hop_grid = [
            (3, 6),
        ]

    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        None,  # activation,
        grid,
        True,
        num_iters,
        output_dtype=output_dtype,
        use_physical_to_logical_mapping=False,
        hop_grid=hop_grid,
        in1_is_dram_interleaved=in1_is_dram_interleaved,
        untilize_out=untilize_out,
    )


@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, output_dtype, fidelity, packer_l1_acc, fp32_acc_mode, grid, in1_is_dram_interleaved, in1_is_in_dram",
    [
        (
            1,
            32,
            2048,
            16 * 1024,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            True,
            True,
            PREFETCHER_NOC1_GRID,
            False,
            True,
        ),
    ],
    ids=[
        "lm_head",
    ],
)
@pytest.mark.parametrize(
    "num_iters",
    [5],
)
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_matmul_1d_ring_llama_lm_head(
    device,
    in0_dtype,
    in1_dtype,
    output_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    grid,
    in1_is_dram_interleaved,
    in1_is_in_dram,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    # Only run these tests on unharvested TG
    device_grid = (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y)
    if device_grid != (7, 10):
        pytest.skip("Skipping test_run_prefetcher because it only works with a 7x10 grid")

    if in1_is_dram_interleaved:
        hop_grid = None
    else:
        hop_grid = [
            (3, 6),
        ]

    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        None,  # activation,
        grid,
        True,
        num_iters,
        output_dtype=output_dtype,
        use_physical_to_logical_mapping=False,
        hop_grid=hop_grid,
        in1_is_dram_interleaved=in1_is_dram_interleaved,
        in1_is_in_dram=in1_is_in_dram,
    )


@pytest.mark.parametrize(
    "k, a_pad, m, shard_w, ring_size",
    [
        pytest.param(33, 1024, 32, 32, 2, id="a-large"),
        pytest.param(33, float("nan"), 32, 32, 2, id="a-nan"),
        pytest.param(48, float("nan"), 32, 32, 2, id="face-boundary"),
        pytest.param(57, 1024, 32, 32, 2, id="partial-face"),
        pytest.param(64, 1, 32, 32, 2, id="aligned"),
        # Three workers consume the tail at the first, middle and last ring steps.
        pytest.param(176, float("nan"), 64, 64, 3, id="multi-row-rem16"),
        pytest.param(185, 1024, 32, 64, 3, id="two-tiles-rem25"),
        pytest.param(57, 1024, 32, 32, 3, id="empty-shard-hop"),
    ],
)
def test_matmul_1d_gather_in0_k_padding(device, k, a_pad, m, shard_w, ring_size):
    padded_k = round_up(k, ttnn.TILE_SIZE)
    n = ring_size * shard_w
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ring_size - 1, 0))})

    def width_sharded(height):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [height, shard_w], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def padded_view(physical, shape, memory_config):
        full = ttnn.from_torch(
            physical, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config, preserve_nan_values=True
        )
        return ttnn.reshape(full, shape, padded_shape=physical.shape)

    hop_cores = ttnn.CoreRangeSet([])
    b_mem = ttnn.DRAM_MEMORY_CONFIG
    if padded_k < ring_size * shard_w:
        # The last worker has no K tiles and receives the tail through the hop.
        hop = ttnn.CoreCoord(0, 1)
        hop_cores = ttnn.CoreRangeSet({ttnn.CoreRange(hop, hop)})
        b_mem = width_sharded(padded_k)

    config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(ring_size, 1),
        in0_block_w=1,
        out_subblock_h=m // ttnn.TILE_SIZE,
        out_subblock_w=shard_w // ttnn.TILE_SIZE,
        per_core_M=m // ttnn.TILE_SIZE,
        per_core_N=shard_w // ttnn.TILE_SIZE,
        fuse_batch=True,
        mcast_in0=False,
        gather_in0=True,
        hop_cores=hop_cores,
    )
    # Leave B's padding at one so any uncleared A padding contributes to the dot product.
    a = torch.ones(m, padded_k, dtype=torch.bfloat16)
    a[:, k:] = a_pad
    b = torch.ones(padded_k, n, dtype=torch.bfloat16)
    x = padded_view(a, (m, k), width_sharded(m))
    y = padded_view(b, (k, n), b_mem)
    output = ttnn.matmul(x, y, program_config=config, memory_config=width_sharded(m))
    expected = a[:, :k].float() @ b[:k].float()
    torch.testing.assert_close(ttnn.to_torch(output).float(), expected, atol=0, rtol=0)
    torch.testing.assert_close(ttnn.to_torch(x), a[:, :k], atol=0, rtol=0)


@skip_for_slow_dispatch("sub-device managers need fast dispatch")
@pytest.mark.parametrize("a_pad", [1024, float("nan")], ids=["a-large", "a-nan"])
@pytest.mark.parametrize("stream_in1", [False, True], ids=["whole", "stream"])
def test_matmul_1d_gather_in0_k_padding_global_cb(device, a_pad, stream_in1):
    # prefetcher_common imports this module.
    from tests.ttnn.unit_tests.operations.prefetcher_common import make_krow_major_weight
    from tests.ttnn.unit_tests.operations.transformers import test_prefetcher_worker_pipes_minimal as prefetch

    layout = prefetch._MinimalLayout(device, num_receivers=2)
    m, k, padded_k, n = 32, 97, 128, 128
    shard_w = layout.in0_block_w * ttnn.TILE_SIZE
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(layout.receiver_cores, [m, shard_w], ttnn.ShardOrientation.ROW_MAJOR),
    )
    a = torch.ones(m, padded_k, dtype=torch.bfloat16)
    a[:, k:] = a_pad
    x = ttnn.from_torch(a, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem, preserve_nan_values=True)
    x = ttnn.reshape(x, (m, k), padded_shape=a.shape)

    # Repeat each weight's K block so the sender's K order also matches the streaming ring order.
    torch_weights = [torch.ones(padded_k, n, dtype=torch.bfloat16) for _ in range(2)]
    torch_weights[1][::shard_w] = 2
    weights = []
    for b in torch_weights:
        weight = make_krow_major_weight(device, b, layout.num_banks, ttnn.bfloat16)
        weights.append(ttnn.reshape(weight, (k, n), padded_shape=b.shape))
    addrs = prefetch._make_addrs(device, layout, [w.buffer_address() for w in weights])
    # The sender stages three blocks, each spanning both receivers.
    gcb_size = 3 * layout.num_receivers * layout.entry_size
    gcb = ttnn.create_global_circular_buffer(device, layout.sender_receiver_mapping(), gcb_size)
    config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(layout.num_receivers, 1),
        in0_block_w=layout.in0_block_w,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=1,
        per_core_N=2,
        fuse_batch=True,
        mcast_in0=False,
        gather_in0=True,
        num_global_cb_receivers=layout.num_receivers,
        stream_in1=stream_in1,
    )
    with prefetch._Isolation(device, layout) as ctx:
        ttnn.dram_prefetcher(weights + [addrs], num_layers=1, global_cb=gcb)
        ctx.stall_on_workers()
        outputs = ttnn.matmul_batched_weights(
            x, weights, program_config=config, memory_config=mem, global_cb=gcb, sub_device_id=ctx.worker_sub_device_id
        )
        ttnn.synchronize_device(device)

    assert len(outputs) == len(torch_weights)
    for output, b in zip(outputs, torch_weights):
        torch.testing.assert_close(ttnn.to_torch(output).float(), a[:, :k].float() @ b[:k].float(), atol=0, rtol=0)


def test_matmul_gather_in0_fp32_crossblock_reload_precision(device):
    """Precision of fp32 accumulation over a long K reduction in the gather_in0 1D matmul.

    Matrix A (M x K) holds a large constant offset plus a small random signal. Matrix B (K x N) has
    every column summing to zero over K, causing the constant offset from A to contribute nothing to
    A @ B once all the components are summed, so the correct result is small. However, partway through
    the K reduction the running sum is dominated by the offset and is large. If the accumulator
    silently loses precision mid-reduction, rounding those large partial sums destroys the small true
    result and PCC collapses.

    The matmul runs with fp32 accumulation enabled and an fp32 output (see compute_kernel_config
    below), with K and N split across 8 cores so the reduction spans several blocks - the
    configuration whose correctness depends on the partial sums staying at full fp32 precision.
    """
    grid_x, grid_y = 8, 1
    num_cores = grid_x * grid_y
    M, K, N = 32, 2048, 2048  # K,N split across the 8-core ring -> num_blocks = num_cores = 8
    torch.manual_seed(0)

    a = torch.randn(1, 1, M, K) + 1000.0
    b = torch.randn(1, 1, K, N)
    b = b - b.mean(dim=2, keepdim=True)  # each output column sums to 0 over K
    a = a.bfloat16()
    b = b.bfloat16()
    ref = (a.double() @ b.double()).reshape(M, N).float()

    k_per_shard = K // num_cores
    n_per_shard = N // num_cores
    core_range_set = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})

    def width_sharded(shard_hw):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_range_set, shard_hw, ttnn.ShardOrientation.ROW_MAJOR),
        )

    a_t = ttnn.from_torch(
        a, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=width_sharded([M, k_per_shard])
    )
    b_t = ttnn.from_torch(
        b, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=width_sharded([K, n_per_shard])
    )

    out_block_w = N // num_cores // ttnn.TILE_SIZE  # 8 tiles; out_subblock_w=4 -> 2 subblocks -> spill
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
        in0_block_w=K // num_cores // ttnn.TILE_SIZE,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=M // ttnn.TILE_SIZE,
        per_core_N=out_block_w,
        fuse_batch=True,
        mcast_in0=False,
        gather_in0=True,
    )
    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=True,
    )

    out = ttnn.matmul(
        a_t,
        b_t,
        program_config=program_config,
        memory_config=width_sharded([M, n_per_shard]),
        compute_kernel_config=compute_kernel_config,
        dtype=ttnn.float32,
    )
    out = ttnn.to_torch(out).reshape(M, N).float()

    assert_numeric_metrics(
        ref,
        out,
        pcc_threshold=0.99,
        frobenius_threshold=0.2,
        check_allclose=False,
        check_pcc=True,
        check_frobenius=True,
        check_ulp=False,
    )


# Intra-chip gather_in0 ring matmul on the Blackhole ring geometry (cols 1-3, rows 0-7,
# hop core (3,8)) with in1 in L1, covering the four decoder matmul shapes. No CCL and no
# DRAM-prefetcher global CB, so this exercises the ring NoC routing in isolation.
@pytest.mark.parametrize("has_bias", [False], ids=["no_bias"])
@pytest.mark.parametrize(
    "B, M, K, N, in0_dtype, in1_dtype, output_dtype, fidelity, packer_l1_acc, fp32_acc_mode",
    [
        (1, 32, 1280, 1280, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat16, ttnn.MathFidelity.HiFi2, True, True),
        (1, 32, 1024, 1280, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, True, True),
        (1, 32, 1280, 3200, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.MathFidelity.LoFi, True, False),
        (1, 32, 3200, 1280, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, True, True),
    ],
    ids=["qkv", "do", "ff13", "ff2"],
)
@pytest.mark.parametrize("num_iters", [10])
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_matmul_1d_ring_qwen_bh(
    device,
    in0_dtype,
    in1_dtype,
    output_dtype,
    fidelity,
    has_bias,
    fp32_acc_mode,
    packer_l1_acc,
    B,
    M,
    K,
    N,
    num_iters,
    function_level_defaults,
):
    torch.manual_seed(0)
    device_grid = (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y)
    if device_grid != (12, 10):
        pytest.skip(f"BH ring isolation harness expects a 12x10 grid, got {device_grid}")

    run_multi_core_matmul_1d(
        device,
        in0_dtype,
        in1_dtype,
        fidelity,
        has_bias,
        fp32_acc_mode,
        packer_l1_acc,
        B,
        M,
        K,
        N,
        None,  # activation
        PREFETCHER_NOC1_GRID_BH,
        True,  # use_arbitrary_cores
        num_iters,
        output_dtype=output_dtype,
        use_physical_to_logical_mapping=False,
        hop_grid=[(3, 8)],
        in1_is_dram_interleaved=False,
        in1_is_in_dram=False,
    )
