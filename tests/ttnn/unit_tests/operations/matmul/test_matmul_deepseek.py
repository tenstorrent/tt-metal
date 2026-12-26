# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

from loguru import logger
import pytest
import torch
import math
import ttnn

from tests.ttnn.unit_tests.operations.matmul.test_matmul import pad_to_dram_banks
from tt_py_test_utils_common.utility_functions import comp_pcc, skip_for_blackhole
from tests.ttnn.utils_for_testing import assert_numeric_metrics


def pad_batch_to_dram_banks(batch, num_dram_banks=12):
    """Pad batch dimension to be divisible by number of DRAM banks."""
    if batch % num_dram_banks == 0:
        return batch
    padded_batch = ((batch + num_dram_banks - 1) // num_dram_banks) * num_dram_banks
    return padded_batch


def pad_to_tile(dim, tile_size):
    """Pad dimension to be a multiple of tile size."""
    if dim % tile_size == 0:
        return dim
    return ((dim + tile_size - 1) // tile_size) * tile_size


def get_tile_size_bytes(dtype):
    """
    Return tile size in bytes for a given TTNN dtype.
    The values are chosen to match hardware tile formats:
      - bfloat16 tiles: 2048B
      - float32 tiles: 4096B
      - bfloat8_b tiles: 1088B
    For unknown dtypes, fall back to 2048B, which is safe for bf16‑sized tiles
    and conservative for smaller formats.
    """
    # Importing dtypes via ttnn keeps this helper local to the test.
    if dtype in (
        ttnn.bfloat16,
        getattr(ttnn, "float16", None),
    ):
        return 2048
    # Explicit handling for fp32 accumulation / tiles.
    if dtype in (
        getattr(ttnn, "float32", None),
        getattr(ttnn, "bfloat32", None),
    ):
        return 4096
    # Compressed / narrower tiles such as bfloat8_b.
    if getattr(ttnn, "bfloat8_b", None) is not None and dtype == ttnn.bfloat8_b:
        return 1088
    # Fallback: assume bf16‑sized tiles.
    return 2048


def _run_matmul_2d_interleaved_in0_sharded_in1(
    device,
    batch,
    seq_len,
    k,
    n,
    in0_dtype=ttnn.bfloat16,
    in1_dtype=ttnn.bfloat8_b,
    out_dtype=ttnn.bfloat16,
    has_bias=False,
    bias_dtype=None,
    num_dram_banks=12,
    expected_pcc=0.999,
):
    """
    Run matmul with DRAM interleaved in0 and DRAM sharded in1 using
    MatmulMultiCoreReuseMultiCastProgramConfig (2D multicast).
    batch == 1: in1 WIDTH_SHARDED in DRAM, fuse_batch=True
    batch > 1: in1 HEIGHT_SHARDED in DRAM, fuse_batch=False
    """
    if bias_dtype is None:
        bias_dtype = in1_dtype
    torch.manual_seed(0)
    tile_h = 32
    tile_w = 32

    # --- Hardware Validation ---
    device_banks = device.dram_grid_size().x
    if device_banks < num_dram_banks:
        pytest.skip(f"Device has {device_banks} DRAM banks, need {num_dram_banks}")

    bias_torch = None
    bias_t = None

    # ==========================================
    # 1. TENSOR SETUP & MEMORY SHARDING
    # ==========================================
    if batch == 1:
        # UNBATCHED PATH: Shard the weights (in1) across the N dimension (Width)
        n_padded = pad_to_dram_banks(n, tile_w, tile_w * num_dram_banks)

        in0_shape = [1, 1, seq_len, k]
        in1_shape = [1, 1, k, n]

        in0 = torch.randn(in0_shape, dtype=torch.bfloat16)
        in1 = torch.randn(in1_shape, dtype=torch.bfloat16)

        # in0 is always Standard DRAM Interleaved
        in0_t = ttnn.from_torch(
            in0,
            dtype=in0_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # in1 requires a specific Shard Specification defining how it breaks across cores
        # Use tile-padded k because TILE_LAYOUT pads the tensor's K dim to next multiple of 32
        in1_shard_shape = [pad_to_tile(k, tile_w), n_padded // num_dram_banks]
        in1_shard_grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))}
        )
        in1_shard_spec = ttnn.ShardSpec(in1_shard_grid, in1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        in1_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, in1_shard_spec
        )
        in1_t = ttnn.from_torch(
            in1,
            dtype=in1_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=in1_memory_config,
        )

        if has_bias:
            bias_shape = [1, 1, 1, n]
            bias_torch = torch.randn(bias_shape, dtype=torch.bfloat16)
            bias_t = ttnn.from_torch(
                bias_torch,
                dtype=bias_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
    else:
        # BATCHED PATH: Shard the weights (in1) across the Batch dimension (Height)
        batch_padded = pad_batch_to_dram_banks(batch, num_dram_banks)
        batches_per_bank = batch_padded // num_dram_banks
        k_padded = pad_to_tile(k, tile_w)
        n_padded = pad_to_tile(n, tile_w)

        in0_orig = torch.randn([1, batch, seq_len, k], dtype=torch.bfloat16)
        in1_orig = torch.randn([1, batch, k, n], dtype=torch.bfloat16)

        in0_t = ttnn.from_torch(
            in0_orig,
            dtype=in0_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        dram_shard_grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))}
        )
        in1_shard_shape = [batches_per_bank * k_padded, n_padded]
        in1_shard_spec = ttnn.ShardSpec(dram_shard_grid, in1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        in1_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, in1_shard_spec
        )
        in1_t = ttnn.from_torch(
            in1_orig,
            dtype=in1_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=in1_memory_config,
        )

    # ==========================================
    # 2. HARDWARE GRID & CACHE MATH
    # ==========================================
    # Pad to tile boundaries to match what TILE_LAYOUT produces on device
    seq_len_padded = pad_to_tile(seq_len, tile_h)
    k_tiled = pad_to_tile(k, tile_w)
    n_tiled = pad_to_tile(n, tile_w)

    # Calculate how many 32x32 tiles make up the (padded) matrices
    device_grid = device.compute_with_storage_grid_size()
    M_tiles = seq_len_padded // tile_h
    K_tiles = k_tiled // tile_w
    N_tiles = n_tiled // tile_w

    # Determine the compute grid shape (grid_x and grid_y) by finding the largest
    # number of cores that evenly divide the Output Matrix dimensions (N and M).
    grid_x = 1
    for x in range(min(device_grid.x, N_tiles), 0, -1):
        if N_tiles % x == 0:
            grid_x = x
            break

    grid_y = 1
    for y in range(min(device_grid.y, M_tiles), 0, -1):
        if M_tiles % y == 0:
            grid_y = y
            break

    # Calculate workload per core
    in0_block_h = M_tiles // grid_y
    out_block_w = N_tiles // grid_x
    per_core_M = in0_block_h
    per_core_N = out_block_w

    # Calculate in0_block_w: Finds the largest chunk of the K dimension we can
    # process at once without overflowing the Circular Buffers (CBs) on the chip.
    max_cb_tiles = 256
    in0_block_w = K_tiles
    while in0_block_w > 1:
        if K_tiles % in0_block_w == 0 and in0_block_w * out_block_w * 2 <= max_cb_tiles:
            break
        in0_block_w -= 1
    while in0_block_w > 1 and in0_block_h * in0_block_w * 2 > max_cb_tiles:
        in0_block_w = in0_block_w // 2
        if K_tiles % in0_block_w != 0:
            while in0_block_w > 1 and K_tiles % in0_block_w != 0:
                in0_block_w -= 1

    # Calculate out_block_h: Ensures the final output and intermediate fp32 math
    # fits inside the ~1.2MB L1 cache limit of the cores.
    max_l1_usage = 1200 * 1024
    out_block_h = in0_block_h

    # Compute per‑dtype tile sizes for more accurate CB and L1 usage estimates.
    in0_tile_bytes = get_tile_size_bytes(in0_dtype)
    in1_tile_bytes = get_tile_size_bytes(in1_dtype)
    out_tile_bytes = get_tile_size_bytes(out_dtype)

    for candidate_h in range(in0_block_h, 0, -1):
        if in0_block_h % candidate_h != 0:
            continue
        # in0_cb and in1_cb depend on the input dtypes.
        in0_cb = candidate_h * in0_block_w * 2 * in0_tile_bytes
        in1_cb = out_block_w * in0_block_w * 2 * in1_tile_bytes
        # interm0_cb is fp32 accumulation; use the fp32 tile size from the helper.
        interm0_cb = candidate_h * out_block_w * get_tile_size_bytes(getattr(ttnn, "float32", ttnn.bfloat16))
        # Output CB usage depends on the output dtype.
        output_cb = candidate_h * out_block_w * out_tile_bytes
        total = in0_cb + in1_cb + interm0_cb + output_cb
        if total <= max_l1_usage:
            out_block_h = candidate_h
            break

    # Calculate subblock dimensions (Hardware limitation: h * w must be <= 4)
    out_subblock_w = 1
    for sw in range(min(out_block_w, 4), 0, -1):
        if out_block_w % sw == 0:
            out_subblock_w = sw
            break
    max_sh = 4 // out_subblock_w
    out_subblock_h = 1
    for sh in range(min(out_block_h, max_sh), 0, -1):
        if out_block_h % sh == 0:
            out_subblock_h = sh
            break

    # ==========================================
    # 3. EXECUTION & VALIDATION
    # ==========================================
    program_config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid_x, grid_y),
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        out_block_h=out_block_h,
        out_block_w=out_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=(batch == 1),
    )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    assert not (
        has_bias and batch != 1
    ), "Batched matmul with bias not supported in _run_matmul_2d_interleaved_in0_sharded_in1; use batch == 1 or disable bias."

    if has_bias:
        output_t = ttnn.linear(
            in0_t,
            in1_t,
            bias=bias_t,
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=out_dtype,
            compute_kernel_config=compute_kernel_config,
        )
    else:
        output_t = ttnn.matmul(
            in0_t,
            in1_t,
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=out_dtype,
            compute_kernel_config=compute_kernel_config,
        )

    output_tensor = ttnn.to_torch(output_t)
    if batch == 1:
        # Slice padded output back to original logical dimensions
        output_tensor = output_tensor[:, :, :seq_len, :n]
        pt_out = torch.matmul(in0, in1)
        if has_bias:
            num_bias_repeats = seq_len
            bias_repeated = torch.repeat_interleave(bias_torch, num_bias_repeats, dim=2)
            bias_repeated = bias_repeated[:, :, :seq_len, :]  # match pt_out length (padded repeat can exceed)
            pt_out = pt_out + bias_repeated
    else:
        output_tensor = output_tensor[:, :batch, :seq_len, :n]
        pt_out = torch.matmul(in0_orig, in1_orig)

    assert_numeric_metrics(
        pt_out,
        output_tensor,
        atol=0.1 * k,
        rtol=20.75 * k,
        frobenius_threshold=0.001 * k,
        pcc_threshold=expected_pcc,
        check_ulp=False,
    )


@skip_for_blackhole("Deepseek tests target Wormhole")
@pytest.mark.parametrize(
    "test_case",
    [
        # qkv_a Roofline 8.4, achieve 13.2
        # Compute bound -> could be 10.7us
        # Perhaps tweak transaction IDs, go ahead by 3 transactions instead of 2?
        {
            "m": 32,
            "k": 896,
            "n": 2112,  # pads to 2304 (72 tiles), out_core_grid must divide 72
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (1, 7),
            "out_core_grid": (1, 8),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.999,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # wq_b Roofline 21, achieves 23
        {
            "m": 32,
            "k": 1536,
            "n": 3072,  # already aligned (96 tiles), out_core_grid must divide 96
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (2, 8),
            "out_core_grid": (2, 8),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.999,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # wo Roofline 64.99, achieve 93
        # Can achieve 83 with in0_block_w // 2. This maps to ~250GBps
        {
            "m": 32,
            "k": 16384,
            "n": 896,  # pads to 1152 (36 tiles), out_core_grid must divide 36
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (1, 8),
            "out_core_grid": (1, 6),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.999,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # llama shape
        {
            "m": 32,
            "k": 8192,
            "n": 1280,  # pads to 1536 (48 tiles), out_core_grid must divide 48
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (1, 8),
            "out_core_grid": (1, 8),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.999,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # mlp ff1 / ff3
        {
            "m": 32,
            "k": 7168,
            "n": 3584,  # pads to 3840 (120 tiles), out_core_grid must divide 120
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (7, 8),
            "out_core_grid": (5, 8),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat4_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.99,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # mlp ff2
        {
            "m": 32,
            "k": 3584,
            "n": 7168,  # pads to 7296 (228 tiles), out_core_grid must divide 228
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (7, 8),
            "out_core_grid": (2, 6),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat4_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.99,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # moe gate
        {
            "m": 16,
            "k": 7168,
            "n": 256,  # pads to 384 (12 tiles), out_core_grid must divide 12
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (7, 8),
            "out_core_grid": (1, 4),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat4_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.99,
            "in0_tile_h": 16,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 16,
            "out_tile_w": 32,
        },
        # shared expert ff1 / ff3
        {
            "m": 32,
            "k": 7168,
            "n": 384,  # already aligned (12 tiles), out_core_grid must divide 12
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (7, 8),
            "out_core_grid": (2, 6),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat4_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.99,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # shared expert ff2
        {
            "m": 32,
            "k": 256,
            "n": 7168,  # pads to 7296 (228 tiles), out_core_grid must divide 228
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (1, 8),
            "out_core_grid": (2, 6),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat4_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.99,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
        # lm heads
        {
            "m": 32,
            "k": 7168,
            "n": 16512,  # already aligned (516 tiles), out_core_grid must divide 516
            "in0_shard_strategy": ttnn.ShardStrategy.WIDTH,
            "in0_core_grid": (7, 8),
            "out_core_grid": (2, 6),
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat4_b,
            "out_dtype": ttnn.bfloat16,
            "expected_pcc": 0.99,
            "in0_tile_h": 32,
            "in0_tile_w": 32,
            "in1_tile_h": 32,
            "in1_tile_w": 32,
            "out_tile_h": 32,
            "out_tile_w": 32,
        },
    ],
    ids=[
        "qkv_a",
        "wq_b",
        "wo",
        "llama",
        "mlp_ff1_ff3",
        "mlp_ff2",
        "moe_gate",
        "shared_expert_ff1_ff3",
        "shared_expert_mlp_ff2",
        "lm_heads",
    ],
)
@pytest.mark.parametrize("num_iters", [1])
def test_matmul_l1_dram_sharded(device, test_case, num_iters):
    """
    Test matmul with L1 sharded input1 and DRAM sharded input2.
    Supports both HEIGHT and WIDTH sharding strategies for input1.
    """
    torch.manual_seed(0)

    # Extract test case parameters
    m = test_case["m"]
    k = test_case["k"]
    n = test_case["n"]
    in0_shard_strategy = test_case["in0_shard_strategy"]
    in0_core_grid_y, in0_core_grid_x = test_case["in0_core_grid"]
    out_core_grid_y, out_core_grid_x = test_case["out_core_grid"]
    in0_dtype = test_case["in0_dtype"]
    in1_dtype = test_case["in1_dtype"]
    out_dtype = test_case["out_dtype"]
    expected_pcc = test_case["expected_pcc"]
    in0_tile_h = test_case["in0_tile_h"]
    in0_tile_w = test_case["in0_tile_w"]
    in1_tile_h = test_case["in1_tile_h"]
    in1_tile_w = test_case["in1_tile_w"]
    out_tile_h = test_case["out_tile_h"]
    out_tile_w = test_case["out_tile_w"]

    # Tensor shapes
    in0_shape = [1, 1, m, k]
    in1_shape = [1, 1, k, n]

    # DRAM configuration - 12 banks
    num_dram_banks = 12
    n_padded = pad_to_dram_banks(n, in1_tile_w, in1_tile_w * num_dram_banks)
    in1_shard_shape = [k, n_padded // num_dram_banks]

    # Core grid configurations
    in0_core_grid = ttnn.CoreGrid(y=in0_core_grid_y, x=in0_core_grid_x)
    out_core_grid = ttnn.CoreGrid(y=out_core_grid_y, x=out_core_grid_x)
    num_in0_cores = in0_core_grid_y * in0_core_grid_x
    num_out_cores = out_core_grid_y * out_core_grid_x

    # Calculate program config parameters based on sharding strategy
    if in0_shard_strategy == ttnn.ShardStrategy.WIDTH:
        # WIDTH sharding: shard along K dimension
        in0_block_w = k // num_in0_cores // in0_tile_w
    else:  # HEIGHT sharding
        # HEIGHT sharding: shard along M dimension
        in0_block_w = k // in0_tile_w
    per_core_M = m // out_tile_h
    # Calculate per_core_N ensuring we don't exceed available cores
    # The code calculates: num_blocks_x = ((N_tiles - 1) / per_core_N) + 1
    # and num_cores = num_blocks_x * num_blocks_y
    # We need to ensure num_cores <= available cores (64 for 8x8 grid)
    N_tiles = n_padded // out_tile_w
    M_tiles = m // out_tile_h
    num_blocks_y = ((M_tiles - 1) // per_core_M) + 1
    # Maximum number of blocks in x direction to stay within available cores
    # Use device grid size (typically 8x8 = 64 cores) as the limit
    device_grid_size = device.compute_with_storage_grid_size()
    max_available_cores = device_grid_size.x * device_grid_size.y
    max_num_blocks_x = max_available_cores // num_blocks_y if num_blocks_y > 0 else max_available_cores
    if max_num_blocks_x == 0:
        max_num_blocks_x = 1
    # Calculate minimum per_core_N to ensure num_blocks_x <= max_num_blocks_x
    # num_blocks_x = ((N_tiles - 1) / per_core_N) + 1 <= max_num_blocks_x
    # Solving: per_core_N >= ceil((N_tiles - 1) / (max_num_blocks_x - 1))
    if max_num_blocks_x > 1:
        min_per_core_N = ((N_tiles - 1) // (max_num_blocks_x - 1)) + 1
    else:
        min_per_core_N = N_tiles
    # Use the larger of the two: what we want for sharding vs what fits in available cores
    desired_per_core_N = n_padded // num_out_cores // out_tile_w
    per_core_N = max(min_per_core_N, desired_per_core_N)

    # Create torch tensors
    in0 = torch.randn(in0_shape, dtype=torch.bfloat16)
    in1 = torch.randn(in1_shape, dtype=torch.bfloat16)

    # Input1: L1 sharded memory config (HEIGHT or WIDTH)
    in0_memory_config = ttnn.create_sharded_memory_config(
        in0_shape,
        core_grid=in0_core_grid,
        strategy=in0_shard_strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((in0_tile_h, in0_tile_w)),
        dtype=in0_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in0_memory_config,
    )

    # Input2: DRAM width-sharded memory config (always 12 banks)
    in1_shard_grid = ttnn.CoreCoord(num_dram_banks - 1, 0)
    in1_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), in1_shard_grid)})
    in1_shard_spec = ttnn.ShardSpec(in1_shard_grid, in1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    in1_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, in1_shard_spec)
    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((in1_tile_h, in1_tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in1_memory_config,
    )

    # Output: L1 width-sharded (shard spec computed by the op)
    out_memory_config = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG

    # Program config
    program_config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fused_activation=None,
    )

    # Compute kernel config
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    for itr in range(num_iters):
        output_t = ttnn.matmul(
            in0_t,
            in1_t,
            program_config=program_config,
            memory_config=out_memory_config,
            dtype=out_dtype,
            compute_kernel_config=compute_kernel_config,
            output_tile=ttnn.Tile((out_tile_h, out_tile_w)),
        )

        if itr != num_iters - 1:
            output_t.deallocate()

    # Validate output memory config
    assert output_t.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert output_t.memory_config().buffer_type == ttnn.BufferType.L1

    # Convert to torch and validate
    output_tensor = ttnn.to_torch(output_t)
    pt_out = in0 @ in1

    pcc_passed, pcc_message = comp_pcc(pt_out, output_tensor, expected_pcc)
    logger.info(pcc_message)
    if in1_dtype == ttnn.bfloat4_b or out_dtype == ttnn.bfloat4_b:
        assert_numeric_metrics(
            pt_out,
            output_tensor,
            atol=0.0347 * k,
            rtol=24.625 * k,
            frobenius_threshold=0.0005 * k,
            pcc_threshold=0.99,
            check_ulp=False,
        )
    elif in1_dtype == ttnn.bfloat8_b or out_dtype == ttnn.bfloat8_b:
        assert_numeric_metrics(
            pt_out,
            output_tensor,
            atol=0.0028 * k,
            rtol=1.5 * k,
            frobenius_threshold=0.0001 * k,
            pcc_threshold=0.99,
            check_ulp=False,
        )
    else:
        assert_numeric_metrics(pt_out, output_tensor, pcc_threshold=0.99, check_ulp=False)


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "batch": 48,
            "m": 64,
            "k": 32,
            "n": 96,
            "tile_h": 32,
            "tile_w": 32,
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
        },
        {
            "batch": 12,
            "m": 32,
            "k": 128,
            "n": 64,
            "tile_h": 32,
            "tile_w": 32,
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
        },
        {
            "batch": 7,
            "m": 32,
            "k": 32,
            "n": 32,
            "tile_h": 32,
            "tile_w": 32,
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
        },
        # wkv_b1 takes roughly 19us. Compute bound, could be 15us
        {
            "batch": 16,  # Pads to 24 (Wormhole) or 21 (Blackhole)
            "m": 32,
            "k": 128,
            "n": 512,
            "tile_h": 32,
            "tile_w": 32,
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
        },
        # wkv_b2 takes roughly 63us. Compute bound, could be 45us.
        {
            "batch": 128,  # Pads to 132 (Wormhole) or 133 (Blackhole)
            "m": 4,
            "k": 512,
            "n": 128,
            "tile_h": 4,  # Tiny tile needed to avoid padding
            "tile_w": 32,
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
        },
    ],
    ids=[
        "batch48_m64_n96_k32",
        "wh_sanity",
        "bh_sanity",
        "wkv_b1",
        "wkv_b2",
    ],
)
def test_matmul_batched_dram_sharded(device, test_case):
    """
    Test for Batch-Sharded DRAM Matmul.

    Batched matmul: [1, B, M, K] x [1, B, K, N] = [1, B, M, N]

    Batch sharding layout - each worker handles B/num_cores complete matmuls:
    - in0: L1 sharded by batch - each core has batches_per_core complete [M, K] matrices
    - in1: DRAM sharded by batch - each bank has batches_per_core complete [K, N] matrices
    - output: L1 sharded by batch - each core outputs batches_per_core complete [M, N] matrices
    """
    torch.manual_seed(0)

    # Extract test case parameters
    # Note: test case dict keys "k" and "n" are swapped relative to standard convention
    # "n" in dict = contracted dimension = K, "k" in dict = output cols = N
    batch = test_case["batch"]
    m = test_case["m"]
    k = test_case["k"]  # contracted dimension (cols of A, rows of B)
    n = test_case["n"]  # output cols (cols of B)
    tile_h = test_case["tile_h"]
    tile_w = test_case["tile_w"]
    in0_dtype = test_case["in0_dtype"]
    in1_dtype = test_case["in1_dtype"]
    expected_pcc = test_case["expected_pcc"]

    # Get the optimal DRAM bank-to-worker core assignment from the device.
    # The factory uses this same assignment to map workers to DRAM banks.
    optimal_worker_cores = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)

    num_dram_banks = len(optimal_worker_cores)
    num_in0_cores = num_dram_banks
    num_out_cores = num_dram_banks

    # Pad batch to be divisible by num_dram_banks (required for even sharding)
    batch_padded = pad_batch_to_dram_banks(batch, num_dram_banks)

    # Pad m, k, n to tile dimensions (required for tile-aligned shards)
    m_padded = pad_to_tile(m, tile_h)
    k_padded = pad_to_tile(k, tile_w)
    n_padded = pad_to_tile(n, tile_w)

    batches_per_core_in0 = batch_padded // num_in0_cores
    batches_per_core_out = batch_padded // num_out_cores

    # Shapes with padded dimensions: [1, B_padded, M_padded, K_padded] x [1, B_padded, K_padded, N_padded] = [1, B_padded, M_padded, N_padded]
    in0_shape_padded = [1, batch_padded, m_padded, k_padded]
    in1_shape_padded = [1, batch_padded, k_padded, n_padded]

    # Create random input data at original size
    in0_orig = torch.randn([1, batch, m, k], dtype=torch.bfloat16)
    in1_orig = torch.randn([1, batch, k, n], dtype=torch.bfloat16)

    # Pad tensors to padded dimensions (pad with zeros)
    in0 = torch.zeros(in0_shape_padded, dtype=torch.bfloat16)
    in0[:, :batch, :m, :k] = in0_orig
    in1 = torch.zeros(in1_shape_padded, dtype=torch.bfloat16)
    in1[:, :batch, :k, :n] = in1_orig

    # Use optimal worker cores for L1 shard grids - this ensures the shard ordering
    # matches the factory's worker ordering (critical for correct data routing!)
    in0_shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in optimal_worker_cores]
    )

    # Output L1 shard grid - same cores as input
    out_shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in optimal_worker_cores]
    )

    # DRAM shard grid: 12 DRAM banks (1D grid from 0 to 11)
    dram_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))})

    # in0: L1 sharded by batch
    # Each core gets batches_per_core_in0 complete [M_padded, K_padded] matrices
    # Shard shape: [batches_per_core_in0 * M_padded, K_padded]
    in0_shard_shape = [batches_per_core_in0 * m_padded, k_padded]
    in0_shard_spec = ttnn.ShardSpec(in0_shard_grid, in0_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    in0_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, in0_shard_spec)

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, tile_w)),
        dtype=in0_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in0_memory_config,
    )

    # in1: DRAM sharded by batch across 12 DRAM banks
    # Each DRAM bank gets batches_per_dram_bank complete [K_padded, N_padded] matrices
    # Shard shape: [batches_per_dram_bank * K_padded, N_padded]
    batches_per_dram_bank = batch_padded // num_dram_banks
    in1_shard_shape = [batches_per_dram_bank * k_padded, n_padded]
    in1_shard_spec = ttnn.ShardSpec(dram_shard_grid, in1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    in1_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, in1_shard_spec)

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),  # in1 tile height must be 32 (inner dim constraint)
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in1_memory_config,
    )

    # Output: L1 sharded by batch
    # Each core outputs batches_per_core_out complete [M_padded, N_padded] matrices
    # Shard shape: [batches_per_core_out * M_padded, N_padded]
    out_shard_shape = [batches_per_core_out * m_padded, n_padded]
    out_shard_spec = ttnn.ShardSpec(out_shard_grid, out_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    out_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, out_shard_spec)

    # Program config for batch sharding:
    # - in0_block_w: K_padded tiles per block (inner loop over K dimension)
    # - per_core_M: M_padded tiles per matmul (full M)
    # - per_core_N: N_padded tiles per matmul (full N) - output width
    in0_block_w = k_padded // tile_w
    per_core_M = m_padded // tile_h
    per_core_N = n_padded // tile_w

    program_config = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fused_activation=None,
    )

    # Run batched matmul
    output_t = ttnn.matmul(
        in0_t,
        in1_t,
        program_config=program_config,
        memory_config=out_memory_config,
        dtype=ttnn.bfloat16,
        output_tile=ttnn.Tile((tile_h, tile_w)),  # Output tile matches in0 tile height
    )

    # Validate
    output_tensor = ttnn.to_torch(output_t)

    # Slice off padding from output to get original dimensions [1, batch, m, n]
    output_tensor = output_tensor[:, :batch, :m, :n]

    # PyTorch batched matmul using original (unpadded) tensors
    pt_out = torch.matmul(in0_orig, in1_orig)

    # Lower PCC threshold due to bfloat8_b weights (lower precision than bfloat16)
    assert_numeric_metrics(
        pt_out,
        output_tensor,
        atol=0.0235 * k,
        rtol=27.875 * k,
        frobenius_threshold=0.0007 * k,
        pcc_threshold=expected_pcc,
        check_ulp=False,
    )


@pytest.mark.parametrize(
    "k, a_pad, m, in0_block_w, batches_per_core",
    [
        pytest.param(1, 1024, 32, 1, 1, id="a-large"),
        pytest.param(1, float("nan"), 32, 1, 1, id="a-nan"),
        pytest.param(32, 1, 32, 1, 1, id="aligned"),
        pytest.param(48, float("nan"), 64, 2, 2, id="multi-row-rem16"),
        pytest.param(57, 1024, 32, 1, 2, id="two-tiles-rem25"),
    ],
)
def test_matmul_batched_dram_sharded_k_padding(device, k, a_pad, m, in0_block_w, batches_per_core):
    padded_k = pad_to_tile(k, ttnn.TILE_SIZE)
    n = padded_k
    workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    batch = batches_per_core * len(workers)
    worker_grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in workers])
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(len(workers) - 1, 0))})

    def height_sharded(grid, buffer_type, height, width):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            buffer_type,
            ttnn.ShardSpec(grid, [batches_per_core * height, width], ttnn.ShardOrientation.ROW_MAJOR),
        )

    def padded_view(physical, shape, memory_config):
        full = ttnn.from_torch(
            physical, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config, preserve_nan_values=True
        )
        return ttnn.reshape(full, shape, padded_shape=physical.shape)

    config = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=m // ttnn.TILE_SIZE,
        per_core_N=n // ttnn.TILE_SIZE,
    )
    # Leave B's padding at one so any uncleared A padding contributes to the dot product.
    a = torch.ones(1, batch, m, padded_k, dtype=torch.bfloat16)
    a[..., k:] = a_pad
    b = torch.ones(1, batch, padded_k, n, dtype=torch.bfloat16)
    a_mem = height_sharded(worker_grid, ttnn.BufferType.L1, m, padded_k)
    b_mem = height_sharded(dram_grid, ttnn.BufferType.DRAM, padded_k, n)
    x = padded_view(a, (1, batch, m, k), a_mem)
    y = padded_view(b, (1, batch, k, n), b_mem)
    output = ttnn.matmul(x, y, program_config=config, memory_config=a_mem)
    expected = a[..., :k].float() @ b[..., :k, :].float()
    torch.testing.assert_close(ttnn.to_torch(output).float(), expected, atol=0, rtol=0)
    torch.testing.assert_close(ttnn.to_torch(x), a[..., :k], atol=0, rtol=0)


@pytest.mark.parametrize(
    "batch, m, k, n",
    [
        (12, 32, 64, 32),
        (24, 64, 128, 64),
    ],
    ids=["batch12_m32_k64_n32", "batch24_m64_k128_n64"],
)
def test_matmul_batched_dram_sharded_program_cache(device, batch, m, k, n):
    """
    Test program cache behavior for Batch-Sharded DRAM Matmul.

    Runs the matmul twice with a dummy tensor allocation between runs to verify
    that the program is cached and reused (only 1 program cache entry).
    """
    torch.manual_seed(0)

    tile_h = 32
    tile_w = 32
    expected_pcc = 0.9997

    # Get the optimal DRAM bank-to-worker core assignment from the device.
    # The factory uses this same assignment to map workers to DRAM banks.
    optimal_worker_cores = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)

    num_dram_banks = len(optimal_worker_cores)
    num_in0_cores = num_dram_banks
    num_out_cores = num_dram_banks

    # Pad batch to be divisible by num_dram_banks (required for even sharding)
    batch_padded = pad_batch_to_dram_banks(batch, num_dram_banks)

    batches_per_core_in0 = batch_padded // num_in0_cores
    batches_per_core_out = batch_padded // num_out_cores

    in0_shape_padded = [1, batch_padded, m, k]
    in1_shape_padded = [1, batch_padded, k, n]

    # Use optimal worker cores for L1 shard grids - this ensures the shard ordering
    # matches the factory's worker ordering (critical for correct data routing!)
    in0_shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in optimal_worker_cores]
    )

    # Output L1 shard grid - same cores as input
    out_shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in optimal_worker_cores]
    )

    # DRAM shard grid: num_dram_banks DRAM banks (1D grid from 0 to num_dram_banks-1)
    dram_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))})

    # in0: L1 sharded by batch
    in0_shard_shape = [batches_per_core_in0 * m, k]
    in0_shard_spec = ttnn.ShardSpec(in0_shard_grid, in0_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    in0_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, in0_shard_spec)

    # in1: DRAM sharded by batch
    batches_per_dram_bank = batch_padded // num_dram_banks
    in1_shard_shape = [batches_per_dram_bank * k, n]
    in1_shard_spec = ttnn.ShardSpec(dram_shard_grid, in1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    in1_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, in1_shard_spec)

    # Output: L1 sharded by batch
    out_shard_shape = [batches_per_core_out * m, n]
    out_shard_spec = ttnn.ShardSpec(out_shard_grid, out_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    out_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, out_shard_spec)

    # Program config
    in0_block_w = k // tile_w
    per_core_M = m // tile_h
    per_core_N = n // tile_w

    program_config = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fused_activation=None,
    )

    for _ in range(2):
        # Create input tensors at original size
        in0_orig = torch.randn([1, batch, m, k], dtype=torch.bfloat16)
        in1_orig = torch.randn([1, batch, k, n], dtype=torch.bfloat16)

        # Pad tensors to padded dimensions (pad with zeros)
        in0 = torch.zeros(in0_shape_padded, dtype=torch.bfloat16)
        in0[:, :batch, :, :] = in0_orig
        in1 = torch.zeros(in1_shape_padded, dtype=torch.bfloat16)
        in1[:, :batch, :, :] = in1_orig

        in0_t = ttnn.from_torch(
            in0,
            tile=ttnn.Tile((tile_h, tile_w)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=in0_memory_config,
        )

        in1_t = ttnn.from_torch(
            in1,
            tile=ttnn.Tile((32, tile_w)),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=in1_memory_config,
        )

        # Run batched matmul
        with device.cache_entries_counter.measure():
            output_t = ttnn.matmul(
                in0_t,
                in1_t,
                program_config=program_config,
                memory_config=out_memory_config,
                dtype=ttnn.bfloat16,
                output_tile=ttnn.Tile((tile_h, tile_w)),
            )

        # Validate correctness
        output_tensor = ttnn.to_torch(output_t)
        # Slice off padding from output to get original dimensions [1, batch, m, n]
        output_tensor = output_tensor[:, :batch, :m, :n]
        pt_out = torch.matmul(in0_orig, in1_orig)
        assert_numeric_metrics(
            pt_out,
            output_tensor,
            atol=0.012 * k,
            rtol=6.032 * k,
            frobenius_threshold=0.0004 * k,
            pcc_threshold=expected_pcc,
            check_ulp=False,
        )

        # Dummy tensor to change tensor allocation (tests program cache robustness)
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


@pytest.mark.parametrize(
    "test_case",
    [
        # Unbatched matmuls - in0 DRAM interleaved, in1 DRAM WIDTH sharded across 12 banks
        # Uses MatmulMultiCoreReuseMultiCastProgramConfig (2D multicast)
        # qkv_a: K=896, N=2112
        {
            "batch": 1,
            "k": 896,
            "n": 2112,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
        # wq_b: K=1536, N=3072
        {
            "batch": 1,
            "k": 1536,
            "n": 3072,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
        # wo: K=16384, N=896
        {
            "batch": 1,
            "k": 16384,
            "n": 896,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
        # Batched matmuls - in0 DRAM interleaved, in1 DRAM HEIGHT sharded
        # wkv_b1 (8 banks): batch=16, 2 per bank, no padding
        {
            "batch": 16,
            "k": 128,
            "n": 512,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
            "num_dram_banks": 8,
        },
        # wkv_b2 (12 banks): batch=128, pad to 132
        {
            "batch": 128,
            "k": 512,
            "n": 128,
            "in1_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.9997,
            "num_dram_banks": 12,
        },
    ],
    ids=[
        "qkv_a",
        "wq_b",
        "wo",
        "wkv_b1_8banks",
        "wkv_b2_12banks",
    ],
)
@pytest.mark.parametrize("seq_len", [128])  # Longer sequence lengths are 1024, 4096, 8192, 32768, 131072
@skip_for_blackhole("Deepseek tests target Wormhole")
@pytest.mark.parametrize("device_params", [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}], indirect=True)
def test_prefill_mm_interleaved_sharded(device, test_case, seq_len):
    """
    Tests the MLA prefill matmuls with in0 DRAM interleaved and in1 DRAM sharded.
    Uses MatmulMultiCoreReuseMultiCastProgramConfig (2D multicast).
    This exercises the prefill when forced to use the decode optimised weight sharding
    i.e. in1 is DRAM sharded - width for unbatched, and height (by batch) for batched matmuls
    """
    _run_matmul_2d_interleaved_in0_sharded_in1(
        device=device,
        batch=test_case["batch"],
        seq_len=seq_len,
        k=test_case["k"],
        n=test_case["n"],
        in0_dtype=ttnn.bfloat16,
        in1_dtype=test_case["in1_dtype"],
        out_dtype=ttnn.bfloat16,
        has_bias=False,
        num_dram_banks=test_case.get("num_dram_banks", 12),
        expected_pcc=test_case["expected_pcc"],
    )


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "in0_shape": [1, 1, 3200, 512],
            "in1_shape": [1, 32, 512, 128],
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
        {
            "in0_shape": [1, 1, 1024, 256],
            "in1_shape": [1, 8, 256, 128],
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
        {
            "in0_shape": [1, 1, 3200, 512],
            "in1_shape": [1, 32, 512, 128],
            "in0_dtype": ttnn.bfloat8_b,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
        {
            "in0_shape": [1, 1, 6400, 512],  # Large M: Mt=200 > num_cores, forces per_core_M > 1
            "in1_shape": [1, 32, 512, 128],
            "in0_dtype": ttnn.bfloat16,
            "in1_dtype": ttnn.bfloat8_b,
            "out_dtype": ttnn.bfloat8_b,
            "expected_pcc": 0.999,
        },
    ],
    ids=[
        "3200x512_32heads_bf16act",
        "1024x256_8heads_bf16act",
        "3200x512_32heads_bf8act",
        "6400x512_32heads_per_core_M_gt_1",
    ],
)
def test_kv_wm_matmul(device, test_case):
    torch.manual_seed(0)

    in0_shape = test_case["in0_shape"]
    in1_shape = test_case["in1_shape"]
    in0_dtype = test_case["in0_dtype"]
    in1_dtype = test_case["in1_dtype"]
    out_dtype = test_case["out_dtype"]
    expected_pcc = test_case["expected_pcc"]

    _, in0_H, M, K = in0_shape
    _, in1_H, _, N = in1_shape

    assert in0_H == 1, "Optimization requires single activation batch (in0_H=1)"
    assert in1_H > 1, "Optimization requires multiple weight batches (in1_H>1)"

    logger.info(f"DeepSeek decode test: {in0_shape} @ {in1_shape}")
    logger.info(f"Activation dtype: {in0_dtype}, Weight dtype: {in1_dtype}, Output dtype: {out_dtype}")

    compute_grid = device.compute_with_storage_grid_size()

    Mt = M // 32
    Kt = K // 32
    Nt = N // 32

    max_cores = compute_grid.x * compute_grid.y
    num_cores = 1
    for cores in range(min(max_cores, Mt), 0, -1):
        if Mt % cores == 0:
            num_cores = cores
            break

    per_core_M = Mt // num_cores
    per_core_N = Nt

    logger.info(f"Mt={Mt}, num_cores={num_cores}, per_core_M={per_core_M}, per_core_N={per_core_N}")

    in0_block_w = min(8, Kt)

    out_block_h = per_core_M  # Must match per_core_M for validation
    out_block_w = 4

    out_subblock_h = min(2, out_block_h)
    out_subblock_w = min(4, out_block_w)
    while out_subblock_h * out_subblock_w > 8:
        if out_subblock_w > out_subblock_h:
            out_subblock_w //= 2
        else:
            out_subblock_h //= 2

    prog_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(compute_grid.x, compute_grid.y),
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=False,
    )

    input_mem_config = ttnn.DRAM_MEMORY_CONFIG
    output_mem_config = ttnn.DRAM_MEMORY_CONFIG

    torch_input_a = torch.randn(in0_shape, dtype=torch.bfloat16)
    torch_input_b = torch.randn(in1_shape, dtype=torch.bfloat16)

    torch_output = torch.matmul(torch_input_a.repeat(1, in1_H, 1, 1), torch_input_b)

    tt_input_a = ttnn.from_torch(
        torch_input_a,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=in0_dtype,
        memory_config=input_mem_config,
    )

    tt_input_b = ttnn.from_torch(
        torch_input_b,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=in1_dtype,
        memory_config=input_mem_config,
    )

    tt_output = ttnn.matmul(
        tt_input_a,
        tt_input_b,
        memory_config=output_mem_config,
        dtype=out_dtype,
        program_config=prog_config,
    )

    tt_output_torch = ttnn.to_torch(tt_output)

    assert (
        tt_output_torch.shape == torch_output.shape
    ), f"Output shape mismatch: {tt_output_torch.shape} vs {torch_output.shape}"

    passed, pcc = comp_pcc(torch_output, tt_output_torch, expected_pcc)
    logger.info(f"PCC: {pcc}")

    assert passed, f"1D matmul weight batch > activation batch optimization test failed with PCC {pcc} < {expected_pcc}"
    logger.info("✓ 1D matmul weight batch > activation batch optimization test PASSED!")


@skip_for_blackhole("Deepseek tests target Wormhole")
@pytest.mark.parametrize("device_params", [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}], indirect=True)
def test_lm_head_decode_linear(device):
    """
    Test LM head linear for DeepSeek V3 decode path (lm_head1d.py:_fwd_linear).
    in0: [1, 1, 32, 7168]  BF16  L1 interleaved
    in1: [1, 1, 7168, 16160]  BF8_B  DRAM interleaved
    Uses 1D multicast (mcast_in0=True) to broadcast the small activation across
    all cores, each handling a slice of N-tiles.
    """
    device_grid = (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y)
    if device_grid != (7, 10):
        pytest.skip(f"Test requires 7x10 grid but device has {device_grid[0]}x{device_grid[1]}")

    torch.manual_seed(0)

    M = 32
    K = 7168
    N = 16160

    in0_shape = [1, 1, M, K]
    in1_shape = [1, 1, K, N]

    in0_dtype = ttnn.bfloat16
    in1_dtype = ttnn.bfloat8_b
    out_dtype = ttnn.bfloat16

    M_tiles = M // 32  # 1
    K_tiles = K // 32  # 224
    N_tiles = N // 32  # 505

    compute_grid = device.compute_with_storage_grid_size()
    num_cores = compute_grid.x * compute_grid.y

    per_core_M = M_tiles  # 1
    per_core_N = math.ceil(N_tiles / num_cores)  # ceil(505/70) = 8

    # 224 K-tiles / 32 = 7 inner-loop iterations; aggressive but fits in L1
    # (~720 KB per core for CBs, well within the ~1.2 MB budget)
    in0_block_w = 32

    out_subblock_h = 1
    out_subblock_w = 4  # divides per_core_N=8, h*w=4 <= 8

    prog_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(compute_grid.x, compute_grid.y),
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    logger.info(f"LM head decode: {in0_shape} @ {in1_shape}")
    logger.info(f"M_tiles={M_tiles}, K_tiles={K_tiles}, N_tiles={N_tiles}")
    logger.info(f"Grid={compute_grid.x}x{compute_grid.y}, per_core_M={per_core_M}, per_core_N={per_core_N}")
    logger.info(f"in0_block_w={in0_block_w} ({K_tiles // in0_block_w} inner iters)")

    in0 = torch.randn(in0_shape, dtype=torch.bfloat16)
    in1 = torch.randn(in1_shape, dtype=torch.bfloat16)

    in0_t = ttnn.from_torch(
        in0,
        dtype=in0_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_t = ttnn.linear(
        in0_t,
        in1_t,
        program_config=prog_config,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        dtype=out_dtype,
        compute_kernel_config=compute_kernel_config,
    )

    output_tensor = ttnn.to_torch(output_t)
    output_tensor = output_tensor[:, :, :M, :N]
    pt_out = in0 @ in1

    passed, pcc = comp_pcc(pt_out, output_tensor, 0.999)
    logger.info(f"PCC: {pcc}")
    assert passed, f"LM head decode linear test failed with PCC {pcc} < 0.999"


@pytest.mark.parametrize("num_iters", [1])
def test_matmul_dram_sharded_single_kblock(device, num_iters):
    """
    DRAM-sharded matmul whose activations live on a single in0 core, so in0_block_w
    spans the full contraction dimension and the reader processes K in a single block
    (num_blocks == 1). With one K-block the in1 circular buffer is single-buffered
    rather than triple-buffered, so the reader's initial cb_in1.reserve_back must
    request no more pages than the single-slot CB holds. Reserving a wider window
    exceeds the CB capacity and deadlocks the reader, so this case guards the
    single-buffered reservation path on any DRAM-sharded matmul.
    """
    torch.manual_seed(0)

    m, k, n = 32, 512, 384
    tile = 32
    in0_dtype, in1_dtype, out_dtype = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat16

    # in1 is DRAM width-sharded across every bank; bank count is arch-dependent
    # (8 on Blackhole, 12 on Wormhole), so derive it from the device.
    num_dram_banks = device.dram_grid_size().x
    n_padded = pad_to_dram_banks(n, tile, tile * num_dram_banks)

    in0_shape = [1, 1, m, k]
    in1_shape = [1, 1, k, n]
    in1_shard_shape = [k, n_padded // num_dram_banks]

    # A single in0 core makes in0_block_w cover all of K, which yields num_blocks == 1.
    in0_core_grid = ttnn.CoreGrid(y=1, x=1)
    in0_block_w = k // tile
    per_core_M = m // tile
    per_core_N = (n_padded // tile) // num_dram_banks

    in0 = torch.randn(in0_shape, dtype=torch.bfloat16)
    in1 = torch.randn(in1_shape, dtype=torch.bfloat16)

    in0_memory_config = ttnn.create_sharded_memory_config(
        in0_shape,
        core_grid=in0_core_grid,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    in0_t = ttnn.from_torch(
        in0,
        dtype=in0_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in0_memory_config,
    )

    in1_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))})
    in1_shard_spec = ttnn.ShardSpec(in1_shard_grid, in1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    in1_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, in1_shard_spec)
    in1_t = ttnn.from_torch(
        in1,
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in1_memory_config,
    )

    program_config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fused_activation=None,
    )

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    for itr in range(num_iters):
        output_t = ttnn.matmul(
            in0_t,
            in1_t,
            program_config=program_config,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=out_dtype,
            compute_kernel_config=compute_kernel_config,
        )
        if itr != num_iters - 1:
            output_t.deallocate()

    output_tensor = ttnn.to_torch(output_t)[:, :, :m, :n]
    pt_out = in0 @ in1

    assert_numeric_metrics(
        pt_out,
        output_tensor,
        atol=0.0028 * k,
        rtol=1.5 * k,
        frobenius_threshold=0.0001 * k,
        pcc_threshold=0.99,
        check_ulp=False,
    )


def run_batched_dram_sharded_matmul(
    device,
    batches_per_core,
    m,
    k,
    n,
    in0_dtype,
    in1_dtype,
    out_dtype,
    fused_activation,
    torch_activation,
    num_k_blocks,
    expected_pcc,
    frobenius_threshold=0.05,
    compute_kernel_config=None,
    tile_h=32,
    tile_w=32,
):
    """Run one batch-sharded DRAM matmul and check it against a torch reference.

    The batch is derived from the device's DRAM bank count so that `batches_per_core` - the shard
    depth the factory's buffer sizing keys off - is the same on every arch. A hardcoded batch is
    not: Wormhole has 12 DRAM banks and Blackhole 8, so batch=12 is one batch per core on the one
    and two on the other, and only `batches_per_core > 1` gives an output shard bigger than a
    single block of output tiles.

    `num_k_blocks` splits the contracted dimension into that many inner-dim blocks
    (in0_block_w = K / num_k_blocks), which is what drives the factory's accumulation loop.
    `torch_activation` is the host-side equivalent of `fused_activation`, or None.
    """
    torch.manual_seed(0)

    optimal_worker_cores = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_dram_banks = len(optimal_worker_cores)

    batch = num_dram_banks * batches_per_core
    m_padded = pad_to_tile(m, tile_h)
    k_padded = pad_to_tile(k, tile_w)
    n_padded = pad_to_tile(n, tile_w)

    in0_orig = torch.randn([1, batch, m, k], dtype=torch.bfloat16)
    in1_orig = torch.randn([1, batch, k, n], dtype=torch.bfloat16)

    in0 = torch.zeros([1, batch, m_padded, k_padded], dtype=torch.bfloat16)
    in0[:, :, :m, :k] = in0_orig
    in1 = torch.zeros([1, batch, k_padded, n_padded], dtype=torch.bfloat16)
    in1[:, :, :k, :n] = in1_orig

    # The L1 shard grid must follow the factory's worker ordering, or the data routing is wrong.
    worker_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in optimal_worker_cores]
    )
    dram_shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_banks - 1, 0))})

    in0_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(worker_grid, [batches_per_core * m_padded, k_padded], ttnn.ShardOrientation.ROW_MAJOR),
    )
    in1_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_shard_grid, [batches_per_core * k_padded, n_padded], ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(worker_grid, [batches_per_core * m_padded, n_padded], ttnn.ShardOrientation.ROW_MAJOR),
    )

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, tile_w)),
        dtype=in0_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in0_memory_config,
    )
    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),  # in1 tile height must be 32 (inner dim constraint)
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in1_memory_config,
    )

    k_tiles = k_padded // tile_w
    assert k_tiles % num_k_blocks == 0, f"K in tiles ({k_tiles}) must be divisible by num_k_blocks ({num_k_blocks})"

    program_config = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=k_tiles // num_k_blocks,
        per_core_M=m_padded // tile_h,
        per_core_N=n_padded // tile_w,
        fused_activation=fused_activation,
    )

    output_t = ttnn.matmul(
        in0_t,
        in1_t,
        program_config=program_config,
        memory_config=out_memory_config,
        dtype=out_dtype,
        compute_kernel_config=compute_kernel_config,
        output_tile=ttnn.Tile((tile_h, tile_w)),
    )

    output_tensor = ttnn.to_torch(output_t)[:, :, :m, :n]

    pt_out = torch.matmul(in0_orig, in1_orig)
    if torch_activation is not None:
        pt_out = torch_activation(pt_out)

    # Element-wise allclose is not a meaningful check on a bfloat8_b-weighted matmul.
    assert_numeric_metrics(
        pt_out,
        output_tensor,
        check_allclose=False,
        frobenius_threshold=frobenius_threshold,
        pcc_threshold=expected_pcc,
        check_ulp=False,
    )


# Fused-activation cases. RELU takes the packer path (PACK_RELU); everything else is configured as
# an SFPU op through compile-time activation args.
BATCHED_DRAM_SHARDED_ACTIVATIONS = [
    (None, None),
    (ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), torch.relu),
    (ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU), torch.nn.functional.silu),
]
BATCHED_DRAM_SHARDED_ACTIVATION_IDS = ["no_activation", "relu_packer", "silu_sfpu"]


@pytest.mark.parametrize(
    "fused_activation, torch_activation",
    BATCHED_DRAM_SHARDED_ACTIVATIONS,
    ids=BATCHED_DRAM_SHARDED_ACTIVATION_IDS,
)
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["fp32_acc_off", "fp32_acc_on"])
@pytest.mark.parametrize("num_k_blocks", [1, 4], ids=["one_k_block", "four_k_blocks"])
def test_matmul_batched_dram_sharded_compute_variants(
    device, fused_activation, torch_activation, fp32_dest_acc_en, num_k_blocks
):
    """Cover the factory's fused-activation, dest-accumulation and inner-dim-blocking branches.

    (num_k_blocks, fp32_dest_acc_en) picks aliased vs. separate intermed0; >1 block enables packer L1 accumulation.

    Two batches per core and four inner-dim blocks are what make this a regression test for the
    dropped-block bug. Both are needed: the output shard has to be larger than one block of output
    tiles for the aliasing to be unsafe, and a buffer aliased over two batches still accumulates
    blocks / 2 + 1 of the blocks - which is the right answer at one and two blocks, and wrong only
    from four on.
    """
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=True,
    )

    run_batched_dram_sharded_matmul(
        device,
        batches_per_core=2,
        m=32,
        k=128,
        n=64,
        in0_dtype=ttnn.bfloat16,
        in1_dtype=ttnn.bfloat8_b,
        out_dtype=ttnn.bfloat16,
        fused_activation=fused_activation,
        torch_activation=torch_activation,
        num_k_blocks=num_k_blocks,
        # bfloat8_b weights set the floor here; the SFPU activations lose a little more on top.
        expected_pcc=0.99,
        compute_kernel_config=compute_kernel_config,
    )
