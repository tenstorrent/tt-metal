# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DRAM-sharded matmul with the cores of the in0 shard grid in different orders.

Shard i of in0 is on core i of its shard grid, in the order in which the grid lists its ranges. The op must send
the shards in that order, whatever it is: a CoreRangeSet need not list its cores row by row.
"""

import math
import random

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_pcc, skip_for_wormhole_b0

ROW_MAJOR = [(x, y) for y in range(2) for x in range(4)]
ORDERS = {
    "row_major": ROW_MAJOR,
    "reversed": ROW_MAJOR[::-1],
    "column_by_column": [(x, y) for x in range(4) for y in range(2)],
    "shuffled": random.Random(0).sample(ROW_MAJOR, len(ROW_MAJOR)),
}


def _grid(cores):
    # A list, not a set, keeps the order of the ranges.
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _check_matmul(device, grid, in0_block_w=2, k_pad=0, num_workers_per_dram_bank=1):
    """[1, 1, 32, K] x [K, N] with 2 tiles of K and of N per core of `grid`, against the product on the host."""
    num_cores = grid.num_cores()
    k = 64 * num_cores
    n = 64 * num_cores
    k_logical = k - k_pad
    sharded_l1 = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (32, 64), ttnn.ShardOrientation.ROW_MAJOR),
    )
    banks = device.dram_grid_size().x
    bank_width = 32 * num_workers_per_dram_bank * math.ceil(n / (32 * num_workers_per_dram_bank * banks))
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    sharded_dram = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, (k, bank_width), ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch.manual_seed(0)
    in0 = torch.randn(1, 1, 32, k_logical).bfloat16()
    in1 = torch.randn(1, 1, k_logical, n).bfloat16()
    to_device = lambda x, memory_config: ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )
    out = ttnn.matmul(
        to_device(in0, sharded_l1),
        to_device(in1, sharded_dram),
        program_config=ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=in0_block_w,
            per_core_M=1,
            per_core_N=2,
            fused_activation=None,
            num_workers_per_dram_bank=num_workers_per_dram_bank,
        ),
        memory_config=sharded_l1,
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        ),
    )
    passed, pcc = comp_pcc(in0.float() @ in1.float(), ttnn.to_torch(out).float(), 0.999)
    assert passed, pcc


@pytest.mark.parametrize("in0_block_w", [1, 2, 4], ids=["half_shard", "one_shard", "two_shards"])
@pytest.mark.parametrize("order", ORDERS)
def test_dram_sharded_in0_core_order(device, order, in0_block_w):
    _check_matmul(device, _grid(ORDERS[order]), in0_block_w)


def test_dram_sharded_in0_side_by_side_ranges(device):
    """Each range is walked row by row on its own, so the grid as a whole is not in row-major order."""
    left = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))
    right = ttnn.CoreRange(ttnn.CoreCoord(2, 0), ttnn.CoreCoord(3, 1))
    _check_matmul(device, ttnn.CoreRangeSet([left, right]))


def test_dram_sharded_in0_on_the_dram_readers(device):
    """in0 on the worker cores of the DRAM banks: each sender also computes. A set lists the cores column by column."""
    workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    _check_matmul(device, ttnn.CoreRangeSet({ttnn.CoreRange(core, core) for core in workers}))


@pytest.mark.parametrize("in0_block_w", [1, 2, 4], ids=["half_shard", "one_shard", "two_shards"])
def test_dram_sharded_in0_core_order_padded_k(device, in0_block_w):
    """The core with the last shard of in0 pads the last K tile, wherever that core is."""
    _check_matmul(device, _grid(ORDERS["reversed"]), in0_block_w, k_pad=8)


@skip_for_wormhole_b0("Several readers per DRAM bank are supported on Blackhole only")
def test_dram_sharded_in0_core_order_two_readers_per_bank(device):
    _check_matmul(device, _grid(ORDERS["shuffled"]), num_workers_per_dram_bank=2)


def test_dram_sharded_in0_core_order_program_cache(device):
    """Two orders of the same cores must not share a cached program."""
    for order in ("row_major", "shuffled", "row_major", "shuffled"):
        _check_matmul(device, _grid(ORDERS[order]))
