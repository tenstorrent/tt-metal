# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Projection schedules shared by the Flash dense and attention blocks."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.kda import tp_gather_matmul_kwargs


class GatheredProjection640:
    """Kimi's TP gather and input matmul for one Flash chunk on a 4x4 stage."""

    def __init__(self, mesh, weight, program, compute, *, dtype):
        # 44 K tiles per TP rank. Eleven divides this shard and keeps each
        # column's N tiles in L1 (GDP 24, dense 16).
        self.w = ttnn.reshape(weight, (5632, weight.shape[-1]))
        self.dtype = dtype
        self.compute = compute
        self.kwargs = tp_gather_matmul_kwargs(
            mesh, 640, 5632, program, program.compute_with_storage_grid_size, ttnn.Topology.Ring, 1, 2, k_block=11
        )

    def __call__(self, x):
        if tuple(x.shape) != (1, 1, 640, 1408):
            raise ValueError("Expected one TP-sharded Flash chunk")
        return ttnn.experimental.all_gather_minimal_matmul_async(
            input_tensor=ttnn.reshape(x, (1, 640, 1408)),
            weight_tensor=self.w,
            compute_kernel_config=self.compute,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            dtype=self.dtype,
            chunks=1,
            **self.kwargs,
        )[0]


def dense_projection_program():
    """One 2 × N tile block per core. All workers keep FP32 K-block partials."""
    # Each of the 10 grid rows owns two 32-token tiles. Each column
    # receives one aligned block and uses at most four FP32 destination tiles.
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=16,
        out_subblock_h=1,
        out_subblock_w=4,
        out_block_h=2,
        out_block_w=16,
        per_core_M=2,
        per_core_N=16,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=True,
    )


def output_projection(x, weight, fidelity):
    """Keep FP32 accumulation in the fused kernel and return one BF16 TP slice."""
    return ttnn.experimental.matmul_reduce_scatter_prefill(
        x,
        weight,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        use_column_major_ccl=True,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
