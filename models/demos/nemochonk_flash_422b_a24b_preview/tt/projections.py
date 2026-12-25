# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Projection schedules shared by the Flash dense and attention blocks."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.kda import tp_gather_matmul_kwargs


class GatheredProjection640:
    """Kimi's TP gather and input matmul for one Flash chunk on a 4x4 stage."""

    def __init__(self, mesh, weight, program, compute, *, dtype):
        # 44 K tiles per TP rank. Eleven divides this shard and keeps each
        # column's N tiles in L1 (GDP 24, dense 16, DSA 7).
        self.w = ttnn.reshape(weight, (5632, weight.shape[-1]))
        self.dtype = dtype
        self.compute = compute
        self.kwargs = tp_gather_matmul_kwargs(
            mesh, 640, 5632, program, program.compute_with_storage_grid_size, ttnn.Topology.Ring, 1, 2, k_block=11
        )

    def __call__(self, x):
        return self.split(x)[0]

    def split(self, x, widths=()):
        """Optionally split the projection on tile-aligned output columns in the gather kernel."""
        if tuple(x.shape) != (1, 1, 640, 1408):
            raise ValueError("Expected one TP-sharded Flash chunk")
        return ttnn.experimental.all_gather_minimal_matmul_async(
            input_tensor=ttnn.reshape(x, (1, 640, 1408)),
            weight_tensor=self.w,
            compute_kernel_config=self.compute,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            dtype=self.dtype,
            chunks=len(widths) or 1,
            chunk_sizes=list(widths),
            **self.kwargs,
        )


def projection_640(width):
    """One 2 × N tile block per core. All workers keep FP32 K-block partials."""
    # Each of the 10 grid rows owns two 32-token tiles. Each column
    # receives one aligned block and uses at most four FP32 destination tiles.
    columns, n = {512: (8, 2), 1408: (11, 4), 2176: (10, 7), 5632: (11, 16)}[width]
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(columns, 10),
        in0_block_w=16,
        out_subblock_h=2 if n == 7 else 1,
        out_subblock_w=1 if n == 7 else min(n, 4),
        out_block_h=2,
        out_block_w=n,
        per_core_M=2,
        per_core_N=n,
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
