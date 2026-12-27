# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared Flash projection precision and TP output layout."""

import ttnn


def compute_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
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
