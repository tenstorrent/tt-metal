# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""High-fidelity accumulation and a ring reduce-scatter for attention projections."""

import ttnn
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode


def tp_weight(mesh, tensor, shard_dim, *, dtype, cache_file, preprocess=None):
    """Shard a projection artifact over the TP columns. Run the packer only on cache misses."""
    return ttnn.as_tensor(
        tensor,
        preprocess=preprocess,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, shard_dim)),
        cache_file_name=cache_file,
        cache_dump_mode=weight_cache_dump_mode(),
    )


def hifi4_fp32_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def output_projection(x, weight, fidelity, *, num_links=2):
    """Keep FP32 accumulation in the fused kernel and return one BF16 TP slice."""
    return ttnn.experimental.matmul_reduce_scatter_prefill(
        x,
        weight,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=num_links,
        use_column_major_ccl=True,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
