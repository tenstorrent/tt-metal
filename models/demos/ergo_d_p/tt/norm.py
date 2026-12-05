# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm over a hidden dimension split across the TP columns.

Ergo keeps its residual stream sharded on hidden over TP, as DeepSeek prefill does, so the norms and residual gates
run on 1/TP of the hidden per chip instead of every chip repeating them on the full width. Each chip sums x^2 over
its slice, the per-row sums are all-gathered over TP, and each chip normalizes its own slice. The sums are fp32, as
the one-chip norm accumulates them.
"""

import ttnn


def tp_rms_norm(x, weight, mesh_config, ccl, epsilon, compute_kernel_config):
    """RMSNorm of a TP-sharded ``x`` [.., hidden/TP] with its TP-sharded gamma ``weight``."""
    stats = ttnn.rms_norm_pre_all_gather(x, dtype=ttnn.float32, compute_kernel_config=compute_kernel_config)
    gathered = mesh_config.allgather(stats, ccl, axis=mesh_config.tp_axis, dim=3)
    stats.deallocate(True)
    out = ttnn.rms_norm_post_all_gather(
        x,
        gathered,
        epsilon=epsilon,
        weight=weight,
        compute_kernel_config=compute_kernel_config,
        dtype=ttnn.bfloat16,
    )
    gathered.deallocate(True)
    return out


def load_tp_row(row, mesh_device, mesh_config, cache_file_name):
    """A [1, 1, 1, hidden] row (gamma or gate) cached replicated, placed as one hidden/TP slice per TP column."""
    replicated = ttnn.as_tensor(
        row,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        cache_file_name=cache_file_name,
    )
    return ttnn.from_torch(
        ttnn.to_torch(replicated),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mesh_config.column_parallel(mesh_device),
    )
