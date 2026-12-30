# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm over a hidden dimension split across the TP columns.

Ergo keeps its residual stream sharded on hidden over TP, as DeepSeek prefill does, so the norms and residual gates
run on 1/TP of the hidden per chip instead of every chip repeating them on the full width. Each norm is one
``dit_fused_distributed_rmsnorm`` launch, the GLM-5.3 and Kimi K3 prefill norm: each chip sums x^2 over its slice
in fp32, the per-row sums are exchanged over the fabric inside the op, and each chip normalizes its own slice.

The op's semaphore and stats buffer come in two pairs from the CCL manager. A chip that finishes a norm can start the
next one while a peer still waits on the previous one, and the op resets its semaphore at the end, so two norms with
no TP collective between them must use different pairs. In a layer every such back-to-back pair holds exactly one
residual-gate norm (post-attention gate then FFN norm, shared expert norm then post-FFN gate, post-FFN gate then the
next layer's or chunk's attention norm), so gate norms take one pair and every other norm the other. The pair is
fixed per call site rather than alternated per call: a captured chunk can hold an odd number of norms, and then
alternation would give the last norm of one replay and the first norm of the next the same pair.

A residual add after a norm rides in the same launch: the op takes the residual as a per-token bias and the per-channel
residual gate as its scale, and adds them to the fp32 ``normed * gamma`` before the one bf16 rounding of the output.
"""

import ttnn


def tp_rms_norm(
    x,
    weight,
    mesh_config,
    ccl,
    epsilon,
    compute_kernel_config,
    *,
    gate,
    residual=None,
    residual_scale=None,
    memory_config=ttnn.L1_MEMORY_CONFIG,
):
    """RMSNorm of a TP-sharded ``x`` [.., hidden/TP] with its TP-sharded gamma ``weight``, plus
    ``residual_scale * residual`` when a ``residual`` of ``x``'s shape is given; ``gate`` marks a residual-gate norm."""
    semaphores, stats = ccl.get_fused_rmsnorm_resources(x, mesh_config.tp_axis)[int(gate)]
    return ttnn.experimental.dit_fused_distributed_rmsnorm(
        x,
        mesh_config.tp_axis,
        ccl.mesh_device,
        semaphores,
        topology=ccl.topology,
        epsilon=epsilon,
        weight=weight,
        bias=residual,
        bias_scale=residual_scale,
        dtype=ttnn.bfloat16,
        persistent_output_buffer=stats,
        num_preferred_links=ccl.num_links,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
    )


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
