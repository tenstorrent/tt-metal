# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Post-Combine Reduction Module (TTNN Implementation)

This module implements the reduction operation after MoE combine using TTNN.
It performs:
1. Fused weighted sum over topk dimension (multiply + reduce in a single kernel)
   - Skips non-local experts using dispatch table (~75% compute savings on TP4)
2. Reduce-scatter across chips to get TP-sharded output

After MoE combine, each chip has sparse tensor [seq_len, topk, emb_dim]
where only positions for local experts have valid data.

This module produces TP-sharded output [seq_len, emb_dim / num_chips]
ready for the next layer.
"""

import os
from typing import Optional

from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule


def _weights_have_output_channel_dim(weights_shape: tuple[int, ...], combine_output_shape: tuple[int, ...]) -> bool:
    """Return whether weights already broadcast as ``[..., topk, 1]``.

    Gate scores may omit leading mesh dimensions.  For ``topk == 1``, their
    final score dimension is also one, so it cannot by itself distinguish
    ``[..., topk]`` from ``[..., topk, 1]``.  Right-align the candidate with
    the complete combine output: only the latter form can broadcast through
    the embedding dimension.
    """
    if not weights_shape or weights_shape[-1] != 1 or len(weights_shape) > len(combine_output_shape):
        return False

    padded_weights_shape = (1,) * (len(combine_output_shape) - len(weights_shape)) + weights_shape
    return all(
        weight_dim == 1 or weight_dim == output_dim
        for weight_dim, output_dim in zip(padded_weights_shape, combine_output_shape)
    )


_JW_RS_BUFS = {}


class TtReduceModule(LightweightModule):
    """TTNN implementation: fused weighted sum over topk + reduce_scatter."""

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        topk_dim: int = 2,
        cluster_axis: int = 1,
        num_links: int = 1,
        topology: ttnn.Topology = ttnn.Topology.Linear,
    ):
        """
        Initialize reduce module.

        Args:
            mesh_device: TTNN mesh device
            topk_dim: Dimension of the topk axis in TTNN tensor.
                      NOTE: TTNN adds a batch dimension, so for logical [seq, topk, emb_dim],
                      the actual tensor is [1, seq, topk, emb_dim] and topk is at dim=2.
            cluster_axis: Mesh dimension to reduce across (0=rows, 1=columns)
            num_links: Number of ethernet links to use for collective
            topology: Ring or Linear topology for reduce_scatter
        """
        super().__init__()
        self.mesh_device = mesh_device
        self.topk_dim = topk_dim
        self.cluster_axis = cluster_axis
        self.num_links = num_links
        self.topology = topology

    def forward(
        self,
        combine_output: ttnn.Tensor,
        weights: Optional[ttnn.Tensor] = None,
        indices: Optional[ttnn.Tensor] = None,
        expert_dispatch_table: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        """
        Reduce combine output by summing topk and reduce-scattering.

        Args:
            combine_output: Per-chip tensor in ROW_MAJOR layout.
                Shape: [1, dispatch_group_size, seq_len, topk, emb_dim]
            weights: Optional gate weights.
                Shape: [1, dispatch_group_size, seq_len, topk] or [..., topk, 1]
                If provided, applies fused weighted sum: sum(weights * combine_output, dim=topk)
            indices: Global expert IDs per token/slot, UINT16.
                Shape: [dispatch_group_size, seq_len, topk]
            expert_dispatch_table: Dispatch table mapping expert ID to chip ID, INT32.
                Shape: [num_routed_experts] (sharded per dispatch group)

        Returns:
            output: Per-chip tensor of shape [seq_len, emb_dim / num_chips_in_axis]
        """
        if weights is not None:
            # Scores can omit leading mesh dimensions. For topk=1 a trailing
            # singleton is ambiguous. Treat it as an existing output-channel
            # dimension only when the full right-aligned shape broadcasts to
            # combine_output; otherwise append the missing channel dimension.
            if not _weights_have_output_channel_dim(tuple(weights.shape), tuple(combine_output.shape)):
                weights = ttnn.unsqueeze(weights, dim=-1)

            # Add batch dimensions if needed to match combine_output rank
            while len(weights.shape) < len(combine_output.shape):
                weights = ttnn.unsqueeze(weights, dim=0)

            # Fused weighted sum: multiply by weights and reduce over topk in a single kernel
            # Skips non-local experts using dispatch table + indices
            # Input: ROW_MAJOR, Output: TILE_LAYOUT
            summed = ttnn.experimental.deepseek_prefill.post_combine_reduce(
                combine_output,
                weights,
                indices,
                expert_dispatch_table,
                expert_dim=self.topk_dim,
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            logger.warning("TtReduceModule: weights not provided, using unweighted sum")
            summed = ttnn.sum(combine_output, dim=self.topk_dim)

        # Reduce-scatter across chips (only if multiple devices in cluster_axis)
        # [seq_len, emb_dim] -> [seq_len, emb_dim / num_chips]
        if __import__("os").environ.get("JW_RS_LOG") == "1" and not getattr(type(self), "_jw_logged_routed", False):
            type(self)._jw_logged_routed = True
            from loguru import logger as _jl
            _jl.info(f"[JW-RS] routed input shape={tuple(summed.shape)} padded={tuple(summed.padded_shape)} dtype={summed.dtype} layout={summed.layout} mem={summed.memory_config()}")
        if self.mesh_device.shape[self.cluster_axis] > 1 and os.environ.get("V41_MOE_RS_ASYNC", "0") == "1":
            # jw: the same minimal-async reduce-scatter the shared expert uses (162 us vs ~430 us for ttnn.reduce_scatter
            # on this [S_l, emb] bf16 tensor); own intermediate, not the shared expert's persistent one
            from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

            ccl = get_tt_ccl(self.mesh_device)
            topo = ttnn.Topology.Linear if os.environ.get("V41_MOE_RS_LINEAR", "0") == "1" else self.topology
            # jw: own persistent intermediate (stable address), shaped like tt_ccl.get_shared_rs_intermediate's
            key = (tuple(summed.shape), str(summed.dtype), str(summed.layout), str(topo))
            buf = _JW_RS_BUFS.get(key)
            if buf is None:
                import torch

                ishape = list(summed.shape)
                if topo == ttnn.Topology.Linear:
                    ishape = [2] + ishape
                buf = _JW_RS_BUFS[key] = ttnn.from_torch(
                    torch.zeros(ishape),
                    device=self.mesh_device,
                    layout=summed.layout,
                    dtype=summed.dtype,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                )
            output = ttnn.experimental.reduce_scatter_minimal_async(
                summed,
                persistent_output_buffers=[buf],
                dim=-1,
                multi_device_global_semaphore=ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.cluster_axis),
                barrier_semaphore=ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.cluster_axis),
                num_links=self.num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=ttnn.Topology.Linear if os.environ.get("V41_MOE_RS_LINEAR", "0") == "1" else self.topology,
                cluster_axis=self.cluster_axis,
            )
        elif self.mesh_device.shape[self.cluster_axis] > 1:
            output = ttnn.reduce_scatter(
                summed,
                dim=-1,
                cluster_axis=self.cluster_axis,
                num_links=self.num_links,
                topology=ttnn.Topology.Linear if os.environ.get("V41_MOE_RS_LINEAR", "0") == "1" else self.topology,
            )
        else:
            output = summed

        return output
