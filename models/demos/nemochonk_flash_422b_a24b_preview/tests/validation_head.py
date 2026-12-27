# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compute validation logits outside the Blaze serving pipeline."""

import torch

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.nemochonk_flash_422b_a24b_preview.tt.projections import compute_config
from models.demos.nemochonk_flash_422b_a24b_preview.tt.wide import reader_mix


def validation_params(rank, *, use_trace=False):
    """Use the serving profile but retain the last residual for the vocabulary head."""
    from models.demos.common.prefill.runners import prefill_runner as runner

    return PrefillRunParams(
        mesh_shape=runner.GLOBAL_MESH_SHAPE,
        num_layers=26,
        first_layer_idx=26 * rank,
        is_first_rank=rank == 0,
        is_last_rank=rank == 1,
        max_seq_len=runner.MAX_SEQ_LEN,
        chunk_size=runner.CHUNK_SIZE,
        num_users=runner.NUM_USERS,
        capacity_factor=runner.CAPACITY_FACTOR,
        num_links=2,
        gate_mode_name=runner.ADAPTER.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=runner.ADAPTER.weight_cache_path(tuple(runner.GLOBAL_MESH_SHAPE), runner.SP_AXIS),
        tp_shard_kv=runner.TP_SHARD_KV,
        forward_chunks=runner.FORWARD_CHUNKS,
        use_trace=use_trace,
        sp_axis=runner.SP_AXIS,
        tp_axis=runner.TP_AXIS,
    )


def full_head(mesh, ref):
    """Construct the same full-vocabulary device projection for replay and free generation."""
    gamma_read, gamma, weights = ref.head_weights()
    return ValidationHead(mesh, gamma_read, gamma, ref.eps, weights), weights.shape[0]


class ValidationHead:
    """Score the selected vocabulary rows in FP32. Exclude this head from serving budgets."""

    def __init__(self, mesh, read_logit, gamma, eps, weight: torch.Tensor):
        if weight.dtype != torch.bfloat16 or weight.shape[1] != gamma.numel() or weight.shape[0] % (32 * mesh.shape[1]):
            raise ValueError("Expected a TP-aligned BF16 vocabulary matrix")
        self.mix = reader_mix(mesh, read_logit)
        self.eps = eps
        # A tiled gamma lets RMSNorm stream the 5,632-wide row in blocks.
        self.gamma = ttnn.from_torch(
            gamma.bfloat16().reshape(1, 1, 1, -1),
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.compute = compute_config(mesh)
        self.weight = ttnn.from_torch(
            weight.T.contiguous(),
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 1)),
        )

    def __call__(self, streams):
        xb = self.mix(streams)
        full = ttnn.all_gather(xb, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(xb)
        normalized = ttnn.rms_norm(full, weight=self.gamma, epsilon=self.eps, compute_kernel_config=self.compute)
        ttnn.deallocate(full)
        return ttnn.linear(normalized, self.weight, dtype=ttnn.float32, compute_kernel_config=self.compute)
