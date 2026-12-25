# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Adapt whole Flash rows to the common MoE block's 8 x 4 boundary."""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import EXPERTS, HIDDEN, INNER
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import (
    MoEBlockFfnOptions,
    TtMoEBlockFfn,
    flat_weights_module,
)

from .expert_cache import LOCAL, check_expert_layout, expert_cache


def _exchange(tensor, source, target):
    """Move the sharded dimension across the four columns of one physical row."""
    return ttnn.experimental.all_to_all_async_generic(
        tensor,
        in_dim=source,
        out_dim=target,
        num_links=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cluster_axis=1,
    )


class _FlashFfn(TtMoEBlockFfn):
    """Flash reads the published final bank layout, already in block expert order."""

    def _routed(self, block, sources=None):
        layout = self._routed_layout(block)
        check_expert_layout(layout, block.dtypes.routed_weights)
        paths = expert_cache(self.hf_config, self.cache, self.layer_idx)
        ids = torch.arange(EXPERTS, dtype=torch.int32).reshape(32, 1, LOCAL)
        gids = ttnn.from_torch(
            ids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
            device=self.mesh,
        )
        banks = [ttnn.load_tensor(str(p), device=self.mesh) for p in paths]
        shapes = flat_weights_module().flat_weight_shapes(HIDDEN, INNER, LOCAL, layout)
        count = layout["dram_banks"]
        for name, tensor in zip(("w_gu", "w_d"), banks):
            regions, tiles = shapes[name]
            rows = ((regions + count - 1) // count) * tiles * 32
            mem = tensor.memory_config()
            if (
                tuple(tensor.shape) != (1, rows, count * 32)
                or tensor.dtype != ttnn.bfloat4_b
                or tensor.layout != ttnn.TILE_LAYOUT
                or mem.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED
                or mem.buffer_type != ttnn.BufferType.DRAM
                or tuple(mem.shard_spec.shape) != (rows, 32)
            ):
                raise ValueError(f"Frozen {name} differs from the native expert bank specification")
        return gids, *banks


class SharedFlashExperts:
    """Borrow main's router, planner, dispatch, experts and combine, then restore full rows."""

    def __init__(self, mesh, weights, layer, config, cache):
        if tuple(mesh.shape) != (8, 4) or tuple(
            config[k]
            for k in (
                "hidden_size",
                "n_routed_experts",
                "num_experts_per_tok",
                "moe_intermediate_size",
                "n_shared_experts",
                "swiglu_limit",
                "routed_scaling_factor",
            )
        ) != (
            HIDDEN,
            EXPERTS,
            FlashConfig.NUM_EXPERTS_PER_TOKEN,
            INNER,
            FlashConfig.NUM_SHARED_EXPERTS,
            FlashConfig.SWIGLU_LIMIT,
            FlashConfig.ROUTE_SCALE,
        ):
            raise ValueError("Expected Flash 1017 expert dimensions on an 8 by 4 Galaxy")
        self.ffn = _FlashFfn(
            mesh,
            FlashConfig,
            layer,
            hf_config=weights,
            cache_path=cache,
            options=MoEBlockFfnOptions(combine_snap=2.0**-15, frozen_flash=True, owner_output=True),
        )

    def __call__(self, norm, span):
        if tuple(norm.shape) != (1, 1, 160, HIDDEN) or norm.dtype != ttnn.bfloat16:
            raise ValueError("Expected normalized BF16 hidden rows for 160 tokens per chip")
        # FlashInput has already undone rotation. Pass the relative live span.
        split = _exchange(norm, 2, 3)
        y = self.ffn(split, forward_metadata=span)
        # A split or padded planner fallback still returns width-sharded rows.
        if y.shape[-1] == HIDDEN:
            return y
        return _exchange(y, 3, 2)
