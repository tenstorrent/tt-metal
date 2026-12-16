# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Generic expert weight loading and management."""

from dataclasses import dataclass

import torch

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.config import MeshConfig, Mode
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_cache_file_name
from models.experimental.ops.quasar.gpt_oss.utils.quasar_dtype import is_mx_dtype, resolve_quasar_dtype

from .config import ExpertConfig


def _pad_sharded_dim(tensor: torch.Tensor, dim: int, num_shards: int, pad_per_shard: int) -> torch.Tensor:
    """Zero-pad each TP shard along ``dim`` by ``pad_per_shard`` elements before mesh sharding."""
    if pad_per_shard == 0:
        return tensor
    chunks = torch.chunk(tensor, num_shards, dim=dim)
    pad_shape = list(chunks[0].shape)
    pad_shape[dim] = pad_per_shard
    zeros = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([torch.cat([c, zeros], dim=dim) for c in chunks], dim=dim)


@dataclass(frozen=True)  # ✅ Make immutable to prevent accidental modification
class ExpertWeights:
    """Container for expert weight tensors - immutable after creation"""

    gate_proj: ttnn.Tensor
    up_proj: ttnn.Tensor
    down_proj: ttnn.Tensor
    gate_proj_bias: ttnn.Tensor
    up_proj_bias: ttnn.Tensor
    down_proj_bias: ttnn.Tensor
    intermediate_size_per_device: int


def load_expert_weights(
    mesh_device,
    config: ExpertConfig,
    state_dict,
    mesh_config: MeshConfig,
    weight_dtype=ttnn.bfloat4_b,
    tensor_cache_path=None,
) -> ExpertWeights:
    """
    Load and shard expert weights.

    Args:
        mesh_device: TTNN mesh device
        config: Expert configuration
        state_dict: Dictionary with expert weights
        mesh_config: Mesh parallelization configuration
        weight_dtype: Data type for weights
        tensor_cache_path: Optional path for weight caching

    Returns:
        ExpertWeights with loaded and sharded tensors
    """
    # Calculate sharded dimensions. Native Quasar MX matmuls require K to be a tile multiple (32).
    # For GPT-OSS-120B TP=8, intermediate_size / 8 = 360, which becomes down_proj's K dimension;
    # zero-padding each shard's intermediate dim to 384 (matching attention o_proj) preserves exact
    # SwiGLU math (0 * sigmoid(0) * (0 + 1) = 0, multiplied by zero-padded down_proj rows = 0).
    raw_intermediate_per_device = mesh_config.shard_size(config.intermediate_size, mode=Mode.DECODE)
    effective_weight_dtype = resolve_quasar_dtype(weight_dtype) if is_quasar() else weight_dtype
    if is_mx_dtype(effective_weight_dtype) and raw_intermediate_per_device % ttnn.TILE_SIZE != 0:
        intermediate_size_per_device = (
            (raw_intermediate_per_device + ttnn.TILE_SIZE - 1) // ttnn.TILE_SIZE
        ) * ttnn.TILE_SIZE
    else:
        intermediate_size_per_device = raw_intermediate_per_device
    interm_pad_per_shard = intermediate_size_per_device - raw_intermediate_per_device
    interm_cache_suffix = "_padded" if interm_pad_per_shard > 0 else ""
    tp_shards = mesh_config.decode.tp

    if state_dict:
        # Extract gate and up projections from fused weight
        gate_proj = state_dict["gate_up_proj"][..., ::2].reshape(
            1, config.num_experts, config.hidden_size, config.intermediate_size
        )
        up_proj = state_dict["gate_up_proj"][..., 1::2].reshape(
            1, config.num_experts, config.hidden_size, config.intermediate_size
        )
        gate_proj_bias = state_dict["gate_up_proj_bias"][..., ::2].reshape(
            1, config.num_experts, config.intermediate_size
        )
        up_proj_bias = state_dict["gate_up_proj_bias"][..., 1::2].reshape(
            1, config.num_experts, config.intermediate_size
        )
        if interm_pad_per_shard > 0:
            gate_proj = _pad_sharded_dim(gate_proj, dim=-1, num_shards=tp_shards, pad_per_shard=interm_pad_per_shard)
            up_proj = _pad_sharded_dim(up_proj, dim=-1, num_shards=tp_shards, pad_per_shard=interm_pad_per_shard)
            gate_proj_bias = _pad_sharded_dim(
                gate_proj_bias, dim=-1, num_shards=tp_shards, pad_per_shard=interm_pad_per_shard
            )
            up_proj_bias = _pad_sharded_dim(
                up_proj_bias, dim=-1, num_shards=tp_shards, pad_per_shard=interm_pad_per_shard
            )
    else:
        gate_proj = None
        up_proj = None
        gate_proj_bias = None
        up_proj_bias = None
    # Get mesh mappers
    col_mesh_mapper = mesh_config.column_parallel(mesh_device)
    row_mesh_mapper = mesh_config.row_parallel(mesh_device)

    gate_up_mem_cfg = prefetch.weight_memory_config_for_load(
        mesh_device,
        (1, config.num_experts, config.hidden_size, intermediate_size_per_device),
        weight_dtype,
        grouped=True,
    )
    down_mem_cfg = prefetch.weight_memory_config_for_load(
        mesh_device,
        (1, config.num_experts, intermediate_size_per_device, config.hidden_size),
        weight_dtype,
        grouped=True,
    )

    # Load gate projection
    gate_proj_tt = ttnn.as_tensor(
        gate_proj,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=weight_dtype,
        mesh_mapper=col_mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"gate_proj{interm_cache_suffix}"),
        memory_config=gate_up_mem_cfg,
    )

    # Load up projection
    up_proj_tt = ttnn.as_tensor(
        up_proj,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=weight_dtype,
        mesh_mapper=col_mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"up_proj{interm_cache_suffix}"),
        memory_config=gate_up_mem_cfg,
    )
    bias_dtype = ttnn.bfloat16
    # Load gate bias
    gate_proj_bias_tt = ttnn.as_tensor(
        gate_proj_bias,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=bias_dtype,
        mesh_mapper=col_mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"gate_proj_bias{interm_cache_suffix}"),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Load up bias
    up_proj_bias_tt = ttnn.as_tensor(
        up_proj_bias,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=bias_dtype,
        mesh_mapper=col_mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"up_proj_bias{interm_cache_suffix}"),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Load down projection
    if state_dict:
        down_proj = state_dict["down_proj"].reshape(1, config.num_experts, config.intermediate_size, config.hidden_size)
        if interm_pad_per_shard > 0:
            down_proj = _pad_sharded_dim(down_proj, dim=-2, num_shards=tp_shards, pad_per_shard=interm_pad_per_shard)
        down_proj_bias = state_dict["down_proj_bias"].reshape(1, config.num_experts, config.hidden_size)
        # Handle row-parallel bias (must not be replicated across TP devices)
        if mesh_config.decode.tp > 1:
            down_proj_bias = torch.cat(
                [down_proj_bias] + [torch.zeros_like(down_proj_bias)] * (mesh_config.decode.tp - 1), dim=-1
            )
    else:
        down_proj = None
        down_proj_bias = None

    down_proj_tt = ttnn.as_tensor(
        down_proj,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=weight_dtype,
        mesh_mapper=row_mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"down_proj{interm_cache_suffix}"),
        memory_config=down_mem_cfg,
    )

    down_proj_bias_tt = ttnn.as_tensor(
        down_proj_bias,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=bias_dtype,
        mesh_mapper=col_mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"down_proj_bias"),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    return ExpertWeights(
        gate_proj=gate_proj_tt,
        up_proj=up_proj_tt,
        down_proj=down_proj_tt,
        gate_proj_bias=gate_proj_bias_tt,
        up_proj_bias=up_proj_bias_tt,
        down_proj_bias=down_proj_bias_tt,
        intermediate_size_per_device=intermediate_size_per_device,
    )
