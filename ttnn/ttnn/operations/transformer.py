# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import ttnn
from ttnn.operations.transformer_golden import (
    chunk_gated_delta_rule_golden,
    chunked_flash_mla_prefill_golden,
    chunked_scaled_dot_product_attention_golden,
    exp_ring_joint_scaled_dot_product_attention_golden,
    flash_mla_prefill_golden,
    flash_multi_latent_attention_decode_golden,
    fused_recurrent_gated_delta_rule_golden,
    gated_delta_attn_seq_golden,
    joint_scaled_dot_product_attention_golden,
    paged_flash_multi_latent_attention_decode_golden,
    paged_scaled_dot_product_attention_decode_golden,
    ring_distributed_scaled_dot_product_attention_golden,
    ring_joint_scaled_dot_product_attention_golden,
    ring_mla_golden,
    scaled_dot_product_attention_decode_golden,
    scaled_dot_product_attention_golden,
    sparse_sdpa_golden,
    sparse_sdpa_msa_golden,
)

SDPAProgramConfig = ttnn._ttnn.operations.transformer.SDPAProgramConfig
PagedCacheGeometryOverride = ttnn._ttnn.operations.transformer.PagedCacheGeometryOverride
SparseKVFormat = ttnn._ttnn.operations.transformer.SparseKVFormat
ChunkGdnMonoProgramConfig = ttnn._ttnn.operations.transformer.ChunkGdnMonoProgramConfig
ChunkGdnPhasedProgramConfig = ttnn._ttnn.operations.transformer.ChunkGdnPhasedProgramConfig
ChunkGdnFusedProgramConfig = ttnn._ttnn.operations.transformer.ChunkGdnFusedProgramConfig
ChunkGdnWyInverse = ttnn._ttnn.operations.transformer.ChunkGdnWyInverse
FusedRecurrentGdnProgramConfig = ttnn._ttnn.operations.transformer.FusedRecurrentGdnProgramConfig
FusedRecurrentGdnGeometry = ttnn._ttnn.operations.transformer.FusedRecurrentGdnGeometry
fused_recurrent_gated_delta_rule_geometry = ttnn._ttnn.operations.transformer.fused_recurrent_gated_delta_rule_geometry


def _golden_function(
    input_tensor: ttnn.Tensor,
    kv_input_tensor: Optional[ttnn.Tensor] = None,
    *,
    num_heads,
    num_kv_heads=None,
    transpose_key=True,
    **_,
):
    import torch

    if kv_input_tensor is not None:
        input_tensor = torch.cat([input_tensor, kv_input_tensor], dim=-1)

    if num_kv_heads is None:
        num_kv_heads = num_heads

    batch_size, sequence_size, hidden_size = input_tensor.shape
    # Subtract head sizes for key and value
    head_size = hidden_size // (num_heads + 2 * num_kv_heads)

    q_hidden = num_heads * head_size
    kv_hidden = 2 * num_kv_heads * head_size

    query_flat = input_tensor[..., :q_hidden]
    kv_flat = input_tensor[..., q_hidden : q_hidden + kv_hidden]

    # Reshape Q, K, V
    query = query_flat.reshape(batch_size, sequence_size, num_heads, head_size)
    kv = kv_flat.reshape(batch_size, sequence_size, 2 * num_kv_heads, head_size)

    key = kv[..., :num_kv_heads, :]
    value = kv[..., num_kv_heads:, :]

    # Permute to (batch, num_heads, seq_len, head_size)
    query = query.permute(0, 2, 1, 3).contiguous()
    key = key.permute(0, 2, 1, 3).contiguous()
    value = value.permute(0, 2, 1, 3).contiguous()

    if transpose_key:
        key = key.permute(0, 1, 3, 2).contiguous()

    return query, key, value


ttnn.attach_golden_function(
    ttnn.transformer.split_query_key_value_and_split_heads,
    golden_function=_golden_function,
)


def _preprocess_experimental_split_qkv_golden_inputs(function_args, function_kwargs):
    input_tensor = function_args[0] if function_args else function_kwargs["input_tensor"]
    golden_args, golden_kwargs = ttnn.decorators.default_preprocess_golden_function_inputs(
        function_args, function_kwargs
    )
    if isinstance(input_tensor, ttnn.Tensor):
        padded_shape = input_tensor.padded_shape
        if input_tensor.is_sharded():
            shard_width = input_tensor.memory_config().shard_spec.shape[-1]
            golden_kwargs["_ttnn_qkv_width_shards"] = padded_shape[-1] // shard_width
        if tuple(input_tensor.shape) != tuple(padded_shape):
            golden_kwargs["_ttnn_qkv_padded_input"] = ttnn.decorators.to_torch_for_comparison(
                input_tensor.reshape(padded_shape)
            )
    return golden_args, golden_kwargs


def _split_query_key_value_and_split_heads_experimental_golden(
    input_tensor,
    compute_with_storage_grid_size,
    *,
    num_heads=16,
    _ttnn_qkv_width_shards=1,
    _ttnn_qkv_padded_input=None,
    **_,
):
    if _ttnn_qkv_padded_input is not None:
        # Keep the incoming golden's logical values and borrow only the device input's padding.
        logical_region = tuple(slice(extent) for extent in input_tensor.shape)
        padded_input = _ttnn_qkv_padded_input.to(input_tensor.dtype).clone()
        padded_input[logical_region] = input_tensor
        input_tensor = padded_input
    batch_size, _, sequence_size, hidden_size = input_tensor.shape
    head_size = hidden_size // (3 * num_heads)
    # Each width shard stores Q, K, and V for its own subset of heads.
    grouped = input_tensor.reshape(
        batch_size, sequence_size, _ttnn_qkv_width_shards, 3, num_heads // _ttnn_qkv_width_shards, head_size
    )
    query, key, value = (part.flatten(2, 3) for part in grouped.unbind(dim=3))
    return (
        query.permute(0, 2, 1, 3).contiguous(),
        key.permute(0, 2, 3, 1).contiguous(),
        value.permute(0, 2, 1, 3).contiguous(),
    )


ttnn.attach_golden_function(
    ttnn.experimental.split_query_key_value_and_split_heads,
    golden_function=_split_query_key_value_and_split_heads_experimental_golden,
    preprocess_golden_function_inputs=_preprocess_experimental_split_qkv_golden_inputs,
)


def _golden_function(input_tensor: ttnn.Tensor, *, head_size=None, attention_mask=None, **_):
    import torch

    if head_size is not None:
        scaler = 1 / (head_size**0.5)
    else:
        scaler = 1.0

    input_tensor = input_tensor * scaler

    if attention_mask is not None:
        input_tensor += attention_mask

    return torch.softmax(input_tensor, -1)


ttnn.attach_golden_function(
    ttnn.transformer.attention_softmax,
    golden_function=_golden_function,
)


ttnn.attach_golden_function(
    ttnn.transformer.attention_softmax_,
    golden_function=_golden_function,
)


def _golden_function(input_tensor: ttnn.Tensor, **_):
    import torch

    batch_size, num_heads, sequence_size, head_size = input_tensor.shape

    output_tensor = torch.permute(input_tensor, (0, 2, 1, 3)).contiguous().clone()
    output_tensor = (
        torch.reshape(output_tensor, (batch_size, sequence_size, num_heads * head_size)).contiguous().clone()
    )
    return output_tensor


ttnn.attach_golden_function(ttnn.transformer.concatenate_heads, golden_function=_golden_function)

ttnn.attach_golden_function(ttnn.experimental.concatenate_heads, golden_function=_golden_function)


def _golden_function(x, cos_cached, sin_cached, token_idx, **_):
    import torch

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(x, cos_cached, sin_cached, token_idx=0):
        cos = cos_cached[:, :, token_idx : token_idx + 1, ...]
        sin = sin_cached[:, :, token_idx : token_idx + 1, ...]
        x_embed = (x * cos) + (rotate_half(x) * sin)
        return x_embed

    pt_out = apply_rotary_pos_emb(x, cos_cached, sin_cached, token_idx)
    return pt_out


ttnn.attach_golden_function(ttnn.experimental.rotary_embedding, golden_function=_golden_function)

ttnn.attach_golden_function(
    ttnn.transformer.chunk_gated_delta_rule,
    golden_function=chunk_gated_delta_rule_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.fused_recurrent_gated_delta_rule,
    golden_function=fused_recurrent_gated_delta_rule_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.chunked_flash_mla_prefill,
    golden_function=chunked_flash_mla_prefill_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.chunked_scaled_dot_product_attention,
    golden_function=chunked_scaled_dot_product_attention_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.exp_ring_joint_scaled_dot_product_attention,
    golden_function=exp_ring_joint_scaled_dot_product_attention_golden,
    output_tensor_kwarg_names=(
        "persistent_output_buffer_k",
        "persistent_output_buffer_v",
    ),
)
ttnn.attach_golden_function(
    ttnn.transformer.flash_mla_prefill,
    golden_function=flash_mla_prefill_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.flash_multi_latent_attention_decode,
    golden_function=flash_multi_latent_attention_decode_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.gated_delta_attn_seq,
    golden_function=gated_delta_attn_seq_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.joint_scaled_dot_product_attention,
    golden_function=joint_scaled_dot_product_attention_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.paged_flash_multi_latent_attention_decode,
    golden_function=paged_flash_multi_latent_attention_decode_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.paged_scaled_dot_product_attention_decode,
    golden_function=paged_scaled_dot_product_attention_decode_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.ring_distributed_scaled_dot_product_attention,
    golden_function=ring_distributed_scaled_dot_product_attention_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.ring_joint_scaled_dot_product_attention,
    golden_function=ring_joint_scaled_dot_product_attention_golden,
    output_tensor_kwarg_names=(
        "persistent_output_buffer_k",
        "persistent_output_buffer_v",
        "persistent_output_buffer_joint_k",
        "persistent_output_buffer_joint_v",
    ),
)


def _sequence_shard_count(tensor, dim):
    rank = len(tensor.shape)
    dim %= rank
    topology = tensor.tensor_topology()
    count = 1
    for placement, size in zip(topology.placements(), topology.distribution_shape()):
        if isinstance(placement, ttnn.PlacementShard) and placement.dim % rank == dim:
            count *= int(size)
    return count


def _preprocess_ring_mla_golden_inputs(function_args, function_kwargs):
    # Split KV (cluster_axis=None, more KV than Q sequence shards) lays KV out block-cyclically; the
    # golden needs the source count to restore global sequence order.
    function_kwargs = dict(function_kwargs)
    if function_kwargs.get("cluster_axis") is None:
        query = function_args[0] if function_args else function_kwargs["input_tensor_q"]
        kv = function_args[1] if len(function_args) > 1 else function_kwargs["input_tensor_kv"]
        q_shards = _sequence_shard_count(query, 2)
        kv_shards = _sequence_shard_count(kv, function_kwargs.get("dim", 2))
        if kv_shards > q_shards:
            function_kwargs["_ttnn_ring_mla_kv_sources"] = kv_shards
    return ttnn.decorators.default_preprocess_golden_function_inputs(function_args, function_kwargs)


ttnn.attach_golden_function(
    ttnn.transformer.ring_mla,
    golden_function=ring_mla_golden,
    preprocess_golden_function_inputs=_preprocess_ring_mla_golden_inputs,
    output_tensor_kwarg_names=("persistent_output_buffer_kv",),
)
ttnn.attach_golden_function(
    ttnn.transformer.scaled_dot_product_attention,
    golden_function=scaled_dot_product_attention_golden,
)
ttnn.attach_golden_function(
    ttnn.transformer.scaled_dot_product_attention_decode,
    golden_function=scaled_dot_product_attention_decode_golden,
)


def _preprocess_sparse_sdpa_golden_inputs(function_args, function_kwargs):
    function_args = list(function_args)
    function_kwargs = dict(function_kwargs)
    if function_kwargs.get("block_cyclic_sp_axis") is not None:
        query = function_args[0] if function_args else function_kwargs["q"]
        mesh_device = query.device()
        if mesh_device is None:
            raise ValueError("Block-cyclic sparse SDPA comparison requires the query's mesh device")
        function_kwargs["_ttnn_sparse_sdpa_mesh_shape"] = tuple(int(dimension) for dimension in mesh_device.shape)

    if function_kwargs.get("kv_format") == SparseKVFormat.SCALED_FP8:
        if len(function_args) > 1:
            packed_kv = ttnn.decorators.to_torch_for_comparison(function_args[1], preserve_fp8_bytes=True)
            function_args[1] = packed_kv
        elif "kv" in function_kwargs:
            packed_kv = ttnn.decorators.to_torch_for_comparison(function_kwargs["kv"], preserve_fp8_bytes=True)
            function_kwargs["kv"] = packed_kv
        else:
            raise ValueError("Scaled-FP8 sparse SDPA comparison requires a KV tensor")
        # Global preprocessing converts the original FP8 argument independently. The wrapper's metadata merge
        # copies this operation-scoped override into the global golden call so packed mixed-format rows stay bytes.
        function_kwargs["_ttnn_sparse_sdpa_packed_kv"] = packed_kv
    return ttnn.decorators.default_preprocess_golden_function_inputs(function_args, function_kwargs)


ttnn.attach_golden_function(
    ttnn.transformer.sparse_sdpa,
    golden_function=sparse_sdpa_golden,
    preprocess_golden_function_inputs=_preprocess_sparse_sdpa_golden_inputs,
)
ttnn.attach_golden_function(
    ttnn.transformer.sparse_sdpa_msa,
    golden_function=sparse_sdpa_msa_golden,
)


__all__ = []
