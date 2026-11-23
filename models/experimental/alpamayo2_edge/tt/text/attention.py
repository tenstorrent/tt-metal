# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import as_weight, matmul_compute_config, sdpa_compute_config
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    decode_heads_memory_config,
    sdpa_decode_program_config,
    sdpa_prefill_program_config,
)
from models.experimental.alpamayo2_edge.tt.model_config import linear_weight


class TtKVCache:
    """One layer's keys and values ``[1, kv_heads, max_len, head_dim]`` in DRAM, by cache index."""

    def __init__(self, device, config, max_len: int):
        shape = (1, config.num_key_value_heads, max_len, config.head_dim)

        def zeros():
            return ttnn.from_torch(
                torch.zeros(shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.keys = zeros()
        self.values = zeros()


class TtTextAttention(LightweightModule):
    """Causal GQA attention with M-RoPE.

    Prefill writes the prompt's keys and values to the cache from index 0; decode writes one
    token's at its cache index and attends to the cache up to it.
    """

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        self.device = device
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        self.qkv = as_weight(
            torch.cat([linear_weight(state_dict, f"{prefix}{name}_proj") for name in ("q", "k", "v")], dim=1), device
        )
        self.o_proj = as_weight(linear_weight(state_dict, f"{prefix}o_proj"), device)
        self.matmul_compute_config = matmul_compute_config(device)
        self.sdpa_compute_config = sdpa_compute_config(device)

    def forward_prefill(self, x, cos, sin, cache: TtKVCache):
        """``x`` ``[1, 1, rows, hidden]`` from cache index 0; does not consume ``x``."""
        qkv = ttnn.linear(
            x, self.qkv, memory_config=PREFILL_MEMORY_CONFIG, compute_kernel_config=self.matmul_compute_config
        )
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            transpose_k_heads=False,
            memory_config=PREFILL_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        q_rot = ttnn.experimental.rotary_embedding_hf(q, cos, sin, compute_kernel_config=self.matmul_compute_config)
        k_rot = ttnn.experimental.rotary_embedding_hf(k, cos, sin, compute_kernel_config=self.matmul_compute_config)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.fill_cache(cache.keys, k_rot, 0)
        ttnn.fill_cache(cache.values, v, 0)
        attn = ttnn.transformer.scaled_dot_product_attention(
            q_rot,
            k_rot,
            v,
            is_causal=True,
            scale=self.scale,
            program_config=sdpa_prefill_program_config(self.device),
            compute_kernel_config=self.sdpa_compute_config,
        )
        for t in (q_rot, k_rot, v):
            ttnn.deallocate(t)
        concat = ttnn.experimental.nlp_concat_heads(attn, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        out = ttnn.linear(
            concat, self.o_proj, memory_config=PREFILL_MEMORY_CONFIG, compute_kernel_config=self.matmul_compute_config
        )
        ttnn.deallocate(concat)
        return out

    def forward_decode(self, x, cos, sin, cache_index, cache: TtKVCache):
        """``x`` ``[1, 1, TILE, hidden]`` holds the token in row 0; ``cache_index`` is an int32 device
        tensor ``[1]``. Does not consume ``x``."""
        qkv = ttnn.linear(
            x, self.qkv, memory_config=DECODE_MEMORY_CONFIG, compute_kernel_config=self.matmul_compute_config
        )
        # One user: the decode head ops treat rows as users.
        qkv = ttnn.reshape(qkv, (1, 1, 1, qkv.shape[-1]), (1, 1, qkv.shape[-2], qkv.shape[-1]))
        heads_memory_config = decode_heads_memory_config(self.head_dim)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=self.num_heads, num_kv_heads=self.num_kv_heads, memory_config=heads_memory_config
        )
        ttnn.deallocate(qkv)
        q_rot = ttnn.experimental.rotary_embedding_hf(
            q, cos, sin, is_decode_mode=True, compute_kernel_config=self.matmul_compute_config
        )
        k_rot = ttnn.experimental.rotary_embedding_hf(
            k, cos, sin, is_decode_mode=True, compute_kernel_config=self.matmul_compute_config
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.experimental.paged_update_cache(cache.keys, k_rot, update_idxs_tensor=cache_index)
        ttnn.experimental.paged_update_cache(cache.values, v, update_idxs_tensor=cache_index)
        ttnn.deallocate(k_rot)
        ttnn.deallocate(v)
        attn = ttnn.transformer.scaled_dot_product_attention_decode(
            q_rot,
            cache.keys,
            cache.values,
            cur_pos_tensor=cache_index,
            scale=self.scale,
            program_config=sdpa_decode_program_config(self.device),
            compute_kernel_config=self.sdpa_compute_config,
            # GQA decode writes interleaved only; the head concat reads height shards.
            memory_config=DECODE_MEMORY_CONFIG,
        )
        ttnn.deallocate(q_rot)
        attn_sharded = ttnn.to_memory_config(attn, heads_memory_config)
        ttnn.deallocate(attn)
        concat = ttnn.experimental.nlp_concat_heads_decode(attn_sharded, num_heads=self.num_heads)
        ttnn.deallocate(attn_sharded)
        concat_interleaved = ttnn.sharded_to_interleaved(concat, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(concat)
        out = ttnn.linear(
            concat_interleaved,
            self.o_proj,
            memory_config=DECODE_MEMORY_CONFIG,
            compute_kernel_config=self.matmul_compute_config,
        )
        ttnn.deallocate(concat_interleaved)
        return out
