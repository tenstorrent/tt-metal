# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.expert.inputs import expert_cache_start
from models.experimental.alpamayo2_edge.tt.expert.model_config import (
    EXPERT_MEMORY_CONFIG,
    EXPERT_O_PROJ_MATMUL,
    EXPERT_QKV_MATMUL,
    expert_residual_memory_config,
    sdpa_expert_program_config,
)
from models.experimental.alpamayo2_edge.tt.model_config import Precision, matmul_compute_config, sdpa_compute_config
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.rope import to_pair_order, transformation_matrix
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight


class TtExpertAttention(LightweightModule):
    """The action tokens attend, without a causal mask, to the
    language model's cache of the same layer up to the end of the chain of thought and to themselves.

    Their keys and values go to the last cache rows (``expert_cache_start``), which the next flow step
    overwrites; every row before those, the prompt and the chain of thought included, is untouched.
    """

    def __init__(self, device, config: TextConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.device = device
        self.num_heads = config.heads
        self.num_kv_heads = config.kv_heads
        # The queries carry the softmax scale, so SDPA runs at scale 1: at any other scale it rescales the mask
        # into a new tensor on every call. The rotary embedding is linear, so it keeps the scale. Queries and keys
        # are in the cache's pair order (tt/text/rope.py).
        q = linear_weight(state_dict, f"{prefix}q_proj") * config.head_dim**-0.5
        k, v = (linear_weight(state_dict, f"{prefix}{name}_proj") for name in ("k", "v"))
        qkv = torch.cat([to_pair_order(q, config.head_dim), to_pair_order(k, config.head_dim), v], dim=1)
        self.qkv = as_weight(qkv, device, precision.expert_weights)
        self.o_proj = as_weight(linear_weight(state_dict, f"{prefix}o_proj"), device, precision.expert_weights)
        grid = device.compute_with_storage_grid_size()
        self.grid = ttnn.CoreGrid(x=grid.x, y=grid.y)
        self.matmul_compute_config = precision.expert.compute_config(device)
        self.rotary_compute_config = matmul_compute_config(device, fp32_accumulation=precision.expert.fp32_accumulation)
        self.sdpa_compute_config = sdpa_compute_config(device, precision.expert.fidelity)
        self.trans_mat = transformation_matrix(device)

    def forward(self, x, cos, sin, mask, cache: TtLayerKVCache):
        """``x`` ``[1, 1, n_waypoints, hidden]``; ``cos``, ``sin`` ``[1, 1, n_waypoints, head_dim]``; ``mask``
        ``[1, 1, query rows per KV head, cache rows]`` (``TtExpertInputs``). Does not consume ``x``."""
        rows = x.shape[-2]
        qkv = ttnn.linear(
            x,
            self.qkv,
            program_config=EXPERT_QKV_MATMUL.program_config(rows, self.qkv.shape[-1], self.grid),
            memory_config=EXPERT_MEMORY_CONFIG,
            compute_kernel_config=self.matmul_compute_config,
        )
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            transpose_k_heads=False,
            memory_config=EXPERT_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        # Decode attention reads its queries from DRAM.
        q_rot, k_rot = (
            ttnn.experimental.rotary_embedding_llama(
                t, cos, sin, self.trans_mat, compute_kernel_config=self.rotary_compute_config, memory_config=memory
            )
            for t, memory in ((q, ttnn.DRAM_MEMORY_CONFIG), (k, EXPERT_MEMORY_CONFIG))
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        start = expert_cache_start(cache.keys.shape[2], rows)
        cache.fill(k_rot, v, start)
        ttnn.deallocate(k_rot)
        ttnn.deallocate(v)
        # Each KV head is one decode user, its query rows the action tokens of the query heads sharing it, which
        # are consecutive; ``[1, kv_heads, rows, head_dim]`` and ``[kv_heads, 1, rows, head_dim]`` are one layout.
        group = self.num_heads // self.num_kv_heads
        heads, cache_rows, head_dim = q_rot.shape[1], cache.keys.shape[2], cache.keys.shape[3]
        attn = ttnn.transformer.scaled_dot_product_attention_decode(
            ttnn.reshape(q_rot, (1, self.num_kv_heads, group * rows, head_dim)),
            ttnn.reshape(cache.keys, (self.num_kv_heads, 1, cache_rows, head_dim)),
            ttnn.reshape(cache.values, (self.num_kv_heads, 1, cache_rows, head_dim)),
            is_causal=False,
            attn_mask=mask,
            scale=1.0,
            program_config=sdpa_expert_program_config(self.device),
            compute_kernel_config=self.sdpa_compute_config,
            memory_config=EXPERT_MEMORY_CONFIG,
        )
        ttnn.deallocate(q_rot)
        attn = ttnn.reshape(attn, (1, heads, rows, head_dim))
        concat = ttnn.experimental.nlp_concat_heads(attn, memory_config=EXPERT_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        out = ttnn.linear(
            concat,
            self.o_proj,
            program_config=EXPERT_O_PROJ_MATMUL.program_config(rows, self.o_proj.shape[-1]),
            memory_config=expert_residual_memory_config(rows, self.o_proj.shape[-1]),
            compute_kernel_config=self.matmul_compute_config,
        )
        ttnn.deallocate(concat)
        return out
