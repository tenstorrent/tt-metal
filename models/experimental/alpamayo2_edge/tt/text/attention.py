# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision, matmul_compute_config, sdpa_compute_config
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    DECODE_O_PROJ_MATMUL,
    DECODE_QKV_MATMUL,
    PREFILL_MEMORY_CONFIG,
    PREFILL_O_PROJ_MATMUL,
    PREFILL_QKV_MATMUL,
    decode_heads_memory_config,
    decode_linear_compute_config,
    sdpa_decode_program_config,
    prefill_grid,
    prefill_output_dtype,
    sdpa_prefill_program_config,
)
from models.experimental.alpamayo2_edge.tt.text.decode_linear import TtDecodeLinear
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache, deallocate_copies
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk
from models.experimental.alpamayo2_edge.tt.text.rope import to_pair_order, transformation_matrix


class TtTextAttention(LightweightModule):
    """Causal GQA attention with M-RoPE.

    Prefill writes a chunk's keys and values at its cache index and attends to the cache up to
    the chunk's end; decode writes one token's at its cache index and attends to the cache up to it.
    """

    def __init__(self, device, config: TextConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.device = device
        self.prefill_grid = prefill_grid(device)
        self.num_heads = config.heads
        self.num_kv_heads = config.kv_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        # Prefill and decode each keep their own copy of the weights: decode reads them DRAM-sharded,
        # which the prefill matmuls' blocks do not match.
        q, k, v = (linear_weight(state_dict, f"{prefix}{name}_proj") for name in ("q", "k", "v"))
        qkv = torch.cat([to_pair_order(q, self.head_dim), to_pair_order(k, self.head_dim), v], dim=1)
        o_proj = linear_weight(state_dict, f"{prefix}o_proj")
        self.qkv = as_weight(qkv, device)
        self.o_proj = as_weight(o_proj, device)
        decode_compute = decode_linear_compute_config(device, precision.decode)
        self.qkv_decode = TtDecodeLinear(device, qkv, DECODE_QKV_MATMUL, precision.decode_weights, decode_compute)
        self.o_proj_decode = TtDecodeLinear(
            device, o_proj, DECODE_O_PROJ_MATMUL, precision.decode_weights, decode_compute
        )
        self.qkv_width = self.qkv.shape[-1]
        self.hidden = config.hidden
        self.prefill_compute_config = precision.prefill.compute_config(device)
        self.prefill_output_dtype = prefill_output_dtype(precision.prefill)
        # Rotary and attention follow their phase's matmuls: at bf16 accumulation the rotary drops its fp32
        # destination and the softmax takes the approximate exponential.
        prefill_fp32, decode_fp32 = precision.prefill.fp32_accumulation, precision.decode.fp32_accumulation
        self.prefill_rotary_compute_config = matmul_compute_config(device, fp32_accumulation=prefill_fp32)
        self.decode_rotary_compute_config = matmul_compute_config(device, fp32_accumulation=decode_fp32)
        self.sdpa_compute_config = sdpa_compute_config(device)
        self.sdpa_prefill_compute_config = sdpa_compute_config(device, precision.prefill.fidelity)
        self.trans_mat = transformation_matrix(device)
        self.sdpa_decode_program_config = sdpa_decode_program_config(
            device, precision.kv_cache, exp_approx=not decode_fp32
        )
        self.sdpa_prefill_program_config = sdpa_prefill_program_config(device, exp_approx=not prefill_fp32)

    def forward_prefill(self, x, chunk: PrefillChunk, cache: TtLayerKVCache):
        """``x`` ``[1, 1, chunk.rows, hidden]`` at cache index ``chunk.start``: writes the chunk's keys and
        values there and attends causally over every cache row up to the chunk's end, so the chunks
        before it must already be in the cache. Does not consume ``x``."""
        rows = x.shape[-2]
        qkv = ttnn.linear(
            x,
            self.qkv,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=PREFILL_QKV_MATMUL.program_config(rows, self.qkv_width, self.prefill_grid),
            compute_kernel_config=self.prefill_compute_config,
        )
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            transpose_k_heads=False,
            memory_config=PREFILL_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        q_rot, k_rot = (
            ttnn.experimental.rotary_embedding_llama(
                t, chunk.cos, chunk.sin, self.trans_mat, compute_kernel_config=self.prefill_rotary_compute_config
            )
            for t in (q, k)
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        keys, values = cache.as_cache_dtype(k_rot, v)
        cache.fill(keys, values, chunk.start)
        sdpa_kwargs = dict(
            scale=self.scale,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=self.sdpa_prefill_program_config,
            compute_kernel_config=self.sdpa_prefill_compute_config,
        )
        if chunk.start == 0:
            # A first chunk attends over its own rows only, so it reads them as written, without the cache's
            # paged view, and the SDPA writes the heads side by side itself.
            concat = ttnn.transformer.scaled_dot_product_attention(
                q_rot, keys, values, is_causal=True, output_concat_heads=True, **sdpa_kwargs
            )
        else:
            attn = cache.chunked_attention(q_rot, chunk.start, **sdpa_kwargs)
            concat = ttnn.experimental.nlp_concat_heads(attn, memory_config=PREFILL_MEMORY_CONFIG)
            ttnn.deallocate(attn)
        deallocate_copies((keys, values), (k_rot, v))
        for t in (q_rot, k_rot, v):
            ttnn.deallocate(t)
        out = ttnn.linear(
            concat,
            self.o_proj,
            memory_config=PREFILL_MEMORY_CONFIG,
            dtype=self.prefill_output_dtype,
            program_config=PREFILL_O_PROJ_MATMUL.program_config(rows, self.hidden, self.prefill_grid),
            compute_kernel_config=self.prefill_compute_config,
        )
        ttnn.deallocate(concat)
        return out

    def forward_decode(self, x, cos, sin, trans_mat, cache_index, cache: TtLayerKVCache):
        """``x`` ``[1, 1, DECODE_ROWS, hidden]`` holds the token in row 0, sharded as the decode residual, as is
        the output; ``cos``, ``sin``, ``trans_mat`` from ``TtDecodeRope.decode_tables``; ``cache_index`` is an
        int32 device tensor ``[1]``. Does not consume ``x``."""
        qkv = self.qkv_decode(x)
        # One user: the decode head ops treat rows as users.
        qkv = ttnn.reshape(qkv, (1, 1, 1, qkv.shape[-1]), (1, 1, qkv.shape[-2], qkv.shape[-1]))
        heads_memory_config = decode_heads_memory_config(self.head_dim)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=self.num_heads, num_kv_heads=self.num_kv_heads, memory_config=heads_memory_config
        )
        ttnn.deallocate(qkv)
        q_rot, k_rot = (
            ttnn.experimental.rotary_embedding_llama(
                t, cos, sin, trans_mat, is_decode_mode=True, compute_kernel_config=self.decode_rotary_compute_config
            )
            for t in (q, k)
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        # The fused update writes both caches in one op and takes the keys and values from different cores.
        v_moved = ttnn.to_memory_config(v, decode_heads_memory_config(self.head_dim, core=(1, 0)))
        ttnn.deallocate(v)
        ttnn.experimental.paged_fused_update_cache(
            cache.keys, k_rot, cache.values, v_moved, update_idxs_tensor=cache_index
        )
        ttnn.deallocate(k_rot)
        ttnn.deallocate(v_moved)
        attn = ttnn.transformer.scaled_dot_product_attention_decode(
            q_rot,
            cache.keys,
            cache.values,
            cur_pos_tensor=cache_index,
            scale=self.scale,
            program_config=self.sdpa_decode_program_config,
            compute_kernel_config=self.sdpa_compute_config,
            # GQA decode writes interleaved only; the head concat reads height shards.
            memory_config=DECODE_MEMORY_CONFIG,
        )
        ttnn.deallocate(q_rot)
        attn_sharded = ttnn.to_memory_config(attn, heads_memory_config)
        ttnn.deallocate(attn)
        concat = ttnn.experimental.nlp_concat_heads_decode(attn_sharded, num_heads=self.num_heads)
        ttnn.deallocate(attn_sharded)
        o_proj_input = ttnn.to_memory_config(concat, self.o_proj_decode.input_memory_config)
        ttnn.deallocate(concat)
        out = self.o_proj_decode(o_proj_input)
        ttnn.deallocate(o_proj_input)
        return out
