# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.vad.quasar.tt.tt_host_fallback import index, qttnn
import math
from models.experimental.vad.quasar.tt.matmul_helpers import linear_flatten_batch


def _batched_mm_core_grid(B, Nt, device):
    """Pick a core grid for a batched (B, Nt, *) matmul.

    When a batched matmul has many independent batches but a tiny per-batch
    problem (few query rows), ttnn's matmul heuristic collapses the whole op
    onto a single core. The motion/map decoders hit this: B = bsz*num_heads
    can be ~14000 with Nt == 1, so q@kᵀ and attn@v each run ~14 ms on one
    core. Spreading the batches across the grid drops that to ~0.25 ms with no
    change to the math (each core owns whole batches; the contraction is not
    split across cores). Large per-batch problems (e.g. DETR self-attn with
    Nt~900) already parallelize, so leave those to the heuristic.
    """
    if B < 64 or Nt > 8:
        return None
    cg = device.core_grid
    n = min(B, cg.x * cg.y)
    x = min(cg.x, n)
    y = max(1, min(cg.y, n // x))
    return ttnn.CoreGrid(y=y, x=x)


class TtMultiheadAttention:
    def __init__(
        self,
        params,
        device,
        embed_dims=256,
        num_heads=8,
        init_cfg=None,
        batch_first=False,
    ):
        super().__init__()
        self.params = params
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.device = device
        self.batch_first = batch_first
        self.attn_in_proj__weight = params.in_proj.weight
        self.attn_in_proj__bias = params.in_proj.bias
        self.attn_in_proj__weight_permute = qttnn.permute(self.attn_in_proj__weight, (1, 0))
        self.attn_in_proj__bias_squeeze = qttnn.squeeze(self.attn_in_proj__bias, 0)
        self.attn_out_proj_weight = params.out_proj.weight
        self.attn_out_proj_bias = params.out_proj.bias

    def __call__(
        self,
        query,
        key=None,
        value=None,
        identity=None,
        query_pos=None,
        key_pos=None,
        attn_mask=None,
        key_padding_mask=None,
        batch_first=False,
        **kwargs,
    ):
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None:
            if query_pos is not None:
                if query_pos.shape == key.shape:
                    key_pos = query_pos

        if query_pos is not None:
            if query.get_layout() != ttnn.TILE_LAYOUT:
                query = qttnn.to_layout(query, ttnn.TILE_LAYOUT)
            if query_pos.get_layout() != ttnn.TILE_LAYOUT:
                query_pos = qttnn.to_layout(query_pos, ttnn.TILE_LAYOUT)
            query = qttnn.add(query, query_pos)
        if key_pos is not None:
            if key.get_layout() != ttnn.TILE_LAYOUT:
                key = qttnn.to_layout(key, ttnn.TILE_LAYOUT)
            if key_pos.get_layout() != ttnn.TILE_LAYOUT:
                key_pos = qttnn.to_layout(key_pos, ttnn.TILE_LAYOUT)
            key = qttnn.add(key, key_pos)

        if batch_first:
            query = qttnn.permute(query, (1, 0))
            key = qttnn.permute(key, (1, 0))
            value = qttnn.permute(value, (1, 0))

        in_proj_bias = self.attn_in_proj__bias_squeeze

        in_proj_weight = self.attn_in_proj__weight_permute

        tgt_len, bsz, embed_dim = query.shape
        src_len, _, _ = key.shape

        q_weight = index(in_proj_weight)[: self.embed_dims, :]  # Query weights
        k_weight = index(in_proj_weight)[self.embed_dims : 2 * self.embed_dims, :]  # Key weights
        v_weight = index(in_proj_weight)[2 * self.embed_dims :, :]  # Value weights

        q_bias = index(in_proj_bias)[: self.embed_dims]  # Query biases
        k_bias = index(in_proj_bias)[self.embed_dims : 2 * self.embed_dims]  # Key biases
        v_bias = index(in_proj_bias)[2 * self.embed_dims :]  # Value biases

        q_batch_size, q_sequence_size, q_hidden_size = query.shape
        q_head_size = q_hidden_size // self.num_heads

        k_batch_size, k_sequence_size, k_hidden_size = key.shape
        k_head_size = k_hidden_size // self.num_heads

        v_batch_size, v_sequence_size, v_hidden_size = value.shape
        v_head_size = v_hidden_size // self.num_heads

        q_weight = qttnn.permute(q_weight, (1, 0))
        k_weight = qttnn.permute(k_weight, (1, 0))
        v_weight = qttnn.permute(v_weight, (1, 0))
        # Flatten leading dims into M (e.g. (901, 1, 256) -> (1, 1, 901, 256))
        # so the matmul heuristic sees the full row count instead of bsz=1.
        query = linear_flatten_batch(query, q_weight, bias=q_bias)
        key = linear_flatten_batch(key, k_weight, bias=k_bias)

        if value.get_layout() != ttnn.TILE_LAYOUT:
            value = qttnn.to_layout(value, ttnn.TILE_LAYOUT)
        value = linear_flatten_batch(value, v_weight, bias=v_bias)

        query = qttnn.reshape(query, (tgt_len, bsz * self.num_heads, q_head_size))
        query = qttnn.permute(query, (1, 0, 2))

        key = qttnn.reshape(key, (k_batch_size, bsz * self.num_heads, q_head_size))
        key = qttnn.permute(key, (1, 0, 2))

        value = qttnn.reshape(value, (v_batch_size, bsz * self.num_heads, q_head_size))
        value = qttnn.permute(value, (1, 0, 2))

        src_len = key.shape[1]

        B, Nt, E = query.shape
        q_scaled = qttnn.multiply(query, math.sqrt(1.0 / float(E)))
        key_transposed = qttnn.permute(key, (0, 2, 1))

        mm_core_grid = _batched_mm_core_grid(B, Nt, self.device)
        mm_kw = {"core_grid": mm_core_grid} if mm_core_grid is not None else {}

        if attn_mask is not None:
            attn_output_weights = qttnn.matmul(q_scaled, key_transposed, **mm_kw)
            attn_output_weights = qttnn.add(attn_output_weights, attn_mask)
        else:
            attn_output_weights = qttnn.matmul(q_scaled, key_transposed, **mm_kw)

        if key_padding_mask is not None:
            # (bsz, src_len), nonzero where the key is padding: those keys get no weight. The
            # scores are laid out (bsz * num_heads, tgt_len, src_len), batch-major.
            # Tilized as one row: a (bsz, src_len) mask with few keys has no tilize split on small grids.
            flat = qttnn.reshape(key_padding_mask, (1, bsz * src_len))
            masked = qttnn.gt(qttnn.to_layout(flat, ttnn.TILE_LAYOUT), 0.0)
            masked = qttnn.reshape(qttnn.multiply(masked, -1e9), (bsz, 1, 1, src_len))
            masked = qttnn.reshape(qttnn.repeat(masked, (1, self.num_heads, 1, 1)), (bsz * self.num_heads, 1, src_len))
            attn_output_weights = qttnn.add(attn_output_weights, masked)

        attn_output_weights = qttnn.softmax(attn_output_weights, dim=-1)

        attn_output = qttnn.matmul(attn_output_weights, value, **mm_kw)

        attn_output = qttnn.permute(attn_output, (1, 0, 2))
        attn_output = qttnn.reshape(attn_output, (tgt_len * bsz, embed_dim))

        attn_output = qttnn.linear(attn_output, self.attn_out_proj_weight, bias=self.attn_out_proj_bias)
        attn_output = qttnn.reshape(attn_output, (tgt_len, bsz, attn_output.shape[1]))
        if identity.get_layout() != ttnn.TILE_LAYOUT:
            identity = qttnn.to_layout(identity, ttnn.TILE_LAYOUT)

        return qttnn.add(attn_output, identity)
