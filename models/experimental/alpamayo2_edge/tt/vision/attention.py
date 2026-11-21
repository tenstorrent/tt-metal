# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Non-causal self-attention within each frame of a packed group.

The heads of the whole group are split once; each run of equally sized frames is then
sliced out and viewed as ``[heads, frames, rows, head_dim]``, so dense SDPA treats the
heads as its batch and the frames as its heads, and each (head, frame) pair attends
only within the frame. A mask hides each frame's padded keys.

Heads are padded from ``head_dim`` to a whole number of tiles with zero weights and
biases: the padded Q/K columns add nothing to the scores and the padded V columns
come out as zeros, which the zero rows of the padded output projection drop.
"""

import torch
import torch.nn.functional as F

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    OUT_PROJ_MATMUL,
    QKV_MATMUL,
    residual_memory_config,
    round_up_to_tile,
    sdpa_compute_config,
    sdpa_program_config,
)
from models.experimental.alpamayo2_edge.tt.vision.linear import TtLinear


class TtVisionAttention(LightweightModule):
    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.padded_head_dim = round_up_to_tile(self.head_dim)
        self.scale = self.head_dim**-0.5

        def pad_heads(t):
            # [num_heads * head_dim, ...] -> [num_heads * padded_head_dim, ...]
            t = t.reshape(self.num_heads, self.head_dim, *t.shape[1:])
            pad = [0, 0] * (t.ndim - 2) + [0, self.padded_head_dim - self.head_dim]
            return F.pad(t, pad).reshape(self.num_heads * self.padded_head_dim, *t.shape[2:])

        def proj(name, part):
            t = state_dict[f"{prefix}{name}.{part}"]
            # The softmax scale lives in Q, so SDPA runs unscaled and does not rescale its mask on every call.
            return pad_heads(t * self.scale if name == "q_proj" else t)

        qkv = ("q_proj", "k_proj", "v_proj")
        self.qkv = TtLinear(
            device,
            torch.cat([proj(n, "weight") for n in qkv]).T.contiguous(),
            torch.cat([proj(n, "bias") for n in qkv]),
            QKV_MATMUL,
        )
        self.out_proj = TtLinear(
            device,
            pad_heads(state_dict[f"{prefix}out_proj.weight"].T).contiguous(),
            state_dict[f"{prefix}out_proj.bias"],
            OUT_PROJ_MATMUL,
        )

        self.device = device
        self.sdpa_config = sdpa_compute_config(device)

    def forward(self, x, layout):
        """``x`` ``[1, 1, S, hidden]``, sharded like the residual stream, as is the output.
        ``layout`` is the group's ``FrameLayout``.

        Consumes ``x``: it is freed once the QKV projection has read it, to make room in L1 for the heads.
        """
        xqkv = self.qkv(x)
        ttnn.deallocate(x)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=self.num_heads,
            num_kv_heads=self.num_heads,
            transpose_k_heads=False,
            memory_config=ACTIVATION_MEMORY_CONFIG,
        )
        ttnn.deallocate(xqkv)

        parts = []
        for segment in layout.segments:
            begin, end = segment.row_start, segment.row_start + segment.rows

            def frames(t):
                part = ttnn.slice(
                    t,
                    [0, 0, begin, 0],
                    [1, self.num_heads, end, self.padded_head_dim],
                    memory_config=ACTIVATION_MEMORY_CONFIG,
                )
                return ttnn.reshape(
                    part, (self.num_heads, segment.num_frames, segment.frame_rows, self.padded_head_dim)
                )

            fq, fk, fv = frames(q), frames(k), frames(v)
            out = ttnn.transformer.scaled_dot_product_attention(
                fq,
                fk,
                fv,
                is_causal=False,
                attn_mask=segment.mask,
                scale=1.0,
                memory_config=ACTIVATION_MEMORY_CONFIG,
                compute_kernel_config=self.sdpa_config,
                program_config=sdpa_program_config(self.device, segment.frame_rows),
            )
            for t in (fq, fk, fv):
                ttnn.deallocate(t)
            parts.append(ttnn.reshape(out, (1, self.num_heads, segment.rows, self.padded_head_dim)))
        for t in (q, k, v):
            ttnn.deallocate(t)
        if layout.tail is not None:
            parts.append(layout.tail)

        heads = ttnn.concat(parts, dim=2, memory_config=ACTIVATION_MEMORY_CONFIG)
        for t in parts[: len(layout.segments)]:
            ttnn.deallocate(t)
        attn = ttnn.experimental.nlp_concat_heads(heads, memory_config=ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(heads)

        projected = self.out_proj(attn)
        ttnn.deallocate(attn)
        out = ttnn.interleaved_to_sharded(projected, residual_memory_config(projected.shape[-2], projected.shape[-1]))
        ttnn.deallocate(projected)
        return out
