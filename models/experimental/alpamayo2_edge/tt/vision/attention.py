# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Non-causal self-attention within each frame of a packed group.

Each run of equally sized frames, up to that frame size's SDPA batch, is sliced out of
the fused QKV rows and viewed as ``[frames, 1, frame_rows, qkv]``, a batch of frames that
splits into heads and goes through dense SDPA, so each frame attends only within itself.
The keys and values carry the frame's patch count as their logical length, so SDPA masks the
padded keys itself. SDPA writes the heads side by side, the layout the output projection reads.

Heads are padded from ``head_dim`` to a whole number of tiles with zero weights and
biases: the padded Q/K columns add nothing to the scores and the padded V columns
come out as zeros, which the zero rows of the padded output projection drop.
"""

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.common.config import VisionConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision, round_up_to_tile, sdpa_compute_config
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    residual_grid,
    sharded_memory_config,
    vision_matmuls,
)
from models.experimental.alpamayo2_edge.tt.vision.attention_layout import FrameLayout
from models.experimental.alpamayo2_edge.tt.vision.linear import TtVisionLinear


def heads_width(config) -> int:
    """Width of the attention output: every head side by side, each padded to whole tiles."""
    return config.heads * round_up_to_tile(config.hidden // config.heads)


class TtVisionAttention(LightweightModule):
    def __init__(self, device, config: VisionConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.num_heads = config.heads
        self.head_dim = config.hidden // config.heads
        self.padded_head_dim = round_up_to_tile(self.head_dim)
        self.residual = residual_grid(device, config.hidden)
        self.scale = self.head_dim**-0.5

        def pad_heads(t):
            # [num_heads * head_dim, ...] -> [num_heads * padded_head_dim, ...]
            t = t.reshape(self.num_heads, self.head_dim, *t.shape[1:])
            pad = [0, 0] * (t.ndim - 2) + [0, self.padded_head_dim - self.head_dim]
            return F.pad(t, pad).reshape(self.num_heads * self.padded_head_dim, *t.shape[2:])

        def proj(name, part):
            t = state_dict[f"{prefix}{name}.{part}"]
            # The softmax scale lives in Q, so SDPA runs unscaled: its default scale would use the padded head_dim.
            return pad_heads(t * self.scale if name == "q_proj" else t)

        matmuls = vision_matmuls(precision)
        qkv = ("q_proj", "k_proj", "v_proj")
        self.qkv = TtVisionLinear(
            device,
            torch.cat([proj(n, "weight") for n in qkv]).T.contiguous(),
            torch.cat([proj(n, "bias") for n in qkv]),
            matmuls.qkv,
            self.residual,
            precision,
        )
        self.out_proj = TtVisionLinear(
            device,
            pad_heads(state_dict[f"{prefix}out_proj.weight"].T).contiguous(),
            state_dict[f"{prefix}out_proj.bias"],
            matmuls.out_proj,
            self.residual,
            precision,
        )

        self.device = device
        self.compute_config = sdpa_compute_config(device)

    def forward(self, x, layout: FrameLayout):
        """``x`` ``[1, 1, S, hidden]``, sharded like the residual stream, as is the output.

        Consumes ``x``: it is freed once the QKV projection has read it, to make room in L1 for the heads.
        """
        xqkv = self.qkv(x)
        ttnn.deallocate(x)
        qkv_width = xqkv.shape[-1]

        parts = []
        for segment in layout.segments:
            rows = ttnn.slice(
                xqkv,
                [0, 0, segment.row_start, 0],
                [1, 1, segment.row_start + segment.rows, qkv_width],
                memory_config=ACTIVATION_MEMORY_CONFIG,
            )
            frames = ttnn.reshape(rows, (segment.num_frames, 1, segment.frame_rows, qkv_width))
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                frames,
                num_heads=self.num_heads,
                num_kv_heads=self.num_heads,
                transpose_k_heads=False,
                memory_config=ACTIVATION_MEMORY_CONFIG,
            )
            ttnn.deallocate(rows)
            n, heads, frame_rows, head_dim = k.shape
            # Same buffers, logical length the frame's patches: SDPA masks the keys past it.
            k, v = (
                ttnn.reshape(t, (n, heads, segment.patches, head_dim), (n, heads, frame_rows, head_dim)) for t in (k, v)
            )
            out = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=False,
                scale=1.0,
                memory_config=ACTIVATION_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
                program_config=segment.sdpa.program_config(self.device),
                output_concat_heads=True,
            )
            for t in (q, k, v):
                ttnn.deallocate(t)
            parts.append(ttnn.reshape(out, (1, 1, segment.rows, out.shape[-1])))
        ttnn.deallocate(xqkv)
        if layout.tail is not None:
            parts.append(layout.tail)

        attn = ttnn.concat(parts, dim=2, memory_config=ACTIVATION_MEMORY_CONFIG)
        # The tail is shared through FrameLayoutCache and stays allocated.
        for t in parts[: len(layout.segments)]:
            ttnn.deallocate(t)

        projected = self.out_proj(attn)
        ttnn.deallocate(attn)
        out = ttnn.interleaved_to_sharded(
            projected, sharded_memory_config(projected.shape[-2], projected.shape[-1], self.residual)
        )
        ttnn.deallocate(projected)
        return out
