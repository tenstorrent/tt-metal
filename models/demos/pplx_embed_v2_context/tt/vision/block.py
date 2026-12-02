# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision block (HF `Qwen3_5VisionBlock`), pre-norm:

  x = x + attn(norm1(x))      norm1 output in precision.attn_input_dtype (fp32: the qkv projection
  x = x + mlp(norm2(x))       runs at full precision), norm2 output in activation_dtype (bf16)

Contract
  forward(x, cos, sin, inputs, free_input=False)
  x      : [1, 1, N, 768] TILE float32 residual stream (packed VisionInputs layout).
  cos/sin: [1, 1, N, 64] TILE float32 (VisionRotaryEmbedding).
  output : [1, 1, N, 768] TILE float32. free_input deallocates x.
"""

from __future__ import annotations

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.attention import VisionAttention
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig, VisionPrecisionConfig
from models.demos.pplx_embed_v2_context.tt.vision.layer_norm import LayerNorm
from models.demos.pplx_embed_v2_context.tt.vision.mlp import VisionMLP
from models.demos.pplx_embed_v2_context.tt.weights import substate


class VisionBlock(LightweightModule):
    def __init__(self, norm1: LayerNorm, attn: VisionAttention, norm2: LayerNorm, mlp: VisionMLP, precision):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.mlp = norm1, attn, norm2, mlp
        self.precision = precision

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: VisionConfig,
        device,
        precision: VisionPrecisionConfig,
        max_patches: int,
        cache_dir=None,
        prefix: str = "",
    ) -> "VisionBlock":
        """state: the `blocks.<i>.` substate; prefix e.g. 'blocks.3.' (error messages / cache names)."""
        eps = cfg.layer_norm_eps
        return cls(
            norm1=LayerNorm.from_state_dict(state, "norm1", eps, device, precision, cache_dir, prefix),
            attn=VisionAttention.from_state_dict(
                substate(state, "attn"), cfg, device, precision, max_patches, cache_dir, prefix + "attn."
            ),
            norm2=LayerNorm.from_state_dict(state, "norm2", eps, device, precision, cache_dir, prefix),
            mlp=VisionMLP.from_state_dict(substate(state, "mlp"), cfg, device, precision, cache_dir, prefix + "mlp."),
            precision=precision,
        )

    def load_device_weights(self) -> None:
        for m in (self.norm1, self.attn, self.norm2, self.mlp):
            m.load_device_weights()

    def forward(self, x, cos, sin, inputs, free_input: bool = False) -> ttnn.Tensor:
        dram = ttnn.DRAM_MEMORY_CONFIG
        h = self.norm1(x, out_dtype=self.precision.attn_input_dtype)
        a = self.attn(h, cos, sin, inputs)
        ttnn.deallocate(h)
        x1 = ttnn.add(x, a, memory_config=dram)
        ttnn.deallocate(a)
        if free_input:
            ttnn.deallocate(x)
        h = self.norm2(x1)
        m = self.mlp(h)
        ttnn.deallocate(h)
        out = ttnn.add(x1, m, memory_config=dram)
        ttnn.deallocate(m)
        ttnn.deallocate(x1)
        return out
