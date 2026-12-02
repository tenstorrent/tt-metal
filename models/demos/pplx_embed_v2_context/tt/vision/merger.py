# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Patch merger (HF `Qwen3_5VisionPatchMerger`, use_postshuffle_norm=False):

  x = norm(x)                                LayerNorm over 768, eps 1e-6
  x = x.view(-1, 4 * 768)                    every 4 consecutive patches (one 2x2 merge block)
  out = linear_fc2(gelu_erf(linear_fc1(x)))  3072 -> 3072 -> 1024, nn.GELU() (erf form)

Contract
  input : x [1, 1, N, 768] TILE float32 (last block output, packed VisionInputs layout; N multiple of 32).
  output: [1, 1, N / 4, 1024] TILE float32. Merged row r is patches 4r..4r+3; image i's merged rows
          start at offset_i / 4 (see tt/vision/inputs.py). The view is a device reshape.
"""

from __future__ import annotations

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig, VisionPrecisionConfig
from models.demos.pplx_embed_v2_context.tt.vision.layer_norm import LayerNorm
from models.demos.pplx_embed_v2_context.tt.vision.linear import Linear


class PatchMerger(LightweightModule):
    def __init__(self, norm: LayerNorm, fc1: Linear, fc2: Linear, merged_dim: int, precision: VisionPrecisionConfig):
        super().__init__()
        self.norm, self.fc1, self.fc2 = norm, fc1, fc2
        self.merged_dim = merged_dim
        self.precision = precision

    @classmethod
    def from_state_dict(
        cls, state: dict[str, torch.Tensor], cfg: VisionConfig, device, precision: VisionPrecisionConfig, cache_dir=None
    ) -> "PatchMerger":
        """state: the `merger.` substate (norm / linear_fc1 / linear_fc2)."""
        p = "merger."
        return cls(
            norm=LayerNorm.from_state_dict(state, "norm", cfg.layer_norm_eps, device, precision, cache_dir, p),
            fc1=Linear.from_state_dict(state, "linear_fc1", device, precision, cache_dir, p),
            fc2=Linear.from_state_dict(state, "linear_fc2", device, precision, cache_dir, p),
            merged_dim=cfg.merged_dim,
            precision=precision,
        )

    def load_device_weights(self) -> None:
        for m in (self.norm, self.fc1, self.fc2):
            m.load_device_weights()

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        p = self.precision
        n = x.shape[-2]
        h = self.norm(x)  # bf16 [1, 1, N, 768]
        # [N, 768] -> [N / 4, 3072] changes the tile grid, so ttnn.reshape materializes a new tensor
        hm = ttnn.reshape(h, (1, 1, n // 4, self.merged_dim))
        ttnn.deallocate(h)
        a = self.fc1(hm)  # fp32
        ttnn.deallocate(hm)
        g = ttnn.gelu(a, fast_and_approximate_mode=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        g16 = ttnn.typecast(g, p.activation_dtype)
        ttnn.deallocate(g)
        out = self.fc2(g16, out_dtype=p.residual_dtype)
        ttnn.deallocate(g16)
        return out
