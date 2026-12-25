# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Token embedding (HF `embed_tokens`).

Contract
  input : token ids, ttnn uint32 [B, S_pad], ROW_MAJOR, on device (S_pad a multiple of 32).
  output: [1, 1, B*S_pad, hidden], TILE, `out_dtype` (default bfloat16). Rows are batch-major
          (row b*S_pad + t is token t of sequence b), the packed layout every text module uses.
The table is stored bfloat16 (ttnn.embedding requires bfloat16 weights); HF keeps it fp32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.weights import cache_name


@dataclass
class EmbeddingConfig:
    weight: LazyWeight
    vocab_size: int
    hidden_size: int


class Embedding(LightweightModule):
    def __init__(self, config: EmbeddingConfig):
        super().__init__()
        self.config = config
        self.weight = None

    @classmethod
    def from_weight(cls, weight: torch.Tensor, device, cache_dir=None) -> "Embedding":
        vocab, hidden = weight.shape
        lazy = LazyWeight(
            source=weight.reshape(1, 1, vocab, hidden),
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_dir_weight_name=cache_name(cache_dir, "embed_tokens.weight"),
        )
        return cls(EmbeddingConfig(weight=lazy, vocab_size=vocab, hidden_size=hidden))

    def load_device_weights(self) -> None:
        if self.weight is None:
            self.weight = self.config.weight.get_device_weight()

    def forward(
        self,
        input_ids: ttnn.Tensor,
        out_dtype: ttnn.DataType = ttnn.bfloat16,
        memory_config=None,
        layout=ttnn.TILE_LAYOUT,
    ) -> ttnn.Tensor:
        """memory_config: where the gathered rows go (the decoder's L1 residual stream when it fits)."""
        self.load_device_weights()
        B, S = input_ids.shape[0], input_ids.shape[1]
        mc = memory_config if memory_config is not None and out_dtype == ttnn.bfloat16 else ttnn.DRAM_MEMORY_CONFIG
        x = ttnn.embedding(input_ids, self.weight, layout=layout, memory_config=mc)
        x = ttnn.reshape(x, (1, 1, B * S, self.config.hidden_size))
        if out_dtype != x.dtype:
            x16 = x
            x = ttnn.typecast(x16, out_dtype)
            ttnn.deallocate(x16)
        return x
