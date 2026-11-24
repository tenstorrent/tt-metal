# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import (
    TILE,
    as_weight,
    matmul_compute_config,
)
from models.experimental.alpamayo2_edge.tt.text.attention import TtKVCache
from models.experimental.alpamayo2_edge.tt.text.decoder import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG, PREFILL_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm


def logits_row(logits: ttnn.Tensor, row: int) -> torch.Tensor:
    """Row ``row`` of the prompt, or 0 for a decoded token, of logits ``[1, 1, TILE, vocab]``, as float32 on host."""
    return ttnn.to_torch(logits).reshape(TILE, -1)[row % TILE].float()


class TtLanguageModel(LightweightModule):
    """Decoder layers, final RMSNorm and ``lm_head`` over a per-layer KV cache of ``max_cache_len`` tokens.

    Prefill takes the prompt's input embeddings, so the caller merges image tokens in first, and
    returns the logits of one prompt row. Decode takes one token and returns its logits.
    """

    def __init__(self, device, config, state_dict, lm_head_state_dict, max_cache_len: int):
        super().__init__()
        self.device = device
        self.layers = [
            TtTextDecoderLayer(device, config, state_dict, f"layers.{i}.") for i in range(config.num_hidden_layers)
        ]
        self.norm = TtTextRMSNorm(device, state_dict, "norm.", config.rms_norm_eps)
        self.lm_head = as_weight(lm_head_state_dict["weight"].T.contiguous(), device)
        self.caches = [TtKVCache(device, config, max_cache_len) for _ in range(config.num_hidden_layers)]
        self.compute_config = matmul_compute_config(device)
        # Converted on the host first: ``as_tensor`` straight to the device stalls on a row-major table this large.
        self.embed_tokens = ttnn.to_device(
            ttnn.from_torch(state_dict["embed_tokens.weight"], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def embed(self, token_ids):
        """``token_ids`` uint32 ``[1, TILE]`` -> ``[1, 1, TILE, hidden]`` decode input."""
        x = ttnn.embedding(token_ids, self.embed_tokens, layout=ttnn.TILE_LAYOUT, memory_config=DECODE_MEMORY_CONFIG)
        return ttnn.reshape(x, (1, 1, TILE, x.shape[-1]))

    def prompt_embeddings(self, token_ids, image_tokens: list, source_rows):
        """Prefill input ``[1, 1, rows, hidden]``: every row's token embedding or image token.

        ``token_ids`` and ``source_rows`` are uint32 ``[1, rows]``. The token embeddings and the
        ``image_tokens`` tensors, stacked along rows in that order, form one table, and
        ``source_rows`` picks each prompt row from it; a gather copies the image tokens exactly.
        Does not consume ``image_tokens``.
        """
        text = ttnn.embedding(
            token_ids, self.embed_tokens, layout=ttnn.TILE_LAYOUT, memory_config=PREFILL_MEMORY_CONFIG
        )
        text = ttnn.reshape(text, (1, 1, text.shape[-2], text.shape[-1]))
        stacked = ttnn.concat([text, *image_tokens], dim=2, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(text)
        # The gather reads its table row-major.
        table = ttnn.to_layout(stacked, ttnn.ROW_MAJOR_LAYOUT, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(stacked)
        table = ttnn.reshape(table, (table.shape[-2], table.shape[-1]))
        x = ttnn.embedding(source_rows, table, layout=ttnn.TILE_LAYOUT, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(table)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def _logits(self, x, memory_config):
        normed = self.norm(x, memory_config)
        logits = ttnn.linear(
            normed, self.lm_head, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self.compute_config
        )
        ttnn.deallocate(normed)
        return logits

    def prefill(self, x, cos, sin, row: int):
        """``x`` ``[1, 1, rows, hidden]`` -> logits ``[1, 1, TILE, vocab]`` of the tile row holding ``row``."""
        for layer, cache in zip(self.layers, self.caches):
            out = layer.forward_prefill(x, cos, sin, cache)
            ttnn.deallocate(x)
            x = out
        start = row // TILE * TILE
        last = ttnn.slice(x, (0, 0, start, 0), (1, 1, start + TILE, x.shape[-1]), memory_config=DECODE_MEMORY_CONFIG)
        ttnn.deallocate(x)
        logits = self._logits(last, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(last)
        return logits

    def decode(self, x, cos, sin, cache_index):
        """``x`` ``[1, 1, TILE, hidden]`` holds the token in row 0 -> logits ``[1, 1, TILE, vocab]``."""
        for layer, cache in zip(self.layers, self.caches):
            out = layer.forward_decode(x, cos, sin, cache_index, cache)
            ttnn.deallocate(x)
            x = out
        logits = self._logits(x, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(x)
        return logits
