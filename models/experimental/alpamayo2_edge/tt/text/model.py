# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import TILE, matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.decoder_layer import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    DECODE_ROWS,
    PREFILL_MEMORY_CONFIG,
)
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm
from models.experimental.alpamayo2_edge.tt.text.rope import PrefillChunk
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight


class TtLanguageModel(LightweightModule):
    """Decoder layers, final RMSNorm and ``lm_head`` over a per-layer KV cache of ``max_cache_len`` tokens:
    the reference's ``TextModel`` and ``LanguageModel`` in one module.

    Both modes take input embeddings: ``embed`` looks up token ids, and the caller puts image
    tokens in a prompt's image rows. Both return the next token's logits as one row-major row.
    """

    def __init__(self, device, config, state_dict, lm_head_state_dict, max_cache_len: int):
        super().__init__()
        self.device = device
        self.layers = [
            TtTextDecoderLayer(device, config, state_dict, f"layers.{i}.") for i in range(config.num_hidden_layers)
        ]
        self.norm = TtTextRMSNorm(device, config, state_dict, "norm.")
        self.lm_head = as_weight(linear_weight(lm_head_state_dict, ""), device)
        self.caches = [TtLayerKVCache(device, config, max_cache_len) for _ in range(config.num_hidden_layers)]
        self.compute_config = matmul_compute_config(device)
        # Converted on the host first: ``as_tensor`` straight to the device stalls on a row-major table this large.
        self.embed_tokens = ttnn.to_device(
            ttnn.from_torch(state_dict["embed_tokens.weight"], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @staticmethod
    def logits_to_torch(logits: ttnn.Tensor) -> torch.Tensor:
        """Logits ``[1, 1, 1, vocab]`` as float32 ``[vocab]`` on host."""
        return ttnn.to_torch(logits).reshape(-1).float()

    @staticmethod
    def host_token(token: int) -> ttnn.Tensor:
        """A decoded token as ``embed`` reads it, on host: repeated over the token's padded rows."""
        return ttnn.from_torch(torch.full((1, DECODE_ROWS), token, dtype=torch.int32), dtype=ttnn.uint32)

    def embed(self, token_ids, memory_config):
        """``token_ids`` uint32 ``[1, rows]`` -> embeddings ``[1, 1, rows, hidden]``."""
        x = ttnn.embedding(token_ids, self.embed_tokens, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def _logits(self, x, memory_config):
        normed = self.norm(x, memory_config)
        logits = ttnn.linear(
            normed, self.lm_head, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self.compute_config
        )
        ttnn.deallocate(normed)
        return logits

    def prefill(self, x, chunks: list[PrefillChunk], prompt_len: int) -> ttnn.Tensor:
        """Writes the prompt ``x`` ``[1, 1, rows, hidden]`` to the caches from index 0, chunk by chunk,
        each chunk through every layer before the next. Consumes ``x``.

        Returns the logits after the prompt's last token, ``[1, 1, 1, vocab]`` row-major in DRAM. Only
        the tile row holding that token goes through the final norm and ``lm_head``, on the decode's
        L1 layout since it is the decode's size.
        """
        hidden = x.shape[-1]
        for chunk in chunks:
            h = ttnn.slice(
                x, (0, 0, chunk.start, 0), (1, 1, chunk.start + chunk.rows, hidden), memory_config=PREFILL_MEMORY_CONFIG
            )
            for layer, cache in zip(self.layers, self.caches):
                out = layer.forward_prefill(h, chunk, cache)
                ttnn.deallocate(h)
                h = out
            if chunk.start <= prompt_len - 1 < chunk.start + chunk.rows:
                start = (prompt_len - 1 - chunk.start) // TILE * TILE
                last = ttnn.slice(h, (0, 0, start, 0), (1, 1, start + TILE, hidden), memory_config=DECODE_MEMORY_CONFIG)
            ttnn.deallocate(h)
        ttnn.deallocate(x)
        start = (prompt_len - 1) // TILE * TILE
        logits = self._logits(last, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(last)
        tile_row = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(logits)
        row = prompt_len - 1 - start
        out = ttnn.slice(
            tile_row, (0, 0, row, 0), (1, 1, row + 1, tile_row.shape[-1]), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(tile_row)
        return out

    def decode(self, x, cos, sin, cache_index) -> ttnn.Tensor:
        """Writes the token in row 0 of ``x`` ``[1, 1, DECODE_ROWS, hidden]`` at ``cache_index``. Consumes ``x``.

        Returns the logits after the token, ``[1, 1, 1, vocab]`` row-major in DRAM: only row 0 holds a
        token, and reading one row back moves a 32nd of the tile row.
        """
        for layer, cache in zip(self.layers, self.caches):
            out = layer.forward_decode(x, cos, sin, cache_index, cache)
            ttnn.deallocate(x)
            x = out
        logits = self._logits(x, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(x)
        row = ttnn.untilize_with_unpadding(
            logits, output_tensor_end=(0, 0, 0, logits.shape[-1] - 1), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(logits)
        return row
