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
    prefill_chunk_starts,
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
        self.selection_compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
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

    @staticmethod
    def host_last_token(prompt_len: int, rows: int) -> ttnn.Tensor:
        """The selector of the prompt's last token in a ``rows``-row prefill, on host: ``[1, 1, TILE,
        last chunk rows]``, its row 0 one-hot at the token's row in the last chunk, which holds every
        row a prefill pads to the SDPA chunk."""
        start = prefill_chunk_starts(rows)[-1]
        assert start < prompt_len <= rows, f"a {prompt_len}-token prompt does not end in the last chunk of {rows} rows"
        selector = torch.zeros(1, 1, TILE, rows - start)
        selector[0, 0, 0, prompt_len - 1 - start] = 1.0
        return ttnn.from_torch(selector, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    def _next_token_logits(self, x) -> ttnn.Tensor:
        """The logits of row 0 of ``x`` ``[1, 1, TILE, hidden]`` in L1, ``[1, 1, 1, vocab]`` row-major in DRAM:
        reading one row back moves a 32nd of the tile row. Consumes ``x``."""
        normed = self.norm(x, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(x)
        logits = ttnn.linear(
            normed, self.lm_head, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=self.compute_config
        )
        ttnn.deallocate(normed)
        row = ttnn.untilize_with_unpadding(
            logits, output_tensor_end=(0, 0, 0, logits.shape[-1] - 1), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(logits)
        return row

    def prefill(self, x, chunks: list[PrefillChunk], last_token: ttnn.Tensor) -> ttnn.Tensor:
        """Writes the prompt ``x`` ``[1, 1, rows, hidden]`` to the caches from index 0, chunk by chunk,
        each chunk through every layer before the next. Consumes ``x``.

        Returns the logits after the prompt's last token, ``[1, 1, 1, vocab]`` row-major in DRAM. The
        ``host_last_token`` selector on device picks that token from the last chunk, so the prompt
        length is data the prefill reads, not part of its ops.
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
            if chunk is not chunks[-1]:
                ttnn.deallocate(h)
        ttnn.deallocate(x)
        # A copy, not arithmetic: at HiFi4 with fp32 accumulation the product with the one-hot row is exact.
        last = ttnn.matmul(
            last_token, h, memory_config=DECODE_MEMORY_CONFIG, compute_kernel_config=self.selection_compute_config
        )
        ttnn.deallocate(h)
        return self._next_token_logits(last)

    def decode(self, x, cos, sin, cache_index) -> ttnn.Tensor:
        """Writes the token in row 0 of ``x`` ``[1, 1, DECODE_ROWS, hidden]`` at ``cache_index``. Consumes ``x``.

        Returns the logits after the token, ``[1, 1, 1, vocab]`` row-major in DRAM.
        """
        for layer, cache in zip(self.layers, self.caches):
            out = layer.forward_decode(x, cos, sin, cache_index, cache)
            ttnn.deallocate(x)
            x = out
        return self._next_token_logits(x)
