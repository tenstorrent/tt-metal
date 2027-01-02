# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, TextConfig
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.model_config import TILE, Precision, matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.decode_linear import TtDecodeLinear
from models.experimental.alpamayo2_edge.tt.text.decoder_layer import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    LM_HEAD_CHUNKS,
    PREFILL_MEMORY_CONFIG,
    SDPA_DECODE_BF8_K_CHUNK,
    decode_norm_kwargs,
    decode_residual_memory_config,
    lm_head_matmul,
    logit_row_selector_matmul,
    prefill_chunk_rows,
    prefill_chunk_spans,
)
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm
from models.experimental.alpamayo2_edge.tt.text.rope import sharded_prefill_tables
from models.experimental.alpamayo2_edge.tt.weights import linear_weight


class TtLanguageModel(LightweightModule):
    """Decoder layers, final RMSNorm and ``lm_head`` over a per-layer KV cache of ``max_cache_len`` tokens:
    upstream's text model and its ``lm_head`` in one module.

    Both modes take input embeddings: ``embed`` looks up token ids, and the caller puts image
    tokens in a prompt's image rows. Both return the next token's logits as one row-major row.
    """

    def __init__(
        self, device, config: TextConfig, precision: Precision, state_dict, lm_head_state_dict, max_cache_len: int
    ):
        super().__init__()
        self.layers = [
            TtTextDecoderLayer(device, config, precision, state_dict, f"layers.{i}.") for i in range(config.layers)
        ]
        self.norm = TtTextRMSNorm(device, config, state_dict, "norm.")
        self.residual_memory_config = decode_residual_memory_config(device, config.hidden)
        self.decode_norm = decode_norm_kwargs(device, config.hidden)
        lm_head = linear_weight(lm_head_state_dict, "")
        vocab = lm_head.shape[1]
        chunk = vocab // LM_HEAD_CHUNKS
        assert (
            chunk * LM_HEAD_CHUNKS == vocab and chunk % TILE == 0
        ), f"{vocab} columns do not split into {LM_HEAD_CHUNKS}"
        # The vocabulary head keeps HiFi2 with fp32 accumulation; only its weights follow ``precision``.
        self.compute_config = matmul_compute_config(device)
        self.lm_head = [
            TtDecodeLinear(
                device,
                lm_head[:, i * chunk : (i + 1) * chunk].contiguous(),
                lm_head_matmul(precision.lm_head_weights),
                precision.lm_head_weights,
                self.compute_config,
            )
            for i in range(LM_HEAD_CHUNKS)
        ]
        assert precision.kv_cache != ttnn.bfloat8_b or max_cache_len % SDPA_DECODE_BF8_K_CHUNK == 0, (
            f"a {max_cache_len}-row bf8 cache does not split into the decode attention's "
            f"{SDPA_DECODE_BF8_K_CHUNK}-row key chunks"
        )
        self.caches = [TtLayerKVCache(device, config, max_cache_len, precision.kv_cache) for _ in range(config.layers)]
        self.chunk_rows = prefill_chunk_rows(precision.prefill)
        # Converted on the host first: ``as_tensor`` straight to the device stalls on a row-major table this large.
        self.embed_tokens = ttnn.to_device(
            ttnn.from_torch(state_dict["embed_tokens.weight"], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @classmethod
    def from_checkpoint(
        cls, device, cfg: Alpamayo2EdgeConfig, precision: Precision, max_cache_len: int
    ) -> "TtLanguageModel":
        """The language model on ``cfg.model_dir``'s weights, down to ``cfg.text.layers`` layers."""
        return cls(
            device,
            cfg.text,
            precision,
            load_weights(cfg.model_dir, "vlm.model.language_model.", num_layers=cfg.text.layers),
            load_weights(cfg.model_dir, "vlm.lm_head."),
            max_cache_len,
        )

    def embed(self, token_ids, memory_config):
        """``token_ids`` uint32 ``[1, rows]`` -> embeddings ``[1, 1, rows, hidden]``."""
        x = ttnn.embedding(token_ids, self.embed_tokens, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def chunk_spans(self, rows: int) -> list[tuple[int, int]]:
        """``(first row, rows)`` of each prefill chunk of a ``rows``-row prompt."""
        return prefill_chunk_spans(rows, self.chunk_rows)

    def host_logit_row_selector(self, prompt_len: int, rows: int, logit_rows: int = 1) -> ttnn.Tensor:
        """Picks the prompt's last token and the ``logit_rows - 1`` rows after it out of a ``rows``-row prefill's
        last chunk, on host: ``[1, 1, TILE, last chunk rows]``, row ``j`` one-hot at prefill row
        ``prompt_len - 1 + j``. A prompt pads to a multiple of ``PREFILL_ROW_ALIGN`` rows, fewer than a prefill
        chunk, so the last token is in the last chunk unless rows after it push the padding into a new chunk
        (``selects_last_chunk``)."""
        assert self.selects_last_chunk(prompt_len, rows, logit_rows), (
            f"prefill rows {prompt_len - 1} to {prompt_len + logit_rows - 2} are not all in the last chunk of "
            f"{rows} rows"
        )
        start, chunk_rows = self.chunk_spans(rows)[-1]
        selector = torch.zeros(1, 1, TILE, chunk_rows)
        picked = torch.arange(logit_rows)
        selector[0, 0, picked, prompt_len - 1 + picked - start] = 1.0
        return ttnn.from_torch(selector, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    def selects_last_chunk(self, prompt_len: int, rows: int, logit_rows: int) -> bool:
        """Whether a ``rows``-row prefill's last chunk holds the prompt's last token and the
        ``logit_rows - 1`` rows after it, and a tile row holds their logits."""
        start, _ = self.chunk_spans(rows)[-1]
        return logit_rows <= TILE and start < prompt_len and prompt_len - 1 + logit_rows <= rows

    @property
    def vocab(self) -> int:
        return sum(chunk.n for chunk in self.lm_head)

    def _head_logits(self, x, logit_rows: int = 1) -> ttnn.Tensor:
        """The logits of the first ``logit_rows`` rows of ``x`` ``[1, 1, TILE, hidden]``, sharded as the decode
        residual, as ``[1, 1, logit_rows, vocab]`` row-major in DRAM: reading one row back moves a 32nd of the
        tile row. Consumes ``x``."""
        normed = self.norm(x, **self.decode_norm)
        ttnn.deallocate(x)
        sharded = ttnn.to_memory_config(normed, self.lm_head[0].input_memory_config)
        ttnn.deallocate(normed)
        rows = []
        for chunk in self.lm_head:
            logits = chunk(sharded)
            rows.append(
                ttnn.untilize_with_unpadding(
                    logits, output_tensor_end=(0, 0, logit_rows - 1, chunk.n - 1), memory_config=DECODE_MEMORY_CONFIG
                )
            )
            ttnn.deallocate(logits)
        ttnn.deallocate(sharded)
        row = ttnn.concat(rows, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for chunk_row in rows:
            ttnn.deallocate(chunk_row)
        return row

    def prefill(
        self, x, chunks: list[PrefillChunk], logit_row_selector: ttnn.Tensor, logit_rows: int = 1
    ) -> ttnn.Tensor:
        """Writes the prompt ``x`` ``[1, 1, rows, hidden]`` to the caches from index 0, chunk by chunk,
        each chunk through every layer before the next. Consumes ``x``.

        Returns the logits after the prompt's last token, ``[1, 1, 1, vocab]`` row-major in DRAM, as
        ``decode`` does; with ``logit_rows``, also after each of the rows that follow it,
        ``[1, 1, logit_rows, vocab]``. The ``host_logit_row_selector`` on device picks those rows from the
        last chunk, so the prompt length is data the prefill reads, not part of its ops.
        """
        hidden = x.shape[-1]
        for chunk in chunks:
            h = ttnn.slice(
                x, (0, 0, chunk.start, 0), (1, 1, chunk.start + chunk.rows, hidden), memory_config=PREFILL_MEMORY_CONFIG
            )
            sharded = sharded_prefill_tables(x.device(), chunk.cos, chunk.sin)
            tables = chunk if sharded is None else replace(chunk, cos=sharded[0], sin=sharded[1])
            for layer, cache in zip(self.layers, self.caches):
                h = layer.forward_prefill(h, tables, cache)
            for table in sharded or ():
                ttnn.deallocate(table)
            if chunk is not chunks[-1]:
                ttnn.deallocate(h)
        ttnn.deallocate(x)
        chunk_rows = h.shape[-2]
        grid = h.device().compute_with_storage_grid_size()
        last = ttnn.matmul(
            logit_row_selector,
            h,
            program_config=logit_row_selector_matmul(chunk_rows).program_config(
                logit_row_selector.shape[-2], hidden, ttnn.CoreGrid(x=grid.x, y=grid.y)
            ),
            memory_config=DECODE_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(h)
        last_sharded = ttnn.interleaved_to_sharded(last, self.residual_memory_config)
        ttnn.deallocate(last)
        return self._head_logits(last_sharded, logit_rows)

    def decode(self, x, cos, sin, trans_mat, cache_index) -> ttnn.Tensor:
        """Writes the token in row 0 of ``x`` ``[1, 1, DECODE_ROWS, hidden]``, L1 interleaved or sharded as
        ``residual_memory_config``, at ``cache_index``. Consumes ``x``.

        Returns the logits after the token, ``[1, 1, 1, vocab]`` row-major in DRAM.
        """
        if x.is_sharded():
            assert x.memory_config() == self.residual_memory_config, f"input sharded as {x.memory_config()}"
            residual = x
        else:
            residual = ttnn.interleaved_to_sharded(x, self.residual_memory_config)
            ttnn.deallocate(x)
        for layer, cache in zip(self.layers, self.caches):
            residual = layer.forward_decode(residual, cos, sin, trans_mat, cache_index, cache)
        return self._head_logits(residual)
