# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, TextConfig
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.model_config import TILE, matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.decode_linear import TtDecodeLinear
from models.experimental.alpamayo2_edge.tt.text.decoder_layer import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    LM_HEAD_CHUNKS,
    LM_HEAD_MATMUL,
    PREFILL_MEMORY_CONFIG,
    decode_norm_kwargs,
    decode_residual_memory_config,
    prefill_chunk_spans,
)
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import PendingToken
from models.experimental.alpamayo2_edge.tt.weights import linear_weight


class TtLanguageModel(LightweightModule):
    """Decoder layers, final RMSNorm and ``lm_head`` over a per-layer KV cache of ``max_cache_len`` tokens:
    upstream's text model and its ``lm_head`` in one module.

    Both modes take input embeddings: ``embed`` looks up token ids, and the caller puts image
    tokens in a prompt's image rows. Both return the next token's logits as one row-major row and
    the token their sampler draws from them.
    """

    def __init__(self, device, config: TextConfig, state_dict, lm_head_state_dict, max_cache_len: int):
        super().__init__()
        self.layers = [TtTextDecoderLayer(device, config, state_dict, f"layers.{i}.") for i in range(config.layers)]
        self.norm = TtTextRMSNorm(device, config, state_dict, "norm.")
        self.residual_memory_config = decode_residual_memory_config(device, config.hidden)
        self.decode_norm = decode_norm_kwargs(device, config.hidden)
        lm_head = linear_weight(lm_head_state_dict, "")
        vocab = lm_head.shape[1]
        chunk = vocab // LM_HEAD_CHUNKS
        assert (
            chunk * LM_HEAD_CHUNKS == vocab and chunk % TILE == 0
        ), f"{vocab} columns do not split into {LM_HEAD_CHUNKS}"
        self.lm_head = [
            TtDecodeLinear(device, lm_head[:, i * chunk : (i + 1) * chunk].contiguous(), LM_HEAD_MATMUL)
            for i in range(LM_HEAD_CHUNKS)
        ]
        self.caches = [TtLayerKVCache(device, config, max_cache_len) for _ in range(config.layers)]
        self.compute_config = matmul_compute_config(device)
        # Converted on the host first: ``as_tensor`` straight to the device stalls on a row-major table this large.
        self.embed_tokens = ttnn.to_device(
            ttnn.from_torch(state_dict["embed_tokens.weight"], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @classmethod
    def from_checkpoint(cls, device, cfg: Alpamayo2EdgeConfig, max_cache_len: int) -> "TtLanguageModel":
        """The language model on ``cfg.model_dir``'s weights, down to ``cfg.text.layers`` layers."""
        return cls(
            device,
            cfg.text,
            load_weights(cfg.model_dir, "vlm.model.language_model.", num_layers=cfg.text.layers),
            load_weights(cfg.model_dir, "vlm.lm_head."),
            max_cache_len,
        )

    @staticmethod
    def logits_to_torch(logits: ttnn.Tensor) -> torch.Tensor:
        """Logits ``[1, 1, 1, vocab]`` as float32 ``[vocab]`` on host."""
        return ttnn.to_torch(logits).reshape(-1).float()

    def embed(self, token_ids, memory_config):
        """``token_ids`` uint32 ``[1, rows]`` -> embeddings ``[1, 1, rows, hidden]``."""
        x = ttnn.embedding(token_ids, self.embed_tokens, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    @staticmethod
    def step_to_host(
        outputs: tuple[ttnn.Tensor, ttnn.Tensor], read_logits: bool = False, wait: bool = True
    ) -> tuple[torch.Tensor | None, int | PendingToken]:
        """A prefill's or decode step's logits as ``logits_to_torch`` if ``read_logits``, and its drawn token,
        or without ``wait`` a ``PendingToken`` read of it that leaves the device running."""
        logits, token = outputs
        if not wait:
            assert not read_logits, "logits are read only when waiting for the step"
            return None, PendingToken(token)
        return (
            TtLanguageModel.logits_to_torch(logits) if read_logits else None,
            int(ttnn.to_torch(token).reshape(-1)[0]),
        )

    @staticmethod
    def host_last_token_selector(prompt_len: int, rows: int) -> ttnn.Tensor:
        """Picks the prompt's last token out of a ``rows``-row prefill's last chunk, on host: ``[1, 1, TILE,
        last chunk rows]``, row 0 one-hot at the token's row. A prompt pads to a multiple of
        ``PREFILL_ROW_ALIGN`` rows, fewer than a prefill chunk, so the last token is always in the last chunk."""
        start, chunk_rows = prefill_chunk_spans(rows)[-1]
        assert start < prompt_len <= rows, f"a {prompt_len}-token prompt does not end in the last chunk of {rows} rows"
        selector = torch.zeros(1, 1, TILE, chunk_rows)
        selector[0, 0, 0, prompt_len - 1 - start] = 1.0
        return ttnn.from_torch(selector, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    @property
    def vocab(self) -> int:
        return sum(chunk.n for chunk in self.lm_head)

    def _next_token_logits(self, x) -> ttnn.Tensor:
        """The logits of row 0 of ``x`` ``[1, 1, TILE, hidden]``, sharded as the decode residual, as
        ``[1, 1, 1, vocab]`` row-major in DRAM: reading one row back moves a 32nd of the tile row.
        Consumes ``x``."""
        normed = self.norm(x, **self.decode_norm)
        ttnn.deallocate(x)
        sharded = ttnn.to_memory_config(normed, self.lm_head[0].input_memory_config)
        ttnn.deallocate(normed)
        rows = []
        for chunk in self.lm_head:
            logits = chunk(sharded)
            interleaved = ttnn.sharded_to_interleaved(logits, DECODE_MEMORY_CONFIG)
            ttnn.deallocate(logits)
            rows.append(
                ttnn.untilize_with_unpadding(
                    interleaved, output_tensor_end=(0, 0, 0, chunk.n - 1), memory_config=DECODE_MEMORY_CONFIG
                )
            )
            ttnn.deallocate(interleaved)
        ttnn.deallocate(sharded)
        row = ttnn.concat(rows, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for chunk_row in rows:
            ttnn.deallocate(chunk_row)
        return row

    def prefill(
        self, x, chunks: list[PrefillChunk], last_token_selector: ttnn.Tensor, sampler: TtTokenSampler
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Writes the prompt ``x`` ``[1, 1, rows, hidden]`` to the caches from index 0, chunk by chunk,
        each chunk through every layer before the next. Consumes ``x``.

        Returns the logits after the prompt's last token, ``[1, 1, 1, vocab]`` row-major in DRAM, and the
        token ``sampler`` draws from them, as ``decode`` does. The ``host_last_token_selector`` on device
        picks that token from the last chunk, so the prompt length is data the prefill reads, not part of
        its ops.
        """
        hidden = x.shape[-1]
        for chunk in chunks:
            h = ttnn.slice(
                x, (0, 0, chunk.start, 0), (1, 1, chunk.start + chunk.rows, hidden), memory_config=PREFILL_MEMORY_CONFIG
            )
            for layer, cache in zip(self.layers, self.caches):
                h = layer.forward_prefill(h, chunk, cache)
            if chunk is not chunks[-1]:
                ttnn.deallocate(h)
        ttnn.deallocate(x)
        last = ttnn.matmul(
            last_token_selector, h, memory_config=DECODE_MEMORY_CONFIG, compute_kernel_config=self.compute_config
        )
        ttnn.deallocate(h)
        last_sharded = ttnn.interleaved_to_sharded(last, self.residual_memory_config)
        ttnn.deallocate(last)
        logits = self._next_token_logits(last_sharded)
        return logits, sampler(logits)

    def decode(self, x, cos, sin, cache_index, sampler: TtTokenSampler) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Writes the token in row 0 of ``x`` ``[1, 1, DECODE_ROWS, hidden]`` at ``cache_index``. Consumes ``x``.

        Returns the logits after the token, ``[1, 1, 1, vocab]`` row-major in DRAM, and the token
        ``sampler`` draws from them, which it also writes to its ``token``.
        """
        residual = ttnn.interleaved_to_sharded(x, self.residual_memory_config)
        ttnn.deallocate(x)
        for layer, cache in zip(self.layers, self.caches):
            residual = layer.forward_decode(residual, cos, sin, cache_index, cache)
        logits = self._next_token_logits(residual)
        return logits, sampler(logits)
