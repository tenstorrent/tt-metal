# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence

import ttml
import ttnn
from ttml.common.utils import validate_positive_int
from ttml.distributed.pipeline import StagePartition
from ttml.modules import ModuleDict

from .. import WeightTyingType
from . import LlamaConfig, _LlamaBase


class LlamaStage(_LlamaBase):
    """Pipeline-parallel stage view of :class:`Llama`.

    Instantiates only this rank's block range(s), plus ``tok_emb`` on the first virtual stage
    and ``ln_fc`` + ``fc`` on the last. Parameter names match :class:`Llama`
    (``Llama/tok_emb/...``, ``Llama/blocks/{global_idx}/...``, ``Llama/ln_fc/...``, ``Llama/fc/...``)
    so multi-mesh checkpoints share one key space with single-stage ``Llama``.

    Use the same ``init_seed`` on every rank to reproduce weights across pipeline
    layouts. By default each stage draws one seed from ttml.init, so independently
    launched ranks can instead call ttml.manual_seed with the same seed before
    construction. The ordinary Llama constructor keeps its original RNG order.
    """

    @classmethod
    def from_partition(
        cls,
        config: LlamaConfig,
        *,
        stage_idx: int,
        num_stages: int,
        num_chunks: int = 1,
        blocks_per_chunk: Sequence[int] | None = None,
        init_seed: int | None = None,
    ) -> LlamaStage:
        partition = StagePartition.for_rank(
            config.num_hidden_layers,
            stage_idx=stage_idx,
            num_stages=num_stages,
            num_chunks=num_chunks,
            blocks_per_chunk=blocks_per_chunk,
        )
        return cls(config, partition, init_seed=init_seed)

    def __init__(
        self,
        config: LlamaConfig,
        layer_ranges: StagePartition | Sequence[tuple[int, int]],
        *,
        has_embedding: bool | None = None,
        has_lm_head: bool | None = None,
        init_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.create_name("Llama")
        self.partition = StagePartition.resolve(
            config.num_hidden_layers, layer_ranges, has_embedding=has_embedding, has_lm_head=has_lm_head
        )
        self.layer_ranges = self.partition.layer_ranges
        self.has_embedding = self.partition.has_embedding
        self.has_lm_head = self.partition.has_lm_head

        if config.weight_tying == WeightTyingType.Enabled and self.has_embedding != self.has_lm_head:
            raise ValueError(
                "LlamaStage: weight tying requires embedding and LM head to be on the same stage "
                f"(got has_embedding={self.has_embedding}, has_lm_head={self.has_lm_head}). "
                "Set weight_tying=WeightTyingType.Disabled for multi-stage pipelines."
            )

        self._init_tp_state(config)
        # Key each RNG stream by its global position, independent of the split.
        seed = ttml.init._next_seed() if init_seed is None else init_seed
        if self.has_embedding:
            with ttml.init._init_stream(seed, 0):
                self.tok_emb, self._slice_sequence = self._build_embedding()

        self.blocks = ModuleDict()
        if any(start < end for start, end in self.layer_ranges):
            make_block = self._block_factory()
            for start, end in self.layer_ranges:
                for idx in range(start, end):
                    with ttml.init._init_stream(seed, idx + 1):
                        self.blocks[str(idx)] = make_block()

        if self.has_lm_head:
            with ttml.init._init_stream(seed, config.num_hidden_layers + 1):
                self.ln_fc = self._build_ln_fc()
                self.fc = self._build_lm_head()

        if config.weight_tying == WeightTyingType.Enabled and self.has_embedding:
            self.tok_emb.weight = self.fc.weight

    def activation_spec(self, micro_batch_size: int, seq_len: int) -> ttnn.TensorSpec:
        """Hidden states and their gradients share this spec at every pipeline boundary."""
        micro_batch_size = validate_positive_int(micro_batch_size, what="micro_batch_size")
        seq_len = validate_positive_int(seq_len, what="seq_len")
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(f"seq_len={seq_len} exceeds max_position_embeddings={self.config.max_position_embeddings}")
        return ttnn.TensorSpec(
            shape=ttnn.Shape((micro_batch_size, 1, seq_len, self.config.hidden_size)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            buffer_type=ttnn.BufferType.DRAM,
        )

    @property
    def num_chunks(self) -> int:
        return len(self.layer_ranges)

    def is_first_chunk(self, chunk_idx: int = 0) -> bool:
        return self.partition.is_first_chunk(chunk_idx)

    def is_last_chunk(self, chunk_idx: int = 0) -> bool:
        return self.partition.is_last_chunk(chunk_idx)

    def forward(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        *,
        chunk_idx: int = 0,
        kv_cache: ttml.models.KvCache | None = None,
        new_tokens: int | None = None,
        unpadded_token_positions: ttml.autograd.Tensor | None = None,
    ) -> ttml.autograd.Tensor:
        """Run one virtual chunk of this stage.

        When ``is_first_chunk(chunk_idx)`` is True, ``input`` is token IDs ``[B, 1, 1, S]``;
        otherwise ``input`` is the hidden-state activation from the previous virtual stage.
        Returns logits when ``is_last_chunk(chunk_idx)`` is True, or hidden-state activations otherwise.
        """
        if not (0 <= chunk_idx < self.num_chunks):
            raise IndexError(f"LlamaStage: chunk_idx={chunk_idx} out of range for num_chunks={self.num_chunks}")

        if kv_cache is not None or new_tokens is not None:
            raise NotImplementedError("LlamaStage does not support KV-cache inference")
        out = self._embed_tokens(input) if self.is_first_chunk(chunk_idx) else input
        start, end = self.layer_ranges[chunk_idx]
        blocks = (self.blocks[str(i)] for i in range(start, end))
        out = self._run_blocks(blocks, out, mask, unpadded_token_positions)
        return self._apply_head(out) if self.is_last_chunk(chunk_idx) else out
