# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage-local Flash layer numbers and validation before state mutation."""

from dataclasses import dataclass, replace

from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, validate_chunks

from .kv_layout import CHUNK, KvLayout
from .model_config import FlashConfig

DEPTH = 1048576
LAYERS_PER_STAGE = FlashConfig.NUM_LAYERS // 2


@dataclass(frozen=True)
class FlashStage:
    layout: KvLayout
    forward_chunks: int

    @classmethod
    def build(cls, config, rank, *, forward_chunks, users):
        if rank not in (0, 1) or forward_chunks not in (1, 4):
            raise ValueError("Expected rank 0 or 1 and F1/F4")
        if not 1 <= users <= FlashConfig.MAX_USERS:
            raise ValueError(f"Flash supports 1 to {FlashConfig.MAX_USERS} user slots")
        if config["num_hidden_layers"] != FlashConfig.NUM_LAYERS or config["max_position_embeddings"] != DEPTH:
            raise ValueError("Unsupported Flash model")
        start = rank * LAYERS_PER_STAGE
        layers = range(start, start + LAYERS_PER_STAGE)
        layout = KvLayout(config, layers, DEPTH, users)
        if layout.dsa != [i for i in FlashConfig.DSA_LAYERS if i in layers]:
            raise ValueError("Unexpected hybrid layer allocation")
        return cls(layout, forward_chunks)

    def token_slots(self):
        return self.layout.slots + int(self.forward_chunks == 4)

    def for_width(self, count):
        """An F4 allocation can also run a single-chunk plan on the same slots."""
        if count == 1 and self.forward_chunks == 4:
            return replace(self, forward_chunks=1)
        if count != self.forward_chunks:
            raise ValueError("Unsupported forward width for this allocation")
        return self

    def validate_forward(self, chunks, *, prefix_lengths):
        """Return next offsets without changing the caller's ownership map.

        The caller supplies only slots owned by the submitting sessions.
        Commit these offsets after device completion, never at validation time.
        """
        validate_chunks(
            chunks,
            chunk_size=CHUNK,
            forward_chunks=self.forward_chunks,
            num_users=self.layout.slots,
            max_seq_len=self.layout.padded_extent,
        )
        updated = dict(prefix_lengths)
        for chunk in chunks:
            if chunk.is_empty:
                if chunk != EMPTY_CHUNK:
                    raise ValueError("Noncanonical inactive lane")
                continue
            if chunk.actual_end > DEPTH or updated.get(chunk.slot_id) != chunk.actual_start:
                raise ValueError("Unowned slot, invalid prefix or logical overflow")
            updated[chunk.slot_id] = chunk.actual_end
        return updated
