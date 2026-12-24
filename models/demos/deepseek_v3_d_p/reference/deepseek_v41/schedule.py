# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash layer schedule and slot admission."""

from models.demos.common.prefill.prefill_chunk import validate_chunks

CHUNK = 5120
PAIR_LAYERS = (2, 8, 14)
KV_HEAD = 20
INDEX_ALIASES = (24, 28, 32, 36)
ENGRAM_LAYERS = (1, 14)


class SlotState:
    """Host admission for a serial stream. Commit only after device completion."""

    def __init__(self, slots, max_seq_len):
        if slots < 1 or max_seq_len < CHUNK or max_seq_len % CHUNK:
            raise ValueError("Expected whole 5120-token chunks of storage for each slot")
        self.max_seq_len = max_seq_len
        self.ends = [0] * slots
        self.retained = [0] * slots
        self.oldest = [0] * slots

    @property
    def has_history(self):
        # A 32-token prefix survives even before the first 64-token commit.
        return any(self.retained) or any(self.ends)

    def validate(self, chunk):
        validate_chunks(
            [chunk], chunk_size=CHUNK, forward_chunks=1, num_users=len(self.ends), max_seq_len=self.max_seq_len
        )
        start, slot = chunk.actual_start, chunk.slot_id
        if start and not self.oldest[slot] <= start <= self.retained[slot]:
            raise ValueError("Missing window history for this slot. Rebuild the prefix from zero.")

    def invalidate(self, slot):
        """An interrupted in-place write can only be recovered by starting the slot at zero."""
        self.ends[slot] = self.retained[slot] = self.oldest[slot] = 0

    def commit(self, chunk):
        slot = chunk.slot_id
        end = chunk.actual_end // 64 * 64
        self.ends[slot] = end
        self.retained[slot] = chunk.actual_end // 32 * 32
        self.oldest[slot] = max(self.oldest[slot] if chunk.actual_start else 0, end - CHUNK)
