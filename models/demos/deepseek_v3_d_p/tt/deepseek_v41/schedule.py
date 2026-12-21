# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SC1 Flash serving bounds and logical address table, independent of TT hardware."""

from dataclasses import dataclass

from models.demos.common.prefill.prefill_chunk import validate_chunks

CHUNK = 5120
PAIR_LAYERS = (2, 8, 14)
KV_HEAD = 20
INDEX_ALIASES = (24, 28, 32, 36)
ENGRAM_LAYERS = (1, 14)


@dataclass(frozen=True)
class RecordSet:
    name: str
    layers: tuple[int, ...]
    ratio: int
    row_bytes: int
    snapshot: bool = False
    aliases: tuple[int, ...] = ()

    @property
    def page_bytes(self):
        return 32 // self.ratio * self.row_bytes

    def pages(self, max_seq_len):
        # One entire 32-token record per DRAM page. Snapshots replicate.
        return 4 if self.snapshot else max_seq_len // 1024

    def locate(self, slot, layer, position, max_seq_len):
        if position % 32 or not 0 <= position < (128 if self.snapshot else max_seq_len):
            raise ValueError("Expected the beginning of an allocated record")
        if layer in self.aliases:
            layer = self.layers[0]
        slab = slot * len(self.layers) + self.layers.index(layer)
        if self.snapshot:
            return None, slab * 4 + position // 32
        # Chips store the same 160-token stripes used by the model, even
        # when an actual request starts in the middle of a stripe.
        return position // 160 % 32, slab * self.pages(max_seq_len) + position // CHUNK * 5 + position % 160 // 32


RECORDS = (
    RecordSet("0_window_kv", tuple(range(40)), 1, 1024, snapshot=True),
    RecordSet("1_compress_kv_r2", PAIR_LAYERS, 2, 1024),
    RecordSet("2_index_k_r2", PAIR_LAYERS, 2, 192),
    RecordSet("3_compress_kv_r1", (KV_HEAD,), 1, 1024),
    RecordSet("4_index_k_r1", (KV_HEAD,), 1, 192, aliases=INDEX_ALIASES),
)


class SlotState:
    """Host admission for a serial stream. Commit only after device completion."""

    def __init__(self, slots, max_seq_len):
        if slots < 1 or max_seq_len < CHUNK or max_seq_len % CHUNK:
            raise ValueError("Expected whole 5120-token chunks of storage for each slot")
        self.max_seq_len = max_seq_len
        self.ends = [0] * slots
        self.retained = [0] * slots
        self.oldest = [0] * slots

    def validate(self, chunk):
        validate_chunks(
            [chunk], chunk_size=CHUNK, forward_chunks=1, num_users=len(self.ends), max_seq_len=self.max_seq_len
        )
        start, slot = chunk.actual_start, chunk.slot_id
        if start and not self.oldest[slot] <= start <= self.retained[slot]:
            raise ValueError("Missing window history for this slot. Rebuild the prefix from zero.")

    def commit(self, chunk):
        slot = chunk.slot_id
        end = chunk.actual_end // 64 * 64
        self.ends[slot] = end
        self.retained[slot] = chunk.actual_end // 32 * 32
        self.oldest[slot] = max(self.oldest[slot] if chunk.actual_start else 0, end - CHUNK)
