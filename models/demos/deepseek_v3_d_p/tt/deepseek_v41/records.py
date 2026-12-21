# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Physical DRAM record layout for an 8 by 4 Flash Galaxy."""

from dataclasses import dataclass

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK, INDEX_ALIASES, KV_HEAD, PAIR_LAYERS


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
