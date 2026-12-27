# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash state on a 4×4 stage. A token or GDP head has one physical owner."""

from __future__ import annotations

import torch

CHUNK = 2560
RECORD = 32
KV_PAD_ALIGNMENT = 128  # The migration window spans up to four KV records.
CONV_HISTORY = 3
CONV_PAGE = 64
TILE = 32
BFP8_TILE_BYTES = 1088
KV_PITCH = 704  # 656 physical bytes rounded to the Blackhole DRAM page, checked at allocation.
KINDS = ("kvpe", "index", "kda_recurrent", "kda_convolution")
SNAPSHOT = KINDS[2:]
CONFIGS = ("00", "01", "02", "03")


class GdpGeometry:
    """Head and channel bookkeeping of one TP column (checkpoint indices of what the chip holds, in chip order)."""

    nh_all, nh = 40, 10  # total and per TP column
    dk, dv = 128, 64
    updates_per_token = 3
    records_per_head = 11  # Q, three K and three V vectors in 64-channel pages

    @property
    def history_page_order(self):
        # Convolution groups by projection. The stored history groups by head.
        widths = [self.dk // CONV_PAGE] * (1 + self.updates_per_token) + [self.dv // CONV_PAGE] * self.updates_per_token
        return [
            head * self.records_per_head + sum(widths[:branch]) + page
            for branch, width in enumerate(widths)
            for head in range(self.stored_recurrent_shape[1])
            for page in range(width)
        ]

    # K3.1 KdaStates and the common KDA table writer depend on this geometry.
    # A rectangular carry has two V bands per head. The uneven SP split leaves
    # one inactive lane on each of the last two rows.
    head_dim = 128
    sequence_parallel_size = 4
    sequence_parallel_axis = 0
    tensor_parallel_size = 4
    conv_history = CONV_HISTORY
    stored_recurrent_shape = (1, 3, 128, 64)
    stored_convolution_shape = (1, 33, 192)
    recurrent_shards_per_layer = 6
    convolution_shards_per_layer = 33
    recurrent_segments_per_layer = 80
    convolution_segments_per_layer = 440
    recurrent_segment_bytes = 128 * 32 * 4
    convolution_segment_bytes = CONV_HISTORY * CONV_PAGE * 2
    _starts = (0, 3, 6, 8, 10)

    def head_owner(self, head):
        if not 0 <= head < self.nh_all:
            raise ValueError("Invalid GDP head")
        col, local = divmod(head, self.nh)
        row = next(i for i, end in enumerate(self._starts[1:]) if local < end)
        return row, col, local - self._starts[row]

    def local_segments(self, kind, sp_row, tp_col):
        """Map only live head lanes to their global band or history IDs."""
        width = {"kda_recurrent": self.dv // TILE, "kda_convolution": self.records_per_head}[kind]
        first, last = self._starts[sp_row : sp_row + 2]
        start = (tp_col * self.nh + first) * width
        return [(start + i, i) for i in range((last - first) * width)]


def is_dsa(cfg: dict, layer: int) -> bool:
    return cfg["layer_types"][layer] != "linear_attention"


class KvLayout:
    """Single-owner cache layout for the stage's global layer IDs."""

    sp = tp = 4
    banks = 8
    chunk = CHUNK
    blk = chunk // sp
    per_chip = blk // tp
    geo = GdpGeometry()

    def __init__(self, cfg: dict, layers, max_seq: int, slots: int):
        if slots <= 0 or not 0 < max_seq <= 1048576 or max_seq % RECORD:
            raise ValueError("Invalid logical cache extent")
        self.layers = list(layers)
        self.max_seq, self.slots = max_seq, slots
        alignment = self.chunk * self.banks
        self.padded_extent = ((max_seq + alignment - 1) // alignment) * alignment
        self.rows = self.padded_extent // (self.sp * self.tp)
        self.dsa = [i for i in self.layers if is_dsa(cfg, i)]
        self.gdp = [i for i in self.layers if not is_dsa(cfg, i)]

    def record_bytes(self, cid):
        return (
            RECORD * KV_PITCH,
            4 * BFP8_TILE_BYTES,
            self.geo.recurrent_segment_bytes,
            self.geo.convolution_segment_bytes,
        )[cid]

    def slab_bank_bytes(self, cid, layer_count, *, token_slots=None):
        """Max DRAM bytes per bank for one stage including padding and any private F4 scratch."""
        allocated = self.slots if token_slots is None else token_slots
        if allocated not in (self.slots, self.slots + 1) or layer_count <= 0:
            raise ValueError("Invalid Flash allocation")
        if cid < 2:
            pages = allocated * layer_count * (self.rows // RECORD)
        else:
            shards = (self.geo.recurrent_shards_per_layer, self.geo.convolution_shards_per_layer)[cid - 2]
            pages = self.slots * layer_count * shards
        return ((pages + self.banks - 1) // self.banks) * self.record_bytes(cid)

    def tokens(self, cid):
        if cid < 2:
            return RECORD
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import kda_chunk_n_tokens

        return kda_chunk_n_tokens(self.geo, KINDS[cid])

    def segments(self, cid):
        return (
            self.max_seq // RECORD,
            self.max_seq // RECORD,
            self.geo.recurrent_segments_per_layer,
            self.geo.convolution_segments_per_layer,
        )[cid]

    def extent(self, cid):
        return self.segments(cid) * self.tokens(cid)

    def config_layers(self, cid):
        return self.gdp if KINDS[cid] in SNAPSHOT else self.dsa

    def kv_record(self, slot: int, pos: int) -> tuple[int, int, int, int]:
        """SP row, TP column, bank and record within the bank."""
        if not 0 <= slot < self.slots or not 0 <= pos < self.max_seq or pos % RECORD:
            raise ValueError("Invalid KV record")
        chunk, offset = divmod(pos, self.chunk)
        row, offset = divmod(offset, self.blk)
        col, offset = divmod(offset, self.per_chip)
        record = (slot * self.rows + chunk * self.per_chip + offset) // RECORD
        return row, col, record % self.banks, record // self.banks

    def head_owner(self, head):
        return self.geo.head_owner(head)


def conv_from_records(recs: torch.Tensor) -> torch.Tensor:
    """Unpack head-major pages in Q/K/V order into the checkpoint's [channels, history] layout."""
    parts = recs.reshape(40, 11, CONV_HISTORY, CONV_PAGE).split((2, 6, 3), dim=1)
    return torch.cat([part.transpose(2, 3).reshape(-1, CONV_HISTORY) for part in parts])


def decode_gdp_state(geo: GdpGeometry, read) -> torch.Tensor:
    """Decode KDA V bands back into the CPU reference's [head,V,K] orientation."""
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import recurrent_segment_to_torch

    bands = [recurrent_segment_to_torch(read(i), geo) for i in range(geo.recurrent_segments_per_layer)]
    return (
        torch.stack(bands)
        .reshape(geo.nh_all, geo.dv // TILE, geo.dk, TILE)
        .transpose(2, 3)
        .reshape(geo.nh_all, geo.dv, geo.dk)
    )


def decode_conv_state(geo: GdpGeometry, read) -> torch.Tensor:
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import convolution_segment_to_torch

    pages = [convolution_segment_to_torch(read(i), geo) for i in range(geo.convolution_segments_per_layer)]
    return conv_from_records(torch.stack(pages))
