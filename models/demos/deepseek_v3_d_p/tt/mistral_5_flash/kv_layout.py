# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash state on a 4×4 stage. A token or GDP head has one physical owner."""

from __future__ import annotations

from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaContractGeometry
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, MlaKvCacheGeometry

CHUNK = 2560
RECORD = 32
KV_PAD_ALIGNMENT = 128  # The migration window spans up to four KV records.
CONV_HISTORY = 3
BFP8_TILE_BYTES = 1088
KV_PITCH = 704  # 656 physical bytes rounded to the Blackhole DRAM page, checked at allocation.
KINDS = ("kvpe", "index", "kda_recurrent", "kda_convolution")
SNAPSHOT = KINDS[2:]
CONFIGS = ("00", "01", "02", "03")


def is_dsa(cfg: dict, layer: int) -> bool:
    return cfg["layer_types"][layer] != "linear_attention"


class KvLayout:
    """Single-owner cache layout for the stage's global layer IDs."""

    sp = tp = 4
    banks = 8
    chunk = CHUNK
    cache_format = MlaKvCacheFormat.SCALED_FP8
    pad_alignment = KV_PAD_ALIGNMENT
    # The scaled-FP8 writer uses the latent field for separate V and K. Leave its RoPE tail zero.
    qk_rope_head_dim = 64
    blk = chunk // sp
    per_chip = blk // tp
    geo = KdaContractGeometry(
        num_heads=40,
        head_dim=128,
        value_dim=64,
        updates_per_token=3,
        head_major_history=True,
        conv_history=CONV_HISTORY,
        sequence_parallel_size=sp,
        tensor_parallel_size=tp,
        sequence_parallel_axis=0,
    )

    def __init__(self, cfg: dict, layers, max_seq: int, slots: int):
        if slots <= 0 or not 0 < max_seq <= 1048576 or max_seq % RECORD:
            raise ValueError("Invalid logical cache extent")
        self.layers = list(layers)
        self.max_seq, self.slots = max_seq, slots
        self.kv_lora_rank = cfg["v_head_dim"] + cfg["head_dim"]
        self.index_head_dim = cfg["index_head_dim"]
        self.geometry = MlaKvCacheGeometry.from_config(self)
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
