# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash state on a 4×4 stage. A token or GDP head has one physical owner."""

from __future__ import annotations

import torch

RECORD = 32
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

    def __init__(self, cfg: dict, tp: int):
        self.nh_all = cfg["linear_num_value_heads"]
        assert cfg["linear_num_key_heads"] == self.nh_all
        self.dk, self.dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        self.nhh, self.kernel = cfg["linear_num_householder"], cfg["linear_conv_kernel_dim"]
        assert self.kernel == CONV_HISTORY + 1, "qkv_causal_conv1d_silu is a 4-tap conv"
        self.tp = tp
        if (self.nh_all, self.dk, self.dv, self.nhh, tp) != (40, 128, 64, 3, 4):
            raise ValueError("Expected 40 Flash GDP heads of width 128 × 64 with three updates on TP4")
        self.nh = self.nh_all // tp  # heads per column
        self.q_all, self.k_all = self.nh_all * self.dk, self.nh_all * self.nhh * self.dk
        self.v_all = self.nh_all * self.nhh * self.dv
        self.qw, self.kw, self.vw = self.nh * self.dk, self.nh * self.nhh * self.dk, self.nh * self.nhh * self.dv
        self.conv_w = self.qw + self.kw + self.vw  # conv channels per chip
        self.gw = self.nh * self.dv  # gate / o_norm / wo input width per chip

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

    def channels(self, c: int) -> torch.Tensor:
        """Checkpoint q|k|v channel ids (0 .. 28160) of column c in chip order: q (head, d), k (j, head, d),
        v (j, head, dv)."""
        h = torch.arange(self.nh) + c * self.nh
        q = (h[:, None] * self.dk + torch.arange(self.dk)).flatten()
        j = torch.arange(self.nhh)
        k = ((h[None, :, None] * self.nhh + j[:, None, None]) * self.dk + torch.arange(self.dk)).flatten()
        v = ((h[None, :, None] * self.nhh + j[:, None, None]) * self.dv + torch.arange(self.dv)).flatten()
        return torch.cat([q, self.q_all + k, self.q_all + self.k_all + v])

    def heads(self, c: int) -> torch.Tensor:
        return torch.arange(self.nh) + c * self.nh

    def gate_cols(self, c: int) -> torch.Tensor:
        return torch.arange(self.gw) + c * self.gw

    # snapshot pages of one TP column
    @property
    def conv_pages(self) -> int:
        assert self.conv_w % CONV_PAGE == 0
        return self.conv_w // CONV_PAGE

    @property
    def conv_groups(self) -> int:
        """Conv records (64 channels each) of every head: 40 x 11 = 440."""
        return self.tp * self.conv_pages

    @property
    def records_per_head(self) -> int:
        """Conv records of one head: q halves, the Householder k's halves, the v's."""
        assert self.dk % CONV_PAGE == 0 and self.dv % CONV_PAGE == 0
        return (self.dk + self.nhh * (self.dk + self.dv)) // CONV_PAGE

    def record_channels(self, r: int) -> torch.Tensor:
        """Checkpoint channel ids of conv record r = g x 11 + x: x 0-1 q of head g,
        x 2-7 Householder k j's halves (x = 2 + 2 j + half), x 8-10 v j; record r of the table is page r % conv_pages
        of TP column r / conv_pages (heads g / nh)."""
        g, x = divmod(r, self.records_per_head)
        qg, kg = self.dk // CONV_PAGE, self.dk // CONV_PAGE
        if x < qg:
            base = g * self.dk + CONV_PAGE * x
        elif x < qg + self.nhh * kg:
            j, half = divmod(x - qg, kg)
            base = self.q_all + (g * self.nhh + j) * self.dk + CONV_PAGE * half
        else:
            j, half = divmod(x - qg - self.nhh * kg, self.dv // CONV_PAGE)
            base = self.q_all + self.k_all + (g * self.nhh + j) * self.dv + CONV_PAGE * half
        return base + torch.arange(CONV_PAGE)


def is_dsa(cfg: dict, layer: int) -> bool:
    return cfg["layer_types"][layer] != "linear_attention"


class KvLayout:
    """The served cache's geometry for ``layers`` (global ids, 0 .. L-1 on this rank) of a model config ``cfg``;
    ``extent``: the Kv configs' positions (the cache holds padded extent / (SP × TP) rows per chip), default ``max_seq``.
    """

    def __init__(
        self, cfg: dict, mesh_shape, layers, chunk: int, max_seq: int, slots: int, banks: int = 8, extent=None
    ):
        self.sp, self.tp = (int(x) for x in mesh_shape)
        self.layers = list(layers)
        self.chunk, self.max_seq, self.slots, self.banks = chunk, max_seq, slots, banks
        self.kv_extent = int(extent or max_seq)
        if (self.sp, self.tp, chunk, banks) != (4, 4, 2560, 8) or slots <= 0:
            raise ValueError("Flash requires a 4x4 stage, 2560 tokens and eight banks")
        if not 0 < max_seq <= self.kv_extent <= 1048576 or self.kv_extent % RECORD:
            raise ValueError("Invalid logical cache extent")
        self.blk = chunk // self.sp
        self.per_chip = self.blk // self.tp
        self.padded_extent = ((self.kv_extent + chunk * banks - 1) // (chunk * banks)) * chunk * banks
        self.rows = self.padded_extent // (self.sp * self.tp)
        self.dsa = [i for i in self.layers if is_dsa(cfg, i)]
        self.gdp = [i for i in self.layers if not is_dsa(cfg, i)]
        self.geo = GdpGeometry(cfg, self.tp)
        assert self.geo.conv_pages == self.geo.nh * self.geo.records_per_head
        if (cfg["head_dim"], cfg.get("v_head_dim") or cfg["head_dim"], cfg["index_head_dim"]) != (256, 256, 128):
            raise ValueError("Expected Flash MQA and index widths")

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
            self.kv_extent // RECORD,
            self.kv_extent // RECORD,
            self.geo.recurrent_segments_per_layer,
            self.geo.convolution_segments_per_layer,
        )[cid]

    def extent(self, cid):
        return self.segments(cid) * self.tokens(cid)

    def config_layers(self, cid):
        return self.gdp if KINDS[cid] in SNAPSHOT else self.dsa

    def kv_record(self, slot: int, pos: int) -> tuple[int, int, int, int]:
        """SP row, TP column, bank and record within the bank."""
        if not 0 <= slot < self.slots or not 0 <= pos < self.kv_extent or pos % RECORD:
            raise ValueError("Invalid KV record")
        chunk, offset = divmod(pos, self.chunk)
        row, offset = divmod(offset, self.blk)
        col, offset = divmod(offset, self.per_chip)
        record = (slot * self.rows + chunk * self.per_chip + offset) // RECORD
        return row, col, record % self.banks, record // self.banks

    def head_owner(self, head):
        return self.geo.head_owner(head)


def conv_from_records(geo: GdpGeometry, recs: torch.Tensor) -> torch.Tensor:
    """recs [440, 3 x 64] (record r = g x 11 + x, [3, 64] oldest first) -> conv_state [channels, 3]."""
    out = torch.zeros(geo.conv_groups * CONV_PAGE, CONV_HISTORY, dtype=recs.dtype)
    for r in range(geo.conv_groups):
        out[geo.record_channels(r)] = recs[r].reshape(CONV_HISTORY, CONV_PAGE).t()
    return out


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

    return conv_from_records(
        geo, torch.stack([convolution_segment_to_torch(read(i), geo) for i in range(geo.conv_groups)])
    )
