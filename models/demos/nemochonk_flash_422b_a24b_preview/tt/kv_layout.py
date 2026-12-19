# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Where every record of the served cache sits, as the KV Manager's table publishes it (host only: torch, no ttnn).

The cache (tt/kv_cache.py allocates it; the device model runs on it) per chip of the [SP, TP] = [8, 4] mesh:

    DSA layer   key / value [slots, 1, rows, 256] bfp8, index_key [slots, 1, rows, 128] bf16; TILE, ND-sharded
                [1, 1, 32, width] ROUND_ROBIN_1D over the DRAM banks, replicated over TP. rows = max_seq / SP; SP row r's
                local row l holds position (l / blk) chunk + r blk + l % blk (blk = chunk / SP). The record of position
                p: SP row r = (p / blk) % SP, l = (p / chunk) blk + p % blk, shard s = slot rows / 32 + l / 32 in bank
                s % banks at offset (s / banks) x record bytes.
    GDP layer   per slot, TP-sharded (by value head / by conv channel), replicated over SP:
                gdp_state   [nh, dk, dv] fp32 TILE (the device state, the op's [key, value] layout)
                conv_state  [1, 3, conv_w] bf16 ROW_MAJOR (the last three pre-conv q|k|v rows, oldest first)
                gdp_export  [nh, dk, dv] bf16 TILE, DRAM-interleaved: the snapshot (gdp_state_export_dtype bf16)
                conv_export [conv_w / 64, 3 x 64] bf16 ROW_MAJOR, DRAM-interleaved: page p = the three rows of local
                            channels [64 p, 64 p + 64)
                An interleaved page p sits in bank p % banks at offset (p / banks) x page bytes.

The table (config order, so entry 0 is layer 0's):
    0 gdp_state   Snapshot, 32-token synthetic segments: segment G = column x 80 + tile page (2048 B), extent 320 x 32
    1 conv_state  Snapshot, segment G = column x 110 + page (384 B), extent 440 x 32
    2 key, 3 value, 4 index   Kv, 32-token records (8704 / 8704 / 8192 B), max_seq positions
A DSA record's device group is its SP row's TP chips; a GDP segment's is its TP column's SP chips.
"""

from __future__ import annotations

import torch

RECORD = 32  # tokens per KV record (one DRAM bank)
CONV_HISTORY = 3  # kernel 4: three preceding pre-conv rows
CONV_PAGE = 64  # conv channels per snapshot page
TILE = 32
BFP8_TILE_BYTES = 1088
BF16_TILE_BYTES = 2048
CONFIGS = ("gdp_state", "conv_state", "key", "value", "index")  # table config order
SNAPSHOT = ("gdp_state", "conv_state")
KV_NAMES = {"key": "key", "value": "value", "index": "index_key"}  # config kind -> state name


class GdpGeometry:
    """Head and channel bookkeeping of one TP column (checkpoint indices of what the chip holds, in chip order)."""

    def __init__(self, cfg: dict, tp: int):
        self.nh_all = cfg["linear_num_value_heads"]
        assert cfg["linear_num_key_heads"] == self.nh_all
        self.dk, self.dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        self.nhh, self.kernel = cfg["linear_num_householder"], cfg["linear_conv_kernel_dim"]
        assert self.kernel == CONV_HISTORY + 1, "qkv_causal_conv1d_silu is a 4-tap conv"
        self.tp = tp
        self.nh = self.nh_all // tp  # heads per column
        self.q_all, self.k_all = self.nh_all * self.dk, self.nh_all * self.nhh * self.dk
        self.v_all = self.nh_all * self.nhh * self.dv
        self.qw, self.kw, self.vw = self.nh * self.dk, self.nh * self.nhh * self.dk, self.nh * self.nhh * self.dv
        self.conv_w = self.qw + self.kw + self.vw  # conv channels per chip
        self.gw = self.nh * self.dv  # gate / o_norm / wo input width per chip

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

    # snapshot segments of one TP column
    @property
    def gdp_pages(self) -> int:
        return self.nh * (self.dk // TILE) * (self.dv // TILE)

    @property
    def conv_pages(self) -> int:
        assert self.conv_w % CONV_PAGE == 0
        return self.conv_w // CONV_PAGE


def is_dsa(cfg: dict, layer: int) -> bool:
    return cfg["layer_types"][layer] != "linear_attention"


class KvLayout:
    """The served cache's geometry for ``layers`` (global ids, 0 .. L-1 on this rank) of a model config ``cfg``."""

    def __init__(self, cfg: dict, mesh_shape, layers, chunk: int, max_seq: int, slots: int, banks: int = 8):
        self.sp, self.tp = (int(x) for x in mesh_shape)
        self.layers = list(layers)
        self.chunk, self.max_seq, self.slots, self.banks = chunk, max_seq, slots, banks
        self.blk = chunk // self.sp
        self.rows = max_seq // self.sp
        assert self.blk * self.sp == chunk and self.blk % RECORD == 0 and max_seq % chunk == 0
        self.dsa = [i for i in self.layers if is_dsa(cfg, i)]
        self.gdp = [i for i in self.layers if not is_dsa(cfg, i)]
        self.geo = GdpGeometry(cfg, self.tp)
        self.width = {"key": cfg["head_dim"], "value": cfg.get("v_head_dim") or cfg["head_dim"]}
        self.width["index_key"] = cfg["index_head_dim"]

    # ---------------------------------------------------------------- record bytes and extents
    def record_bytes(self, kind: str) -> int:
        if kind == "gdp_state":
            return BF16_TILE_BYTES
        if kind == "conv_state":
            return CONV_HISTORY * CONV_PAGE * 2
        name = KV_NAMES[kind]
        tiles = self.width[name] // TILE
        return tiles * (BF16_TILE_BYTES if name == "index_key" else BFP8_TILE_BYTES)

    def segments(self, kind: str) -> int:
        """Records of one (slot, layer): Snapshot segments over every TP column, or a Kv config's positions / 32."""
        if kind == "gdp_state":
            return self.tp * self.geo.gdp_pages
        if kind == "conv_state":
            return self.tp * self.geo.conv_pages
        return self.max_seq // RECORD

    def extent(self, kind: str) -> int:
        """The config's max_sequence_length: max_seq for a Kv config, segments x 32 for a Snapshot one."""
        return self.segments(kind) * RECORD

    def config_layers(self, kind: str) -> list:
        return self.gdp if kind in SNAPSHOT else self.dsa

    # ---------------------------------------------------------------- record places
    def kv_record(self, slot: int, pos: int) -> tuple:
        """(SP row, bank, byte offset from the cache's base) of the 32-token record holding ``pos``."""
        assert pos % RECORD == 0 and 0 <= pos < self.max_seq
        r = (pos // self.blk) % self.sp
        local = (pos // self.chunk) * self.blk + pos % self.blk
        s = slot * (self.rows // RECORD) + local // RECORD
        return r, s % self.banks, (s // self.banks)

    def snapshot_record(self, kind: str, segment: int) -> tuple:
        """(TP column, bank, page index in its bank) of snapshot ``segment`` of one (slot, layer)."""
        per = self.geo.gdp_pages if kind == "gdp_state" else self.geo.conv_pages
        c, p = divmod(segment, per)
        return c, p % self.banks, p // self.banks


# ---------------------------------------------------------------- host decoders (one record's bytes -> values)
def untile(raw: bytes, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """One 32 x 32 tile of a bf16 / fp32 TILE tensor (four 16 x 16 faces, row-major) -> [32, 32] fp32."""
    f = torch.frombuffer(bytearray(raw), dtype=dtype).float().reshape(2, 2, 16, 16)
    return f.permute(0, 2, 1, 3).reshape(TILE, TILE)


def decode_gdp_state(geo: GdpGeometry, read) -> torch.Tensor:
    """read(segment) -> bytes of one gdp_state segment; -> the reference's gdp_state [heads, dv, dk] bf16."""
    kt, vt = geo.dk // TILE, geo.dv // TILE
    st = torch.zeros(geo.nh_all, geo.dk, geo.dv)
    for c in range(geo.tp):
        for p in range(geo.gdp_pages):
            h, rest = divmod(p, kt * vt)
            i, j = divmod(rest, vt)
            st[c * geo.nh + h, i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE] = untile(
                read(c * geo.gdp_pages + p)[:BF16_TILE_BYTES]
            )
    return st.transpose(-1, -2).contiguous().to(torch.bfloat16)


def decode_conv_state(geo: GdpGeometry, read) -> torch.Tensor:
    """read(segment) -> bytes of one conv_state segment; -> the reference's conv_state [channels, 3] bf16 (oldest
    first)."""
    nbytes = CONV_HISTORY * CONV_PAGE * 2
    out = torch.zeros(geo.tp * geo.conv_w, CONV_HISTORY)
    for c in range(geo.tp):
        chip = torch.zeros(geo.conv_w, CONV_HISTORY)
        for p in range(geo.conv_pages):
            rows = torch.frombuffer(bytearray(read(c * geo.conv_pages + p)[:nbytes]), dtype=torch.bfloat16)
            chip[p * CONV_PAGE : (p + 1) * CONV_PAGE] = rows.float().reshape(CONV_HISTORY, CONV_PAGE).t()
        out[geo.channels(c)] = chip
    return out.to(torch.bfloat16)


def decode_kv_record(raw: bytes, width: int, bf16: bool) -> torch.Tensor:
    """One 32-token Kv record (width / 32 tiles of [32, 32]) -> [32, width] fp32."""
    if bf16:
        tiles = [untile(raw[i * BF16_TILE_BYTES : (i + 1) * BF16_TILE_BYTES]) for i in range(width // TILE)]
    else:
        tiles = [unpack_bfp8_tile(raw[i * BFP8_TILE_BYTES : (i + 1) * BFP8_TILE_BYTES]) for i in range(width // TILE)]
    return torch.cat(tiles, dim=1)


def unpack_bfp8_tile(raw: bytes) -> torch.Tensor:
    """One bfp8_b tile (64 shared exponents, one per 16-value face row, then 1024 sign-magnitude mantissas) ->
    [32, 32] fp32."""
    b = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.int32)
    exp = b[:64].reshape(4, 16)  # face, face row
    man = b[64:].reshape(4, 16, 16)
    sign = torch.where((man & 0x80) != 0, -1.0, 1.0)
    mag = (man & 0x7F).float()
    val = sign * mag * torch.pow(2.0, exp.float()[..., None] - 127.0 - 6.0)
    return val.reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(TILE, TILE)
