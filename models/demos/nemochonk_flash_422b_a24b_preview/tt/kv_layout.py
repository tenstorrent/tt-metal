# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Where every record of the served cache sits, as the KV Manager's table publishes it (host only: torch, no ttnn).

The cache (tt/kv_cache.py allocates it; the device model runs on it) per chip of the [SP, TP] = [8, 4] mesh:

    DSA layer   key / value [slots, 1, rows, 256] bfp8, index_key [slots, 1, rows, 128] bf16; TILE, ND-sharded
                [1, 1, 32, width] ROUND_ROBIN_1D over the DRAM banks, replicated over TP. rows = ceil(extent / chunk)
                blk (the engine's cache: extent = kv_extent, decode's context, 131200 rows; the device model alone:
                max_seq, 7040 rows); SP row r's local row l holds position (l / blk) chunk + r blk + l % blk
                (blk = chunk / SP). The record of position p:
                SP row r = (p / blk) % SP, l = (p / chunk) blk + p % blk, shard s = slot rows / 32 + l / 32 in bank
                s % banks at offset (s / banks) x record bytes. A key / value record is 8 bfp8 32x32 tiles in
                tile-column order (1088 B each) of the record's page view (decode's layout, agentic-models #514): tile
                column j is the page of tokens 4 j .. 4 j + 3, one 16x16 face per token (face f = token 4 j + f, its
                256 values row-major); the 32-token block K [32, 256] is stored as X'[r, 32 j + 16 cb + c] =
                K[4 j + 2 (r / 16) + cb][(r % 16) 16 + c] (kv_page_view; the device writes it, readers undo it).
    GDP layer   per slot, TP-sharded (by value head / by conv channel), replicated over SP:
                gdp_state   [nh, dk, dv] fp32 TILE (the device state, the op's [key, value] layout)
                conv_state  [1, 3, conv_w] bf16 ROW_MAJOR (the last three pre-conv q|k|v rows, oldest first)
                and its snapshot exports, two identical copies (decode double-buffers the state and its snapshot
                covers both), DRAM-interleaved ROW_MAJOR bf16, one page per segment, decode's record contents:
                gdp_export  [nh, 1, dv x dk]: page h = local head h's S [dv, dk] = [64, 128] bf16 in TILE order (8
                            32x32 tiles row-major, value tile i then key tile jk, each tile in face order), 16384 B
                conv_export [nh x 11, 1, 3 x 64]: page p = lh x 11 + x = conv record x of local head lh: [3, 64] bf16,
                            oldest first, of the 64 channels GdpGeometry.record_channels gives (x 0-1 q halves, 2-7
                            the Householder k's halves, 8-10 the v's), 384 B
                An interleaved page p sits in bank p % banks at offset (p / banks) x page bytes.

The table: decode's P/D table (agentic-models #514), 19 configs over the model's layers, each covering only its own:
    0-7   key page j (00_k_b0 .. 07_k_b7)            Kv, 32 tokens, 1088 B = record address + 1088 j, kv_extent
    8-15  value page j (08_v_b0 .. 15_v_b7)          Kv, 32 tokens, 1088 B, kv_extent
    16    index_key (16_index_k)                    Kv, 32 tokens, 8192 B, kv_extent
    17    gdp_state (17_gdp_s)       Snapshot, 352 tokens, 16384 B: segment c x 40 + g = copy c of head g, 80 segments
    18    conv_state (18_gdp_conv)   Snapshot, 32 tokens, 384 B: segment c x 440 + g x 11 + x = copy c of head g's
                                     conv record x, 880 segments
A Kv record's device group is its SP row's TP chips; a Snapshot segment's is its TP column's SP chips.
"""

from __future__ import annotations

import torch

RECORD = 32  # tokens per KV record (one DRAM bank)
CONV_HISTORY = 3  # kernel 4: three preceding pre-conv rows
CONV_PAGE = 64  # conv channels per snapshot page
TILE = 32
TILE_COLS = 8  # bfp8 tiles of one 32-token key / value record (one config each)
BFP8_TILE_BYTES = 1088
BF16_TILE_BYTES = 2048
GDP_COPIES = 2  # decode's double-buffered GDP state: the prefill writes its one state into both
GDP_S_TOKENS = 352  # 17_gdp_s's synthetic tokens per segment (decode's table: 80 x 352 = 28160)
SNAPSHOT = ("gdp_state", "conv_state")
KV_NAMES = {"key": "key", "value": "value", "index": "index_key"}  # config kind -> state name

# (table name, kind, tile column) in config order
CONFIGS = (
    tuple((f"{j:02d}_k_b{j}", "key", j) for j in range(TILE_COLS))
    + tuple((f"{TILE_COLS + j:02d}_v_b{j}", "value", j) for j in range(TILE_COLS))
    + (("16_index_k", "index", None), ("17_gdp_s", "gdp_state", None), ("18_gdp_conv", "conv_state", None))
)
KINDS = tuple(k for _, k, _ in CONFIGS)


def config_ids(kind: str) -> list:
    """The config ids of ``kind`` (key / value: the 8 tile columns in order)."""
    return [c for c, k in enumerate(KINDS) if k == kind]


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
        """Conv records of one head (decode's conv core columns): q halves, the Householder k's halves, the v's."""
        assert self.dk % CONV_PAGE == 0 and self.dv % CONV_PAGE == 0
        return (self.dk + self.nhh * (self.dk + self.dv)) // CONV_PAGE

    def record_channels(self, r: int) -> torch.Tensor:
        """Checkpoint channel ids of conv record r = g x 11 + x (decode's conv_record_channels): x 0-1 q of head g,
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
    ``extent``: the Kv configs' positions (the cache holds extent / SP rows per chip), default ``max_seq``."""

    def __init__(
        self, cfg: dict, mesh_shape, layers, chunk: int, max_seq: int, slots: int, banks: int = 8, extent=None
    ):
        self.sp, self.tp = (int(x) for x in mesh_shape)
        self.layers = list(layers)
        self.chunk, self.max_seq, self.slots, self.banks = chunk, max_seq, slots, banks
        self.kv_extent = int(extent or max_seq)
        self.blk = chunk // self.sp
        # every position below the extent has a row on its SP row: a partial last chunk still takes blk rows there
        # (1048576 = 204.8 chunks of 5120 -> 205 x 640 = 131200 rows)
        self.rows = -(-self.kv_extent // chunk) * self.blk
        assert self.blk * self.sp == chunk and self.blk % RECORD == 0 and max_seq % chunk == 0
        assert self.kv_extent >= max_seq and self.kv_extent % RECORD == 0
        self.dsa = [i for i in self.layers if is_dsa(cfg, i)]
        self.gdp = [i for i in self.layers if not is_dsa(cfg, i)]
        self.geo = GdpGeometry(cfg, self.tp)
        assert self.geo.conv_pages == self.geo.nh * self.geo.records_per_head
        self.width = {"key": cfg["head_dim"], "value": cfg.get("v_head_dim") or cfg["head_dim"]}
        self.width["index_key"] = cfg["index_head_dim"]
        assert self.width["key"] == self.width["value"] == TILE_COLS * TILE, "8 tile-column K / V configs"

    # ---------------------------------------------------------------- per config
    def record_bytes(self, cid: int) -> int:
        """Bytes of one record (one table entry) of config ``cid``."""
        kind = KINDS[cid]
        if kind == "gdp_state":
            return self.geo.dk * self.geo.dv * 2
        if kind == "conv_state":
            return CONV_HISTORY * CONV_PAGE * 2
        if kind == "index":
            return self.run_bytes("index_key")
        return BFP8_TILE_BYTES

    def run_bytes(self, name: str) -> int:
        """Bytes of one 32-token row-block of the DSA cache ``name`` (one ND shard)."""
        tile = BF16_TILE_BYTES if name == "index_key" else BFP8_TILE_BYTES
        return self.width[name] // TILE * tile

    def tokens(self, cid: int) -> int:
        return GDP_S_TOKENS if KINDS[cid] == "gdp_state" else RECORD

    def segments(self, cid: int) -> int:
        """Records of one (slot, layer): a Snapshot config's segments (both copies), a Kv config's extent / 32."""
        kind = KINDS[cid]
        if kind == "gdp_state":
            return GDP_COPIES * self.geo.nh_all
        if kind == "conv_state":
            return GDP_COPIES * self.geo.conv_groups
        return self.kv_extent // RECORD

    def extent(self, cid: int) -> int:
        """The config's max_sequence_length: kv_extent for a Kv config, segments x tokens for a Snapshot one."""
        return self.segments(cid) * self.tokens(cid)

    def config_layers(self, cid: int) -> list:
        return self.gdp if KINDS[cid] in SNAPSHOT else self.dsa

    # ---------------------------------------------------------------- record places
    def kv_record(self, slot: int, pos: int) -> tuple:
        """(SP row, bank, shard index in its bank) of the 32-token record holding ``pos``."""
        assert pos % RECORD == 0 and 0 <= pos < self.kv_extent
        r = (pos // self.blk) % self.sp
        local = (pos // self.chunk) * self.blk + pos % self.blk
        s = slot * (self.rows // RECORD) + local // RECORD
        return r, s % self.banks, s // self.banks

    def snapshot_record(self, cid: int, segment: int) -> tuple:
        """(copy, TP column, bank, page index in its bank) of snapshot ``segment`` of one (slot, layer)."""
        per = self.segments(cid) // GDP_COPIES
        copy, i = divmod(segment, per)
        # head g's S on column g / nh, page g % nh; conv record g x 11 + x on column g / nh, page (g % nh) x 11 + x
        c, p = divmod(i, self.geo.nh if KINDS[cid] == "gdp_state" else self.geo.conv_pages)
        return copy, c, p % self.banks, p // self.banks


# ---------------------------------------------------------------- K / V page view (decode's four-token pages)
def kv_page_view(rows: torch.Tensor) -> torch.Tensor:
    """[..., n, 256] rows in token order (n a multiple of 32) -> the stored view: per 32-token block K,
    X'[r, 32 j + 16 cb + c] = K[4 j + 2 (r / 16) + cb][(r % 16) 16 + c], so tile column j of X' is the page of
    tokens 4 j .. 4 j + 3 (face f = token 4 j + f). The device does the same with reshapes / permutes."""
    *lead, n, w = rows.shape
    assert n % RECORD == 0 and w == TILE_COLS * TILE, (n, w)
    k = len(lead)
    x = rows.reshape(*lead, n // RECORD, TILE_COLS, 2, 2, 16, 16)  # block, j, r / 16, cb, r % 16, c
    return x.permute(*range(k), *(k + d for d in (0, 2, 4, 1, 3, 5))).reshape(*lead, n, w)


def kv_row_view(stored: torch.Tensor) -> torch.Tensor:
    """Inverse of kv_page_view: the stored view -> rows in token order."""
    *lead, n, w = stored.shape
    assert n % RECORD == 0 and w == TILE_COLS * TILE, (n, w)
    k = len(lead)
    x = stored.reshape(*lead, n // RECORD, 2, 16, TILE_COLS, 2, 16)  # block, r / 16, r % 16, j, cb, c
    return x.permute(*range(k), *(k + d for d in (0, 3, 1, 4, 2, 5))).reshape(*lead, n, w)


# ---------------------------------------------------------------- host decoders (one record's bytes -> values)
def untile(raw: bytes, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """One 32 x 32 tile of a bf16 / fp32 TILE tensor (four 16 x 16 faces, row-major) -> [32, 32] fp32."""
    f = torch.frombuffer(bytearray(raw), dtype=dtype).float().reshape(2, 2, 16, 16)
    return f.permute(0, 2, 1, 3).reshape(TILE, TILE)


def untile_heads(t: torch.Tensor, dv: int, dk: int) -> torch.Tensor:
    """[heads, dv x dk] in TILE order (dv / 32 x dk / 32 tiles row-major, each four 16 x 16 faces) -> [heads, dv, dk]."""
    h = t.shape[0]
    x = t.reshape(h, dv // TILE, dk // TILE, 2, 2, 16, 16)  # head, i, jk, fr, fc, r, c
    return x.permute(0, 1, 3, 5, 2, 4, 6).reshape(h, dv, dk)


def conv_from_records(geo: GdpGeometry, recs: torch.Tensor) -> torch.Tensor:
    """recs [440, 3 x 64] (record r = g x 11 + x, [3, 64] oldest first) -> conv_state [channels, 3]."""
    out = torch.zeros(geo.conv_groups * CONV_PAGE, CONV_HISTORY, dtype=recs.dtype)
    for r in range(geo.conv_groups):
        out[geo.record_channels(r)] = recs[r].reshape(CONV_HISTORY, CONV_PAGE).t()
    return out


def decode_gdp_state(geo: GdpGeometry, read) -> torch.Tensor:
    """read(head) -> bytes of head g's gdp_state segment (S [dv, dk] bf16 in TILE order); -> the reference's
    gdp_state [heads, dv, dk] bf16."""
    n = geo.dv * geo.dk * 2
    heads = [torch.frombuffer(bytearray(read(h)[:n]), dtype=torch.bfloat16) for h in range(geo.nh_all)]
    return untile_heads(torch.stack(heads), geo.dv, geo.dk)


def decode_conv_state(geo: GdpGeometry, read) -> torch.Tensor:
    """read(record) -> bytes of conv record r = g x 11 + x; -> the reference's conv_state [channels, 3] bf16 (oldest
    first)."""
    nbytes = CONV_HISTORY * CONV_PAGE * 2
    recs = [torch.frombuffer(bytearray(read(r)[:nbytes]), dtype=torch.bfloat16) for r in range(geo.conv_groups)]
    return conv_from_records(geo, torch.stack(recs))


def decode_kv_record(raw: bytes, width: int, bf16: bool) -> torch.Tensor:
    """One 32-token Kv record (width / 32 tiles of [32, 32]) -> [32, width] fp32 as stored (a key / value record:
    kv_row_view gives the token rows)."""
    if bf16:
        tiles = [untile(raw[i * BF16_TILE_BYTES : (i + 1) * BF16_TILE_BYTES]) for i in range(width // TILE)]
    else:
        tiles = [unpack_bfp8_tile(raw[i * BFP8_TILE_BYTES : (i + 1) * BFP8_TILE_BYTES]) for i in range(width // TILE)]
    return torch.cat(tiles, dim=1)


def decode_kv_page(raw: bytes) -> torch.Tensor:
    """One key / value page (a 1088 B bfp8 tile, face f = token f) -> [4, 256] fp32, the four tokens' rows."""
    return bfp8_faces(raw).reshape(4, 256)


def bfp8_faces(raw: bytes) -> torch.Tensor:
    """One bfp8_b tile (64 shared exponents, one per 16-value face row, then 1024 sign-magnitude mantissas) ->
    [4 faces, 16, 16] fp32."""
    b = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.int32)
    exp = b[:64].reshape(4, 16)  # face, face row
    man = b[64:].reshape(4, 16, 16)
    sign = torch.where((man & 0x80) != 0, -1.0, 1.0)
    mag = (man & 0x7F).float()
    return sign * mag * torch.pow(2.0, exp.float()[..., None] - 127.0 - 6.0)


def unpack_bfp8_tile(raw: bytes) -> torch.Tensor:
    """One bfp8_b tile -> [32, 32] fp32."""
    return bfp8_faces(raw).reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(TILE, TILE)
