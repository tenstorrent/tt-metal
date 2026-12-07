# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B-CONFIG (b2-tinytile T0 proposal; nothing imports it yet, default behaviour unchanged): the one object that carries the decode batch geometry.

Today ``USERS = 32`` (model.py:52) / ``ROWS = 32`` (layer.py:43, hcdense_consts.py:18) are literals and every program assumes one 32-row tile.
``BConfig`` derives, from the live user count B and rows per user r (1 plain, 2 with MTP k=1):

    rows        live activation rows = B * r
    rows_tile   tile height of the activation tensors a TILE-AWARE (custom) program may use: 4 / 8 / 16 / 32 (32 with 2 tile rows above 32 rows)
    padded_rows tiles_m * rows_tile = shape[-2] of every activation tensor at that tile height
    stock_mm_tile   what the STOCK ops allow: DRAM-sharded matmul tile_h in {16, 32} only (matmul_device_operation.cpp:1681-1690), unary / binary_ng /
                    rms_norm / slice / transpose / reduce: 32 only => stock chains keep ``eltwise_tile`` = 32
    custom_mm_ok    rows_tile <= 8: the Blackhole ``custom_mm`` LLK takes in0 tiles {1,2,4,8} x 32 (LoFi, rt_dim 1)
Plug-in points (audit_F1/F2/F3 section b): ModelOptions.users, hcdense_consts.ROWS, layer.ROWS, fused/program.py ROWS_MAX / is_row_tile / TILE_BYTES,
hc_program.py, Lin act shard (decode_matmul.dram_sharded_matmul_configs), gdn_step rows, QSA ``users // 2``, moe_front TOKENS, experts_stock Geo.tokens,
R1 tail ``tokens == TILE``, embedding ids [4, 32], greedy_tail rows, RingHooks AR payload.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

TILE = 32
TILE_HEIGHTS = (4, 8, 16, 32)
USERS_OK = (
    1,
    2,
    *TILE_HEIGHTS,
)  # decode batches B the geometry is defined for (K7: B = 1 / 2 use the 4-row tile of B = 4 and run the second QSA pair on dead lanes)
STOCK_MM_HEIGHTS = (16, 32)  # DRAM-sharded decode matmul (matmul_device_operation.cpp:1681-1690)
CUSTOM_MM_HEIGHTS = (1, 2, 4, 8)  # tt_metal/hw/inc/api/compute/experimental/custom_mm.h
# T1 (b2-tinytile, chip 2, stock sparse_sdpa, sink 40 + ones column merge, PCC 0.99974): sdpa us by live users per chip U and K virtual tokens per user.
# U=2: K1 94.7 / K4 62.6 / K8 44.6 / K16 36.9 / K32 35.3; U=4: K1 95.7 / K8 51.5 / K16 49.3; U=8: K1 98.8 / K4 78.9 / K8 70.5; U=16: K1 123.0 (K4 116.7, K8 127.7).
# Stock-op merge of the K partials costs 27-32 us (matmul + 2 slices + reciprocal + multiply), so the net gain needs the merge folded into a custom tail.
SDPA_SPLIT_K = {2: 16, 4: 8, 8: 8}  # live users per chip -> K (absent = 1: no split)


@dataclass(frozen=True)
class BConfig:
    users: int = 32
    rows_per_user: int = 1
    tile_override: int = 0  # 0 = smallest tile that holds the rows

    def __post_init__(self):
        if self.users not in USERS_OK:  # B in {1, 2, 4, 8, 16, 32}
            raise ValueError(f"users must be one of {USERS_OK}, got {self.users}")
        if self.rows_per_user not in (1, 2) or self.rows > 2 * TILE:
            raise ValueError(f"rows_per_user 1|2 and rows <= 64, got {self.rows_per_user} x {self.users}")
        if self.tile_override and self.tile_override not in TILE_HEIGHTS:
            raise ValueError(f"tile_override must be 0 or one of {TILE_HEIGHTS}")

    @classmethod
    def from_env(cls, rows_per_user: int = 1):
        return cls(int(os.environ.get("QWEN4_B", "32")), rows_per_user, int(os.environ.get("QWEN4_BCFG_TILE", "0")))

    @property
    def rows(self) -> int:
        return self.users * self.rows_per_user

    @property
    def rows_tile(self) -> int:
        return self.tile_override or next(h for h in TILE_HEIGHTS if h >= min(self.rows, TILE))

    @property
    def tiles_m(self) -> int:
        return -(-self.rows // self.rows_tile)

    @property
    def padded_rows(self) -> int:
        return self.tiles_m * self.rows_tile

    @property
    def dead_rows(self) -> int:
        return self.padded_rows - self.rows

    @property
    def num_faces(
        self,
    ) -> (
        int
    ):  # LLK faces per tile: 16x16 faces for h >= 16, hx16 half-width faces below -> 2 faces for h <= 16, 4 at 32
        return 4 if self.rows_tile == TILE else 2

    @property
    def stock_mm_tile(self) -> int:
        return next(h for h in STOCK_MM_HEIGHTS if h >= self.rows_tile)

    @property
    def pipeline_mm_tile(self) -> int:
        """Tile height of the activation of the fast DRAM-sharded decode matmul: ALWAYS 32. ``use_dram_sharded_multicore`` (matmul_utilities.cpp:598-616)
        needs full 32x32 in0/in1 tiles; a 16-row in0 falls back to the legacy program, 1.9-2.2x slower on every model shape (T1 mm_dsh).
        """
        return TILE

    @property
    def sdpa_split_k(self) -> int:
        """K virtual query tokens per user for stock sparse_sdpa at this B (1 = off); see SDPA_SPLIT_K for the measurements."""
        return SDPA_SPLIT_K.get(
            self.qsa_lanes_per_pair, 1
        )  # lanes (tokens) per chip: users x rows_per_user (MTP rounds count their two rows)

    @property
    def idx_tail4_ok(self) -> bool:
        """qsa_q4.index_tail4 accepts every B: with fewer users (lanes of one program) than index heads (4) the extra heads run on key-less QUERY-ONLY pairs
        (lane_count 0, do_query 1; F-QSA b, Python only). Before that change B=4 (2 users per chip) was rejected and fell back to the stock tail.
        """
        return True

    @property
    def eltwise_tile(self) -> int:
        return TILE  # stock unary / binary_ng / rms_norm / slice / transpose reject anything else

    @property
    def custom_mm_ok(self) -> bool:
        return self.rows_tile in CUSTOM_MM_HEIGHTS and self.tiles_m == 1

    @property
    def qsa_users_per_pair(self) -> int:
        """Users of one QSA pair (the 1x4 mesh runs ONE program, both pairs keep the same lane slots): B / 2, B = 1 -> 1 (pair 1 runs dead lanes; ``pair_users(B, override)``)."""
        return -(-self.users // 2)

    @property
    def qsa_lanes_per_pair(self) -> int:
        return -(-self.rows // 2)

    @property
    def ids_rows(self) -> int:  # stock embedding needs a multiple of 32 ids; token row is one 32-lane tile
        return TILE * -(-self.rows // TILE)

    def act_bytes(self, tile_rows: int | None = None) -> int:
        """bytes of the bf16 [rows, 2048] partial at ``tile_rows`` (= the wire payload of a tiny-tile all-reduce; 128 KB at 32)."""
        return (tile_rows or self.rows_tile) * self.tiles_m * 2048 * 2

    def tile(self):
        import ttnn  # lazy: the host derivation above needs no ttnn

        return ttnn.Tile((self.rows_tile, TILE))


def pair_users(live: int, override: int | None = None) -> int:
    """Users each of the two QSA pairs serves in the MTP lanes layout (pair p serves users ``[p h, min((p + 1) h, B))``, ``mtp_v2.users_of_pair``): the ONE place of the rule.

    Default ``h = B // 2`` (balanced).  B = 1 and odd B have no balanced split: ``B // 2`` would leave user B - 1 on NO pair (B = 1: h = 0, nobody) and nothing downstream raises, the
    users just get zero attention output.  They need an explicit ``mtp_pair_users = ceil(B / 2)`` (pair 1 then runs dead lanes: the 1x4 mesh runs one program on every chip, so both
    pairs keep the same lane slots).  An explicit value must cover every user (``B <= 2 h``).  The chain's own bound (``live_users <= users per pair``) is checked by ``QsaShard``.
    """
    if override:
        if override < 1 or live > 2 * override:
            raise ValueError(
                f"mtp_pair_users = {override} serves at most {2 * override} users, B = {live} live: users would be dropped"
            )
        return int(override)
    if live < 2 or live % 2:
        raise ValueError(
            f"MTP lanes mode splits B live users evenly over the 2 QSA pairs: B = {live} has no balanced split (B // 2 = {live // 2} would leave a user on no pair); "
            f"pass mtp_pair_users = {-(-live // 2)} (--pair-users in the ring harness)"
        )
    return live // 2
