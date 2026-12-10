// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d strided_h, V operands read in place (regime vrow_in_place): the unpacker reads each V-row operand tile
// straight from where it lies, "an operand tile index on a buffer descriptor": the resident input shard (a descriptor
// programmed on the shard's L1 address, which the host passes) or the halo rows the reader staged into cb_input_tiles
// (the ring's own descriptor, the index counted from its front).
//
// An image row of W sticks starts at matrix row g * row_pitch; with the pitch a multiple of 16 that is a tile's row 0
// (aligned) or row 16 (mid-tile). Slot q of a mid-tile row (its columns [32q, 32q + 32)) is rows 16-31 of tile-row
// tr0 + q (faces 2-3) and rows 0-15 of tile-row tr0 + q + 1 (faces 0-1): the unpacker composes it face by face into one
// SrcA tile, faces 2, 3 of the first tile into SrcA faces 0, 1 and faces 0, 1 of the second into faces 2, 3
// (UNPACR0_FACE with explicit face indices, the instruction the library's transpose unpack uses). No copy in L1.
//
// Raw LLK: the library's unary unpack (copy_tile / llk_unpack_A) addresses a tile of a ring by its index from the
// ring's front through the descriptor its init programmed; it has no call that unpacks from a descriptor the caller
// programs on a buffer that is not a ring (the input shard), and no face-composed unpack.

#pragma once

#include <cstdint>

#ifdef TRISC_UNPACK
#include "api/compute/common_globals.h"

// One whole 32x32 tile at L1 tile index idx of descriptor bfd -> SrcA (the unary operand unpack's MOP body, issued
// without the MOP). SrcA only: the datacopy of strided_h is a MOVA2D (vsh_mov_datacopy_init), whatever the DEST width.
inline void vip_unpack_tile(const std::uint32_t bfd, const std::uint32_t idx) {
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, bfd, 1 /*SetDatValid*/);
}

// A mid-tile operand: faces 2-3 of tile idx_a (descriptor bfd), then faces 0-1 of tile idx_b -> one SrcA tile.
inline void vip_unpack_halves(const std::uint32_t bfd, const std::uint32_t idx_a, const std::uint32_t idx_b) {
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, idx_a);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0);
    TT_UNPACR0_FACE(0 /*Dst_Face*/, 2 /*Src_Face*/, 0, 0, bfd, 0);
    TT_UNPACR0_FACE(1 /*Dst_Face*/, 3 /*Src_Face*/, 0, 0, bfd, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, idx_b);
    TT_UNPACR0_FACE(2 /*Dst_Face*/, 0 /*Src_Face*/, 0, 0, bfd, 0);
    TT_UNPACR0_FACE(3 /*Dst_Face*/, 1 /*Src_Face*/, 0, 0, bfd, 1 /*SetDatValid*/);
}
#endif

// The tile-rows [first, last] that hold the W sticks of image row g (global over the batch), and whether the row starts
// on a tile: the same function in the reader (which stages a NEO's halo rows) and the compute kernel (which reads them).
struct VipRowTiles {
    std::uint32_t first, last;
    bool aligned;
};
template <std::uint32_t row_pitch, std::uint32_t W>
inline VipRowTiles vip_row_tiles(const std::uint32_t g) {
    const std::uint32_t start = g * row_pitch;
    return {start / 32, (start + W - 1) / 32, (start % 32) == 0};
}

// Window row a of output row vi (image vn), clamped in window space (a padded row is replaced by the nearest real row
// of the same window: max is idempotent), as a global image row.
template <std::int32_t H, std::int32_t sh, std::int32_t top, std::int32_t dh>
inline std::uint32_t vip_window_row(const std::uint32_t vn, const std::uint32_t vi, const std::int32_t a) {
    const std::int32_t r0 = static_cast<std::int32_t>(vi) * sh - top;
    std::int32_t rr = r0 + a * dh;
    if (rr < 0) {
        rr = r0 + ((-r0 + dh - 1) / dh) * dh;
    } else if (rr > H - 1) {
        rr = r0 + ((H - 1 - r0) / dh) * dh;
    }
    return vn * static_cast<std::uint32_t>(H) + static_cast<std::uint32_t>(rr);
}
