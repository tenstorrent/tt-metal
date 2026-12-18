// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d at stride 2 on a tiled input (the LanesPlan at stride 2, conv2d_lanes_s2_compute.cpp, and the
// ColumnsPlan at stride 2, conv2d_columns_s2_compute.cpp): THE PASS of the engines of a core that holds a shard of
// the input, which both plans' compute kernels run before anything else.
//
// A window at stride 2 on even image sides reads sticks of one parity of a shard of whole tile-rows (a stick's parity
// in its shard is its column's), and the sticks of one parity of a tile are every second row of its faces: a fixed
// pattern, whatever the image's width. The NEOs copy EVERY stick of a parity, read or not, from the core's shard into
// an EXPORT, a row-major region of the input's width in the core's store: export row e = the shard's stick 2 e (the
// even export) or 2 e + 1 (the odd one). Which of them a position reads is the reader's to know. One register fill
// takes the sticks of one parity of two tile-rows of one channel tile (a PAIR):
//   - the unpack thread issues eight strided unpacks of 8 rows at a row stride of 2 (every second row of each face of
//     the two tiles, in the order of a tile's faces: both halves of the sticks' 32 channels end up side by side), the
//     source counter moved between them by fixed increments. The stream is the same for every fill, so it is in the
//     kernel's text and the thread decides nothing per unpack;
//   - the math thread waits for the fill and moves the register to DEST (a copy);
//   - the pack thread packs DEST's tiles untilized into the export: 32 rows of the pair, one tile wide.
// A UNIT is a pair with up to eight channel tiles (half of DEST); NEO e takes the units e, e + neos, .. The shard is
// only read.
//
// LLK direct, each for the lack of a compute-API call:
//   - strided unpacks of every second row of a tiled tile (no compute-API call takes them);
//   - a register-to-DEST copy and an untilizing pack on regions of L1 that no dataflow buffer describes.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#ifdef TRISC_UNPACK
#include "ckernel_buf_desc.h"
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#include "llk_unpack_common.h"
#endif
#ifdef TRISC_MATH
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#endif
#ifdef TRISC_PACK
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_pack_untilize.h"
#endif

namespace s2_pass {

constexpr uint32_t kPairRows = 32;  // the rows a pair of tile-rows gives an export: its sticks of one parity
constexpr uint32_t kDestTiles = 8;  // the tiles of half of DEST
// The channel tiles of a unit (its register fills) and the units of a pair, for an input of `row_tiles` channel tiles.
constexpr uint32_t unit_tiles(uint32_t row_tiles) { return row_tiles < kDestTiles ? row_tiles : kDestTiles; }
constexpr uint32_t pair_units(uint32_t row_tiles) { return row_tiles / unit_tiles(row_tiles); }
// The units of one export of a shard of `in_rows` tile-rows.
constexpr uint32_t parity_units(uint32_t row_tiles, uint32_t in_rows) {
    return (in_rows + 1) / 2 * pair_units(row_tiles);
}

#ifdef TRISC_UNPACK

// The source counter of unpacker 1 counts rows of 16 datums from the shard's start (its descriptor is one such row a
// "tile"): a tile is 64 of them, a face 16, the faces of sticks 0-15 are 0 (channels 0-15) and 1 (16-31), those of
// sticks 16-31 are 2 and 3.
constexpr uint32_t kTileRows16 = 64;
constexpr uint32_t kFaceRows16 = 16;
constexpr uint32_t kCounterMask = 0x3FFFF;  // the counter is 18 bits and wraps: a move back is its complement
// A stick of one parity is two face rows on from the one before it.
constexpr uint32_t kParityStickFaces = 2;

// SrcB's next 8 rows <- 8 rows of the shard from the counter on, every second one; data valid behind it with `last`.
// LLK direct: no compute-API call unpacks every second row of a tiled tile.
template <bool last>
ALWI void alternate_rows_of_face() {
    TTI_UNPACR1_STRIDE(
        8 /*Src_Reg_Y_Cntr_Incr*/,
        0 /*L1_Tile_Idx_or_Tile_Idx_Inc*/,
        0 /*Tile_Idx_Inc*/,
        0 /*Row_Mask_Reg_Sel*/,
        0 /*L1_16datums_Row_Index*/,
        ckernel::trisc::BFD_ID_UNP1,
        last ? 1 : 0 /*SetDatValid*/);
}
template <int32_t rows16>
ALWI void move_source() {
    TTI_INC_SRC_TILE_FACE_ROW_IDX(
        ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, static_cast<uint32_t>(rows16) & kCounterMask);
}
// SrcB's next 32 rows <- every second stick of the tile from the counter's on (the tile's first row for its even
// sticks, the row behind it for its odd ones): those of sticks 0-15 and of sticks 16-31 for channels 0-15, then for
// channels 16-31. The counter is left on the tile's last face.
template <bool last>
ALWI void alternate_sticks_of_tile() {
    alternate_rows_of_face<false>();  // face 0
    move_source<2 * kFaceRows16>();
    alternate_rows_of_face<false>();  // face 2
    move_source<-static_cast<int32_t>(kFaceRows16)>();
    alternate_rows_of_face<false>();  // face 1
    move_source<2 * kFaceRows16>();
    alternate_rows_of_face<last>();  // face 3
}
// One register fill: the sticks of one parity of the two tiles of a pair (the tile at the counter and the one a
// tile-row of `row_tiles` tiles further), or of the one tile of a shard's last, odd tile-row. The counter is left at
// the next channel tile's.
constexpr int32_t kLastFace16 = 3 * kFaceRows16;
template <uint32_t row_tiles>
ALWI void fill_from_pair() {
    constexpr int32_t row_of_tiles16 = static_cast<int32_t>(row_tiles * kTileRows16);  // a tile-row of the shard
    alternate_sticks_of_tile<false>();
    move_source<row_of_tiles16 - kLastFace16>();
    alternate_sticks_of_tile<true>();
    move_source<static_cast<int32_t>(kTileRows16) - row_of_tiles16 - kLastFace16>();
}
ALWI void fill_from_one() {
    alternate_sticks_of_tile<true>();
    move_source<static_cast<int32_t>(kTileRows16) - kLastFace16>();
}

// (the unpack thread of a core with a shard) Unpacker 1 on the shard at `input` of this core's L1 as rows of 16
// datums, its row stride that of the sticks of one parity.
ALWI void init_unpack(uint32_t input, DataFormat format) {
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1, ckernel::trisc::L1AccessMode::Strided>(
        ckernel::DEFAULT_TENSOR_SHAPE, input >> 4, static_cast<uint32_t>(format));
    _llk_unpack_matmul_tilize_in0_init_(
        ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, kParityStickFaces);
}

#endif  // TRISC_UNPACK

#ifdef TRISC_MATH
// (the math thread) The register-to-DEST copy of a fill (a tile in the register is 64 rows of 16 datums, handed over
// once).
ALWI void init_math() { _llk_math_eltwise_unary_datacopy_init_<ckernel::DataCopyType::B2D, DST_ACCUM_MODE>(64, 1); }

// (the math thread) Copies the register's fill to DEST tile `tile`, once the unpacker has handed the register over.
// The thread first waits for the FPU to be idle, so that the release that ended the copy before has landed, and then
// for SrcB's valid bit: the wait that tt-llk's own copy out of SrcB takes ahead of its moves
// (_llk_math_eltwise_unary_broadcast_: "when unpacking to SrcB the first FPU read of SrcB can see stale data from
// the unpacker's last write").
// LLK direct: the copy's own function (llk_math_eltwise_unary_datacopy.h) carries no such wait.
ALWI void copy_to_dest(uint32_t tile) {
    TTI_STALLWAIT(
        ckernel::p_stall::STALL_MATH, ckernel::p_stall::MATH, ckernel::p_stall::WAIT_SFPU, ckernel::p_stall::SRCB_VLD);
    _llk_math_eltwise_unary_datacopy_(tile);
}
#endif

#ifdef TRISC_PACK
// (the pack thread) The packer on the region at `to` of this core's L1: row-major, `row_tiles` tiles wide, a unit's
// tiles side by side.
template <uint32_t row_tiles>
ALWI void init_pack(uint32_t to, DataFormat format) {
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::DEFAULT_TENSOR_SHAPE, to >> 4, static_cast<uint32_t>(format));
    _llk_pack_untilize_init_<row_tiles, unit_tiles(row_tiles)>(
        ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
}
#endif

// (every thread of NEO `neo` of `neos`) The NEO's units of the pass over a shard of `in_rows` tile-rows of
// `row_tiles` channel tiles: `exports` exports (1: the even sticks; 2: the odd ones too) of `export_rows` rows each,
// the first from row `first_row` of the packer's region on.
template <uint32_t row_tiles>
ALWI void units(
    uint32_t neo, uint32_t neos, uint32_t in_rows, uint32_t exports, uint32_t first_row, uint32_t export_rows) {
    constexpr uint32_t unit = unit_tiles(row_tiles);
    constexpr uint32_t of_pair = pair_units(row_tiles);
    static_assert(of_pair * unit == row_tiles, "the input's channel tiles are whole units");
    const uint32_t of_parity = parity_units(row_tiles, in_rows);
    for (uint32_t u = neo; u < exports * of_parity; u += neos) {
        const uint32_t parity = u / of_parity, in_parity = u % of_parity;
        const uint32_t pair = in_parity / of_pair, tile0 = in_parity % of_pair * unit;
        tile_regs_acquire();
#ifdef TRISC_UNPACK
        // the pair's first tile-row at the unit's first channel tile; an odd stick is one row on
        TT_SET_SRC_TILE_FACE_ROW_IDX(
            ckernel::p_set_inc_sel::TILE_SEL,
            ckernel::p_unpacr::UNP_B,
            (2 * pair * row_tiles + tile0) * kTileRows16 + parity);
        const bool both = 2 * pair + 1 < in_rows;  // the shard has the pair's second tile-row
#endif
        for (uint32_t i = 0; i < unit; ++i) {
#ifdef TRISC_UNPACK
            if (both) {
                fill_from_pair<row_tiles>();
            } else {
                fill_from_one();
            }
#endif
#ifdef TRISC_MATH
            copy_to_dest(i);
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
#ifdef TRISC_PACK
        // the pair's 32 rows of the parity's export from tile column tile0 on, in tile widths from the region's start
        _llk_pack_untilize_(
            0,
            (first_row + parity * export_rows + pair * kPairRows) * row_tiles + tile0,
            ckernel::DEFAULT_TENSOR_SHAPE);
#endif
        tile_regs_release();
    }
}

}  // namespace s2_pass
