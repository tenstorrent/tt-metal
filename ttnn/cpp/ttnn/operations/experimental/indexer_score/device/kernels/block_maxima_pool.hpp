// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole block-maxima pooling for indexer_score: the 32 row maxima of each of a q-row's k_tiles score tiles, packed
// into block_max_pooled_tiles(k_tiles) tiles instead of one tile per score tile (layout: block_max_datum).
//
// The unpacker is the reduce_block_max_row one (srcA = each score tile with its faces transposed, srcB = the 1.0
// scaler face, unpacked once per call). Each GMPOOL max-reduces a transposed face's columns into one DEST row, so
// one 1x16 row holds the maxima of 16 query rows. Per score tile c:
//   F0, F1 -> DEST row 8c      (query rows 0-15)
//   F2, F3 -> DEST row 8c + 4  (query rows 16-31)
// GMPOOL writes the top row of an aligned 4-row block (and zeros the other three), and takes the max with what DEST
// holds there: the previous pack's release leaves those rows undefined, which GMPOOL reads as minus infinity, as for
// reduce_block_max_row. No transpose is needed: the writer reads the maxima from the rows.

#pragma once

#include <cstdint>
#include "api/compute/common.h"
#include "tensor_shape.h"
#include "indexer_ring_schedule.hpp"
#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#include "ckernel_template.h"
#endif
#ifdef TRISC_UNPACK
#include "experimental/llk_unpack_AB_reduce_custom_api.h"
#endif

namespace indexer_block_maxima {

#ifdef TRISC_MATH
template <uint32_t k_tiles>
inline void math_init() {
    using namespace ckernel;
    static_assert(
        indexer_ring_schedule::block_max_rows_per_k_tile * k_tiles <= 1024, "block maxima exceed the DEST counter");
    // Every GMPOOL moves srcA to the next face and rereads srcB row 0 (the scaler).
    // F0 and F2: DEST unchanged.
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);
    // F1: DEST to the query rows 16-31 row of this k-tile (row 8c + 4).
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 4, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_2);
    // F3: DEST to the next k-tile's row (8c + 8), through the carriage-return register that holds 8c.
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = indexer_ring_schedule::block_max_rows_per_k_tile, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_3);

    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);
    math::reset_counters(p_setrwc::SET_ABD_F);

    load_replay_buf(0, 4, [] {
        TTI_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0);
        TTI_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0);
        TTI_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0);
        TTI_GMPOOL(p_setrwc::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0);
    });
    // One iteration per score tile: the four pools, then release srcA for the next tile and rewind its counter.
    ckernel_template mop(k_tiles, 1, TT_OP_REPLAY(0, 4, 0, 0));
    mop.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_A));
    mop.program();

    math::_configure_default_zero_flag_state_();
}

inline void math_pool(uint32_t idst) {
    using namespace ckernel;
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst);
    ckernel_template::run();
    // Release the scaler and rewind every counter (DEST and its carriage return) for the next call.
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD);
}
#endif

/** Before pool(): programs the unpacker and the math MOP for k_tiles score tiles per call. Clobbers ADDR_MOD_1-3 and
 *  replay slots 0-3, as reduce_block_max_row_init does; the next op's init reprograms them. */
template <uint32_t k_tiles>
ALWI void init() {
    UNPACK_WORK((llk_unpack_AB_reduce_block_max_row_init<k_tiles, DST_ACCUM_MODE, false>(
        ckernel::tensor_shape_from_num_faces(ckernel::MAX_FACE_R_DIM, 4))));
    MATH((math_init<k_tiles>()));
}

/** Pools score tiles [first_tile, first_tile + k_tiles) of icb into DEST tiles
 *  [idst, idst + block_max_pooled_tiles(k_tiles)). DEST must be acquired. */
template <uint32_t k_tiles>
ALWI void pool(uint32_t icb, uint32_t scaler_cb, uint32_t first_tile, uint32_t idst) {
    UNPACK_WORK((llk_unpack_AB_reduce_block_max_row<k_tiles>(icb, scaler_cb, first_tile)));
    MATH((math_pool(idst)));
}

/** After the last pool(): restores the unpacker tile descriptor. */
ALWI void uninit() { UNPACK_WORK((llk_unpack_AB_reduce_block_max_row_uninit<false>())); }

}  // namespace indexer_block_maxima
