// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_query.hpp"
#include "face_split.hpp"

#if defined(GQA_CLIP) && (GQA_QUERY_BITS != 5 || GQA_KEY_BITS != 5 || defined(GQA_ROUND_QUERY))
#error "Clipped high Q and K require a five-bit grid on both operands and all four products"
#endif

#ifdef SPLIT_QUERY
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// The grouped projection has four high tiles in 0..3, while T32
// and decode have one. Put the residuals immediately after them.
template <int rows>
inline void split_query_projection() {
#pragma GCC unroll 2
    for (int i = 0; i < 8; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = hi;
        sfpi::dst_reg[32 * rows] = x - hi;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

template <int rows>
inline void emit_query() {
    mul_binary_tile_init();
    for (uint32_t i = 0; i < rows; ++i) {
#ifdef GQA_QUERY_BITS
        // Each projection worker owns one 32-channel tile. Adjust the
        // 32 Q tiles independently of K. V always uses nearest BF16.
        if (get_arg_val<uint32_t>(0) < 32) {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (8, GQA_QUERY_BITS, rows), i, VectorMode::RC));
        } else
#endif
#ifdef GQA_KEY_BITS
            if (get_arg_val<uint32_t>(0) >= 32 && get_arg_val<uint32_t>(0) < 36) {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (8, GQA_KEY_BITS, rows), i, VectorMode::RC));
        } else
#endif
        {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_query_projection, (rows), i, VectorMode::RC));
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(6, 2 * rows);
    pack_reconfig_data_format(6);
    for (uint32_t i = 0; i < 2 * rows; ++i) {
        pack_tile(i, 6);
    }
    cb_push_back(6, 2 * rows);
    tile_regs_release();
}
#endif
