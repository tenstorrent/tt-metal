// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Preserve the FP32 online normalization. Only the final O projection
// needs the low BF16 component, interleaved here with its high tile.
#ifdef SPLIT_GQA_POST
#include "face_split.hpp"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int bands>
inline void split_attention_output() {
#if defined(CLIP_DENSE) && (!defined(DECODE_PAIR_UP) || defined(DECODE_PAIR_DOWN))
    split_face_row<bands, 6>();
#elif defined(FACE_SPLIT_BITS)
    split_face_row<bands>();
#else
#pragma GCC unroll 2
    for (int i = 0; i < bands; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = hi;
        sfpi::dst_reg[32] = x - hi;
        sfpi::dst_reg++;
    }
#endif
}
}  // namespace ckernel::sfpu
#endif
#endif

template <uint32_t rows>
inline void attention_output(uint32_t src, uint32_t scale, uint32_t dst) {
#ifdef SPLIT_GQA_POST
    cb_wait_front(src, rows * 4);
    cb_wait_front(scale, rows);
    cb_reserve_back(dst, rows * 8);
    pack_reconfig_data_format(dst);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t i = 0; i < rows * 4; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(src);
        copy_init(src);
        copy_tile(src, i, 0);
        reconfig_data_format_srca(scale);
        copy_init(scale);
        copy_tile(scale, i / 4, 1);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_attention_output, (8), 0, VectorMode::RC));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dst);
        pack_tile(1, dst);
        tile_regs_release();
    }
    cb_pop_front(src, rows * 4);
    cb_pop_front(scale, rows);
    cb_push_back(dst, rows * 8);
#else
    online_mul_add_fp32<rows, 4, false, true, true>(src, scale, dst);
#endif
}
