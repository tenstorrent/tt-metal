// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Helpers of the drafter's compute kernels: fp32 DEST, full sync. Tiles of T rows, in a kernel that defines TALL of R rows (common.hpp).
#pragma once
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"

// Not inlined: the stream cores' kernel must fit in the kernel buffer beside the others (70 KB for five RISCs)
#define OUTLINE __attribute__((noinline)) static void
namespace c {
#if defined(TALL)
constexpr uint32_t N = d::R;
#else
constexpr uint32_t N = d::T;
#endif
constexpr VectorMode TOP = N > 16 ? VectorMode::RC : VectorMode::R;  // all rows: faces 0 and 1 hold 16
ALWI void push(uint32_t t) { cb_push_back(t, 1); }
ALWI void take(uint32_t t) {
    cb_wait_front(t, 1);
    cb_pop_front(t, 1);
}
// everything packed so far may be unpacked after this
ALWI void fence() {
    push(d::T_IN);
    take(d::T_IN);
}
ALWI void begin_pack() {
    tile_regs_commit();
    tile_regs_wait();
}
// DEST `from` .. + n - 1 to tiles at .. of cb
OUTLINE put(uint32_t cb, uint32_t at, uint32_t n, uint32_t from = 0, uint32_t step = 1) {
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(from + i, cb, at + step * i);
    }
}
OUTLINE from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}
OUTLINE mul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o, TOP);
}
OUTLINE add(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o, TOP);
}
OUTLINE sub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o, TOP);
}
// column 0 of DEST t = the sums of its rows
OUTLINE sum_rows(uint32_t t) {
    sfpu_row_sum_init();
    if constexpr (N > 4) {
        sfpu_row_sum_band_pair<0, 1>(t);
    } else {
        sfpu_row_sum_band<0>(t);
    }
    if constexpr (N > 8) {
        sfpu_row_sum_band_pair<2, 3>(t);
    }
    if constexpr (N > 16) {
        sfpu_row_sum_band_pair<4, 5>(t);
        sfpu_row_sum_band_pair<6, 7>(t);
    }
}
// small products whose operands both need their full mantissa (constants and gains in SrcA, activations in SrcB)
OUTLINE fine_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct) {
    reconfig_full_operand<SrcOrder::Reverse>(in0, in1);
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, 1, 1)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(in0, in1, transpose, ct, 1)));
}
OUTLINE fine(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, 1, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(dst, ct, 1)));
}
// DEST 0-3 (N rows x 128 dims) / rms * gains (fp32 tiles gain .., the same in every row), then RoPE with cos, sin at every step-th fp32 tile from rope on
OUTLINE norm_rope(uint32_t gain, uint32_t rope, uint32_t step = 1) {
    for (uint32_t i = 0; i < 4; ++i) {
        mul(i, i, i ? 5 : 4);
        if (i) {
            add(4, 5, 4);
        }
    }
    sum_rows(4);
    binop_with_scalar_tile_init();
    mul_unary_tile(4, 0x3C000000);  // 1 / 128
    add_unary_tile(4, 0x3727C5AC);  // 1e-5
    rsqrt_tile_init();
    rsqrt_tile(4, TOP);
    sfpu_mul_bcast_col_init();
    for (uint32_t i = 0; i < 4; ++i) {
        sfpu_mul_bcast_col(i, 4, TOP);
    }
    from(d::F32);
    for (uint32_t i = 0; i < 4; ++i) {
        copy_tile(d::F32, gain + i, 4);
        mul(i, 4, i);
    }
    for (uint32_t i = 0; i < 2; ++i) {  // dims (i, i + 2) rotate together
        copy_tile(d::F32, rope + step * i, 4);
        copy_tile(d::F32, rope + step * (2 + i), 5);
        mul(i, 5, 6);
        mul(i + 2, 5, 7);
        mul(i, 4, i);
        mul(i + 2, 4, i + 2);
        sub(i, 7, i);
        add(i + 2, 6, i + 2);
    }
}
}  // namespace c
