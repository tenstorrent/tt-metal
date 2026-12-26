// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Four FP32 stream tiles, sublayer result, comb, post and one output fit
// in the eight full-sync destination slots. Keep the operands across packs.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "mhc_mix_sfpu.h"

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
constexpr uint32_t CB_RAW = get_compile_time_arg_val(2);
constexpr uint32_t CB_COEF = get_compile_time_arg_val(3);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
constexpr uint32_t N = get_compile_time_arg_val(5);
constexpr uint32_t CT = get_compile_time_arg_val(6);
constexpr bool Pre = get_compile_time_arg_val(7);
constexpr bool Bf16 = get_compile_time_arg_val(8);
constexpr uint32_t FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t D_Y = N, D_COMB = N + 1, D_POST = N + 2, D_OUT = N + 3;
constexpr uint32_t COEF_TILES = Pre ? 1 : N + 1;
static_assert(N == 4);
// the packer frees the dest for the math thread without zeroing it: the operand slots survive the pack
FORCE_INLINE void release_keep_dest() { PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>())); }

// raw comb + post tiles of the current token-tile (CB_RAW) -> the N + 1 lane-layout tiles of CB_COEF
// (Pre: the raw pre tile -> one lane-layout tile)
FORCE_INLINE void expand_coefficients() {
    CircularBuffer cbraw(CB_RAW), cbcoef(CB_COEF);
    constexpr uint32_t raw_tiles = Pre ? 1 : 2;
    cbraw.wait_front(raw_tiles);
    tile_regs_acquire();
    if constexpr (Bf16) {
        reconfig_data_format_srca(CB_RAW);
        pack_reconfig_data_format(CB_COEF);
    }
    copy_init(CB_RAW);
    copy_tile(CB_RAW, 0, 0);  // comb (or pre)
    if constexpr (!Pre) {
        copy_tile(CB_RAW, 1, 1);  // post
    }
    sfpu_bcast_col_init();  // SFPU config + zero-stride ADDR_MOD_7 for the hand-written routines
    if constexpr (Pre) {
        MATH((_llk_math_eltwise_binary_sfpu_params_(mhc_sfpu::expand_post, 0, 2, 2, VectorMode::None, N)));
    } else {
        for (uint32_t j = 0; j < N; ++j) {
            MATH((
                _llk_math_eltwise_binary_sfpu_params_(mhc_sfpu::expand_comb, 0, 2 + j, 2 + j, VectorMode::None, N, j)));
        }
        MATH((_llk_math_eltwise_binary_sfpu_params_(mhc_sfpu::expand_post, 1, 2 + N, 2 + N, VectorMode::None, N)));
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < COEF_TILES; ++t) {
        cbcoef.reserve_back(1);
        pack_tile(2 + t, CB_COEF);
        cbcoef.push_back(1);
    }
    tile_regs_release();
    cbraw.pop_front(raw_tiles);
}

FORCE_INLINE void mix_position() {
    CircularBuffer cbx(CB_X), cby(CB_Y), cbo(CB_OUT);
    cbx.wait_front(N);
    if constexpr (!Pre) {
        cby.wait_front(1);
    }
    tile_regs_acquire();
    if constexpr (Bf16) {
        reconfig_data_format_srca(CB_X);
    }
    copy_init(CB_X);
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(CB_X, i, i);
    }
    if constexpr (!Pre) {
        copy_init(CB_Y);
        copy_tile(CB_Y, 0, D_Y);
    }
    if constexpr (Bf16) {
        reconfig_data_format_srca(CB_COEF);
        pack_reconfig_data_format(CB_OUT);
    }
    copy_init(CB_COEF);
    if constexpr (!Pre) {
        copy_tile(CB_COEF, N, D_POST);
    }
    sfpu_bcast_col_init();
    constexpr uint32_t outputs = Pre ? 1 : N;
    for (uint32_t j = 0; j < outputs; ++j) {
        if (j) {
            tile_regs_acquire();
        }
        copy_tile(CB_COEF, j, D_COMB);
        MATH((_llk_math_eltwise_binary_sfpu_params_(
            mhc_sfpu::stream_mix<Pre>, D_OUT, D_COMB, D_OUT, VectorMode::None, D_POST, D_Y, j)));
        if constexpr (Bf16) {
            // Use the same round-to-nearest-even operation as the standalone FP32 to BF16 cast.
            typecast_tile_init<FP32, BF16>();
            typecast_tile<FP32, BF16>(D_OUT);
        }
        tile_regs_commit();
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(D_OUT, CB_OUT);
        cbo.push_back(1);
        if (j + 1 == outputs) {
            tile_regs_release();
        } else {
            release_keep_dest();
        }
    }
    cbx.pop_front(N);
    if constexpr (!Pre) {
        cby.pop_front(1);
    }
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    CircularBuffer coeff(CB_COEF);
    for (uint32_t p = start; p < start + count; ++p) {
        if (p == start || p % CT == 0) {
            expand_coefficients();
            coeff.wait_front(COEF_TILES);
        }
        mix_position();
        if (p + 1 == start + count || (p + 1) % CT == 0) {
            coeff.pop_front(COEF_TILES);
        }
    }
}
