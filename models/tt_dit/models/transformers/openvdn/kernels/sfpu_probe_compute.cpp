// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Test kernel for vdn_sfpu.h: per tile, A (and B) fp32 unpacked to DST tiles 0 (and 1), one routine, packed fp32.
// MODE: 0 library SiLU (fp32 DST), 1 vdn SiLU, 2 library sigmoid (bf16 arithmetic, as ttnn.sigmoid on bf16),
// 3 vdn sigmoid, 4 vdn bf16(A B), 5 library mul_binary_tile + typecast_tile to bf16, 6 vdn sigmoid unrounded.
// Compile-time args: MODE, VDN_SFPU_TAG, LITE. Runtime args: tiles.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
// The JIT kernel cache keys on this file, not its includes: bump VDN_SFPU_VERSION with every vdn_sfpu.h change.
#define VDN_SFPU_VERSION 2
#include "vdn_sfpu.h"

namespace ckernel::sfpu {
// LITE (arg 2): the low-precision variants (vdn_sfpu.h).
constexpr int PROBE_LITE = get_compile_time_arg_val(2);
inline void probe_silu() { vdn::silu_fast_tiles<1, PROBE_LITE>(); }
inline void probe_sigmoid() { vdn::sigmoid_fast_tiles<1, true, PROBE_LITE>(); }
inline void probe_sigmoid_fp32() { vdn::sigmoid_fast_tiles<1, false, PROBE_LITE>(); }
inline void probe_mul() { vdn::mul_round_tiles<1, 1>(); }
// Bisection: 7 tile 0 <- tile 1; 8 tile 0 <- tile 0 * 2; 9 tile 0 <- tile 0 * tile 0; 10 tile 0 <- tile 0 * tile 1
// (no rounding); 11 tile 0 <- bf16(tile 0) (convert only).
template <int M>
inline void probe_bisect() {
#pragma GCC unroll 1
    for (int v = 0; v < 32; ++v) {
        sfpi::vFloat y;
        if constexpr (M == 7) {
            const sfpi::vFloat g = sfpi::dst_reg[32];
            y = g;
        } else if constexpr (M == 8) {
            const sfpi::vFloat x = sfpi::dst_reg[0];
            y = x * 2.0f;
        } else if constexpr (M == 9) {
            const sfpi::vFloat x = sfpi::dst_reg[0];
            y = x * x;
        } else if constexpr (M == 10) {
            const sfpi::vFloat x = sfpi::dst_reg[0];
            const sfpi::vFloat g = sfpi::dst_reg[32];
            y = x * g;
        } else {
            const sfpi::vFloat x = sfpi::dst_reg[0];
            y = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t cb_a = 0;
constexpr uint32_t cb_b = 1;
constexpr uint32_t cb_out = 16;
}  // namespace

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr bool BINARY = MODE == 4 || MODE == 5 || MODE == 7 || MODE == 10;
    constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

    compute_kernel_hw_startup(cb_a, cb_out);
    for (uint32_t i = 0; i < tiles; ++i) {
        cb_wait_front(cb_a, 1);
        if constexpr (BINARY) {
            cb_wait_front(cb_b, 1);
        }
        tile_regs_acquire();
        reconfig_data_format_srca(cb_a);
        copy_init(cb_a);
        copy_tile(cb_a, 0, 0);
        if constexpr (BINARY) {
            copy_tile(cb_b, 0, 1);
        }
        if constexpr (MODE == 0) {
            silu_tile_init();
            silu_tile(0);
        } else if constexpr (MODE == 2) {
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false, false>(0);
        } else if constexpr (MODE == 5) {
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            typecast_tile_init<F32, BF16>();
            typecast_tile<F32, BF16>(0);
        } else {
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((ckernel::sfpu::vdn::exp2_init<ckernel::sfpu::PROBE_LITE>()));
            if constexpr (MODE == 1) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::probe_silu, 0, VectorMode::RC_custom)));
            } else if constexpr (MODE == 3) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::probe_sigmoid, 0, VectorMode::RC_custom)));
            } else if constexpr (MODE == 6) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::probe_sigmoid_fp32, 0, VectorMode::RC_custom)));
            } else if constexpr (MODE >= 7) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::probe_bisect<MODE>, 0, VectorMode::RC_custom)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::probe_mul, 0, VectorMode::RC_custom)));
            }
        }
        tile_regs_commit();
        cb_pop_front(cb_a, 1);
        if constexpr (BINARY) {
            cb_pop_front(cb_b, 1);
        }
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
