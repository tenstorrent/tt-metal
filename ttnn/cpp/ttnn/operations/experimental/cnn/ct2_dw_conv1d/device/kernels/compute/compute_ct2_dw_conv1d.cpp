// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace ct2_dw_sfpu {
#ifdef TRISC_MATH
inline void init_silu_poly() {
    sfpi::vConstFloatPrgm0 = -369.329925537109375f;  // -256 / ln(2)
    sfpi::vConstFloatPrgm1 = 32498.0f;               // centered Schraudolph bias
    sfpi::vConstFloatPrgm2 = 0.99609375f;            // centers Blackhole approx_recip truncation bias
}

inline void calculate_fast_silu() {
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];

        sfpi::vFloat v0 = sfpi::vConstFloatPrgm0 * x0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat v1 = sfpi::vConstFloatPrgm0 * x1 + sfpi::vConstFloatPrgm1;
        sfpi::vUInt u0 = sfpi::convert<sfpi::vUInt16>(v0, sfpi::RoundMode::Nearest);
        sfpi::vUInt u1 = sfpi::convert<sfpi::vUInt16>(v1, sfpi::RoundMode::Nearest);
        sfpi::vFloat e0 = sfpi::as<sfpi::vFloat>(sfpi::shft(u0, 15));
        sfpi::vFloat e1 = sfpi::as<sfpi::vFloat>(sfpi::shft(u1, 15));

        sfpi::dst_reg[0] = sfpi::approx_recip(e0 + sfpi::vConstFloatPrgm2) * x0;
        sfpi::dst_reg[1] = sfpi::approx_recip(e1 + sfpi::vConstFloatPrgm2) * x1;
        sfpi::dst_reg += 2;
    }
}
#endif

ALWI void fast_silu_init() {
    MATH((init_silu_poly()));
}

ALWI void fast_silu_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(calculate_fast_silu, idst, VectorMode::RC)));
}
}  // namespace ct2_dw_sfpu

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_s_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t apply_silu = get_compile_time_arg_val(5);
    constexpr uint32_t C_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t chunks_per_seq = get_compile_time_arg_val(7);
    constexpr uint32_t B = get_compile_time_arg_val(8);

    CircularBuffer cb_s(cb_s_id);
    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_out(cb_out_id);

    compute_kernel_hw_startup(cb_s_id, cb_w_id, cb_out_id);
    if constexpr (apply_silu) {
        ct2_dw_sfpu::fast_silu_init();
    }

    uint32_t prev_tc = 0xFFFFFFFFu;
    uint32_t cb_s_slot = 0;  // tracks cb_s rd_ptr mod 4 across all units
    for (uint32_t ui = 0; ui < unit_count; ++ui) {
        const uint32_t u = unit_start + ui;
        const uint32_t tc = (u / chunks_per_seq) / B;
        if (tc != prev_tc) {
            if (prev_tc != 0xFFFFFFFFu) {
                cb_w.pop_front(K + 1);
            }
            cb_w.wait_front(K + 1);
            prev_tc = tc;
        }

        // Process up to 4 time tiles per acquire (uses all 4 FP32 DST regs -> 2x fewer inits/barriers!)
        // Clamp nt by (8 - cb_s_slot) so mul_tiles(cb_s_id, ..., j*K+k) never crosses the 8-slot CB wrap boundary.
        uint32_t t = 0;
        while (t < chunk_tiles) {
            const uint32_t rem = chunk_tiles - t;
            const uint32_t max_contig = 8u - cb_s_slot;
            uint32_t nt = (rem < max_contig) ? rem : max_contig;
            if (nt > 4u) {
                nt = 4u;
            }
            cb_s.wait_front(nt * K);
            tile_regs_acquire();

            copy_init(cb_w_id);
            for (uint32_t j = 0; j < nt; ++j) {
                copy_tile(cb_w_id, K, j);
            }

            mul_init(cb_s_id, cb_w_id);
            for (uint32_t j = 0; j < nt; ++j) {
                const uint32_t base = j * K;
                for (uint32_t k = 0; k < K; ++k) {
                    mul_tiles(cb_s_id, cb_w_id, base + k, k, j);
                }
            }

            if constexpr (apply_silu) {
                for (uint32_t j = 0; j < nt; ++j) {
                    ct2_dw_sfpu::fast_silu_tile(j);
                }
            }

            tile_regs_commit();
            tile_regs_wait();
            cb_out.reserve_back(nt);
            for (uint32_t j = 0; j < nt; ++j) {
                pack_tile(j, cb_out_id);
            }
            cb_out.push_back(nt);
            tile_regs_release();

            cb_s.pop_front(nt * K);
            cb_s_slot = (cb_s_slot + nt) & 7u;
            t += nt;
        }
    }
    if (prev_tc != 0xFFFFFFFFu) {
        cb_w.pop_front(K + 1);
    }
}
