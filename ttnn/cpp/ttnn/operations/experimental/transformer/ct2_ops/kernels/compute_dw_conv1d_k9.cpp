// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Batched half-column compute for ct2_dw_conv1d_k9_silu (fp32_dest_acc_en=false, 8 DST regs):
// - Phase A: ONE matmul_init per 7-tile half-unit -> produces all 7*8=56 shifted tiles into cb_sh.
// - Phase B: Computes ALL 7 output tiles in ONE single tile_regs_acquire() (dst[0..6]) with
//   ONE copy_init, ONE mul_init(col,w), ONE mul_init(sh,w), ONE silu_init, and ONE pack burst!

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ct2_fast_silu_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut8si(0.3828125f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut8si(0.1015625f, 0.28125f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut8si(0.0f, 0.4921875f);
}

template <int ITERATIONS = 8>
inline void calculate_ct2_fast_silu() {
    sfpi::vLut8si si0 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut8si si1 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut8si si2 = sfpi::l_reg[sfpi::LRegs::LReg2];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat v = x * 0.5f;
        sfpi::dst_reg[0] = x * sfpi::lut(v, si0, si1, si2) + v;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = si0;
    sfpi::l_reg[sfpi::LRegs::LReg1] = si1;
    sfpi::l_reg[sfpi::LRegs::LReg2] = si2;
}
}  // namespace ckernel::sfpu
#endif

FORCE_INLINE void ct2_fast_silu_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::sigmoid>(sfpu::ct2_fast_silu_init));
}

FORCE_INLINE void ct2_fast_silu_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        false,
        calculate_ct2_fast_silu,
        (8),
        idst,
        VectorMode::RC));
}

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t Ht       = get_compile_time_arg_val(0);  // 14
    constexpr uint32_t Ht_half  = get_compile_time_arg_val(1);  // 7
    constexpr uint32_t Ht_in    = get_compile_time_arg_val(2);  // 8
    constexpr uint32_t OUT_BFP8 = get_compile_time_arg_val(3);  // 0 or 1
    constexpr uint32_t Ct       = get_compile_time_arg_val(4);  // 24

    constexpr uint32_t cb_col = 0;
    constexpr uint32_t cb_w   = 1;
    constexpr uint32_t cb_b   = 2;
    constexpr uint32_t cb_P   = 3;
    constexpr uint32_t cb_sh  = 4;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t n_halves = (Ht > Ht_half) ? 2u : 1u;
    constexpr uint32_t blk_max  = (Ht_half < 7u) ? Ht_half : 7u;
    constexpr uint32_t sh_cap   = blk_max * 8u;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_P, cb_col, cb_sh);
    ct2_fast_silu_tile_init();
    cb_wait_front(cb_P, 16);

    uint32_t last_c_tile = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < unit_count; ++i) {
        const uint32_t u = unit_start + i;
        const uint32_t half = (n_halves == 2) ? (u & 1u) : 0u;
        const uint32_t bc = (n_halves == 2) ? (u >> 1u) : u;
        const uint32_t c_tile = bc % Ct;
        const uint32_t t_start = half * Ht_half;
        const uint32_t h_len = (half == 0) ? Ht_half : (Ht - Ht_half);
        const uint32_t in_t0 = (half == 0) ? 0u : (Ht_half - 1u);

        if (c_tile != last_c_tile) {
            if (last_c_tile != 0xFFFFFFFFu) {
                cb_pop_front(cb_w, 9);
                cb_pop_front(cb_b, 1);
            }
            last_c_tile = c_tile;
            cb_wait_front(cb_w, 9);
            cb_wait_front(cb_b, 1);
        }
        cb_wait_front(cb_col, Ht_in);

        // Process in chunks of up to 7 tiles so all Phase B outputs fit in 8 DST regs.
        // Always reserve/push/pop cb_sh by sh_cap and cb_out by blk_max so CB pointers stay aligned!
        for (uint32_t base = 0; base < h_len; base += 7) {
            const uint32_t blk = (base + 7 <= h_len) ? 7u : (h_len - base);

            // Phase A: all shifted tiles for this block with ONE matmul_init
            if constexpr (OUT_BFP8 != 0) {
                if (i > 0u || base > 0u) {
                    pack_reconfig_data_format(cb_sh);
                }
            }
            cb_reserve_back(cb_sh, sh_cap);
            matmul_init(cb_P, cb_col);
            for (uint32_t k = 0; k < blk; ++k) {
                const uint32_t gt = t_start + base + k;
                const uint32_t loc = gt - in_t0;
                tile_regs_acquire();
                for (uint32_t j = 0; j < 4; ++j) {
                    matmul_tiles(cb_P, cb_col, 2 * j, loc, j);
                    if (gt > 0) {
                        matmul_tiles(cb_P, cb_col, 2 * j + 1, loc - 1, j);
                    }
                }
                for (uint32_t j = 0; j < 4; ++j) {
                    matmul_tiles(cb_P, cb_col, 8 + 2 * j, loc, 4 + j);
                    if (gt + 1 < Ht) {
                        matmul_tiles(cb_P, cb_col, 8 + 2 * j + 1, loc + 1, 4 + j);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < 8; ++j) {
                    pack_tile<true>(j, cb_sh, k * 8u + j);
                }
                tile_regs_release();
            }
            cb_push_back(cb_sh, sh_cap);

            // Phase B: ALL blk output tiles in ONE single tile_regs_acquire (dst[0..blk-1])!
            cb_wait_front(cb_sh, sh_cap);
            if constexpr (OUT_BFP8 != 0) {
                pack_reconfig_data_format(cb_out);
            }
            cb_reserve_back(cb_out, blk_max);
            tile_regs_acquire();

            copy_init(cb_b);
            for (uint32_t k = 0; k < blk; ++k) {
                copy_tile(cb_b, 0, k);
            }

            mul_init(cb_col, cb_w);
            for (uint32_t k = 0; k < blk; ++k) {
                const uint32_t loc = (t_start + base + k) - in_t0;
                mul_tiles(cb_col, cb_w, loc, 4, k);
            }

            // cb_sh and cb_col share Float16_b format: reuse mul_init(cb_col, cb_w) with ZERO re-init!
            for (uint32_t k = 0; k < blk; ++k) {
                const uint32_t sh_off = k * 8;
                for (uint32_t j = 0; j < 4; ++j) {
                    mul_tiles(cb_sh, cb_w, sh_off + j, j, k);
                }
                for (uint32_t j = 0; j < 4; ++j) {
                    mul_tiles(cb_sh, cb_w, sh_off + 4 + j, 5 + j, k);
                }
            }

            for (uint32_t k = 0; k < blk; ++k) {
                ct2_fast_silu_tile(k);
            }

            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < blk; ++k) {
                pack_tile<true>(k, cb_out, k);
            }
            tile_regs_release();
            cb_push_back(cb_out, blk_max);
            cb_pop_front(cb_sh, sh_cap);
        }

        cb_pop_front(cb_col, Ht_in);
    }
    if (last_c_tile != 0xFFFFFFFFu) {
        cb_pop_front(cb_w, 9);
        cb_pop_front(cb_b, 1);
    }
}
