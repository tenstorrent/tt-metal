// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused expert attention: compute. Core = kv head h, RQ of its 4 query tile rows (2 q heads x 64 rows), key chunk c.
// Partial, per query tile row over the core's KC key tiles:
//   s = q @ K^T + mask ;  m = rowmax(s) ;  P = exp(scale * (s - m)) ;  l = rowsum(P) ;  O = P @ V   (O unnormalized)
// Combine (the block's combiner cores, one per (query tile row, NJ output tiles)), over the C chunks:
//   M = max_c m_c ;  a_c = exp(scale * (m_c - M)) ;  out = sum_c(a_c * O_c) / sum_c(a_c * l_c)
// The sums over chunks use the FPU's ELWMUL, which accumulates into DST (Dst += A * B; DST is zero after each pack).
// Compile-time args: KC, Ht, C, NJ, scale (fp32 bits), RQ, exp_approx (bit 0 partials, bit 1 combine).
// Runtime args: is_combiner
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t BLK = 4;  // fp32 DST holds 4 tiles

// exp(scale * t): fast approximate (scale folded into the init) or exact (scale as a bf16 argument)
template <bool EXA, uint32_t scale_f32>
FORCE_INLINE void exp_init() {
    exp_tile_init<EXA, scale_f32>();
}

template <bool EXA, uint32_t scale_f32>
FORCE_INLINE void exp_scaled(uint32_t t, VectorMode vm = VectorMode::RC) {
    if constexpr (EXA) {
        exp_tile<true, true>(t, vm);
    } else {
        exp_tile<false, true>(t, vm, scale_f32 >> 16);
    }
}

template <uint32_t KC, uint32_t Ht, uint32_t RQ, uint32_t scale_f32, bool EXA>
FORCE_INLINE void partial() {
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_mask = 3, cb_ones = 4, cb_zero = 5;
    constexpr uint32_t cb_o = 16, cb_mo = 17, cb_lo = 18, cb_s = 24, cb_m = 25, cb_p = 26;
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_mask, RQ * KC);
    cb_wait_front(cb_k, KC * Ht);
    cb_wait_front(cb_q, RQ * Ht);
    for (uint32_t r = 0; r < RQ; ++r) {
        // s = q @ K^T + mask
        cb_reserve_back(cb_s, KC);
        for (uint32_t k0 = 0; k0 < KC; k0 += BLK) {
            const uint32_t n = (KC - k0 < BLK) ? KC - k0 : BLK;
            tile_regs_acquire();
            reconfig_data_format(cb_k, cb_q);  // K / V may be bf8, the mask bf4 (matmul: in1 -> SrcA, in0 -> SrcB)
            matmul_init(cb_q, cb_k, 1);
            for (uint32_t t = 0; t < n; ++t) {
                for (uint32_t j = 0; j < Ht; ++j) {
                    matmul_tiles(cb_q, cb_k, r * Ht + j, (k0 + t) * Ht + j, t);
                }
            }
            reconfig_data_format(cb_zero, cb_mask);
            add_tiles_init(cb_zero, cb_mask, true);
            for (uint32_t t = 0; t < n; ++t) {
                add_tiles(cb_zero, cb_mask, 0, r * KC + k0 + t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < n; ++t) {
                pack_tile(t, cb_s);
            }
            tile_regs_release();
        }
        cb_push_back(cb_s, KC);
        cb_wait_front(cb_s, KC);
        reconfig_data_format(cb_s, cb_ones);

        // m = rowmax(s)
        cb_reserve_back(cb_m, 1);
        cb_reserve_back(cb_mo, 1);
        tile_regs_acquire();
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, cb_m);
        for (uint32_t kt = 0; kt < KC; ++kt) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_ones, kt, 0, 0);
        }
        reduce_uninit();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_m);
        pack_tile(0, cb_mo);
        tile_regs_release();
        cb_push_back(cb_m, 1);
        cb_push_back(cb_mo, 1);
        cb_wait_front(cb_m, 1);

        // P = exp(scale * (s - m))
        cb_reserve_back(cb_p, KC);
        sub_bcast_cols_init_short(cb_s, cb_m);
        exp_init<EXA, scale_f32>();
        for (uint32_t k0 = 0; k0 < KC; k0 += BLK) {
            const uint32_t n = (KC - k0 < BLK) ? KC - k0 : BLK;
            tile_regs_acquire();
            for (uint32_t t = 0; t < n; ++t) {
                sub_tiles_bcast_cols(cb_s, cb_m, k0 + t, 0, t);
                exp_scaled<EXA, scale_f32>(t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < n; ++t) {
                pack_tile(t, cb_p);
            }
            tile_regs_release();
        }
        cb_push_back(cb_p, KC);
        cb_pop_front(cb_s, KC);
        cb_pop_front(cb_m, 1);
        cb_wait_front(cb_p, KC);

        // l = rowsum(P)
        cb_reserve_back(cb_lo, 1);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, cb_lo);
        for (uint32_t kt = 0; kt < KC; ++kt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_ones, kt, 0, 0);
        }
        reduce_uninit();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_lo);
        tile_regs_release();
        cb_push_back(cb_lo, 1);

        // O = P @ V
        if (r == 0) {
            cb_wait_front(cb_v, KC * Ht);
        }
        for (uint32_t j0 = 0; j0 < Ht; j0 += BLK) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_v);
            matmul_init(cb_p, cb_v, 0);
            for (uint32_t t = 0; t < BLK; ++t) {
                for (uint32_t kt = 0; kt < KC; ++kt) {
                    matmul_tiles(cb_p, cb_v, kt, kt * Ht + j0 + t, t);
                }
            }
            tile_regs_commit();
            cb_reserve_back(cb_o, BLK);
            tile_regs_wait();
            pack_reconfig_data_format(cb_o);  // partial O travels as bf8
            for (uint32_t t = 0; t < BLK; ++t) {
                pack_tile(t, cb_o);
            }
            pack_reconfig_data_format(cb_s);
            tile_regs_release();
            cb_push_back(cb_o, BLK);
        }
        cb_pop_front(cb_p, KC);
    }
    cb_pop_front(cb_q, RQ * Ht);
    cb_pop_front(cb_k, KC * Ht);
    cb_pop_front(cb_v, KC * Ht);
    cb_pop_front(cb_mask, RQ * KC);
}

template <uint32_t C, uint32_t NJ, uint32_t scale_f32, bool EXA>
FORCE_INLINE void combine() {
    constexpr uint32_t cb_m = 6, cb_l = 7, cb_o = 8, cb_out = 19, cb_mx = 27, cb_t = 28, cb_rl = 29;
    cb_wait_front(cb_m, C);
    cb_wait_front(cb_l, C);

    // M = max_c m_c (column vectors: column 0 lives in faces 0 and 2)
    cb_reserve_back(cb_mx, 1);
    tile_regs_acquire();
    copy_tile_init(cb_m);
    binary_max_tile_init();
    copy_tile(cb_m, 0, 0);
    for (uint32_t c = 1; c < C; ++c) {
        copy_tile(cb_m, c, 1);
        binary_max_tile(0, 1, 0, VectorMode::C);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_mx);
    tile_regs_release();
    cb_push_back(cb_mx, 1);
    cb_wait_front(cb_mx, 1);

    // a_c = exp(scale * (m_c - M)), in place of m_c (the C-tile ring comes back round in chunk order)
    sub_tiles_init(cb_m, cb_mx);
    exp_init<EXA, scale_f32>();
    for (uint32_t c = 0; c < C; ++c) {
        tile_regs_acquire();
        sub_tiles(cb_m, cb_mx, 0, 0, 0);
        exp_scaled<EXA, scale_f32>(0, VectorMode::C);
        tile_regs_commit();
        cb_pop_front(cb_m, 1);
        cb_reserve_back(cb_m, 1);
        tile_regs_wait();
        pack_tile(0, cb_m);
        tile_regs_release();
        cb_push_back(cb_m, 1);
    }
    cb_wait_front(cb_m, C);

    // 1 / sum_c a_c * l_c
    cb_reserve_back(cb_rl, 1);
    tile_regs_acquire();
    mul_tiles_init(cb_l, cb_m);
    for (uint32_t c = 0; c < C; ++c) {
        mul_tiles(cb_l, cb_m, c, c, 0);
    }
    recip_tile_init();
    recip_tile(0, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rl);
    tile_regs_release();
    cb_push_back(cb_rl, 1);

    // t_j = sum_c a_c * O_c,j   (a_c broadcast along columns)
    cb_wait_front(cb_o, C * NJ);
    cb_reserve_back(cb_t, NJ);
    reconfig_data_format(cb_o, cb_m);  // partial O is bf8
    mul_bcast_cols_init_short(cb_o, cb_m);
    for (uint32_t j = 0; j < NJ; ++j) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < C; ++c) {
            mul_tiles_bcast_cols(cb_o, cb_m, c * NJ + j, c, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_t);
        tile_regs_release();
    }
    cb_push_back(cb_t, NJ);

    // out_j = t_j / l
    cb_wait_front(cb_t, NJ);
    cb_wait_front(cb_rl, 1);
    reconfig_data_format(cb_t, cb_rl);
    mul_bcast_cols_init_short(cb_t, cb_rl);
    pack_reconfig_data_format(cb_out);  // bf16, or bf8 for the next matmul
    for (uint32_t j = 0; j < NJ; ++j) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_t, cb_rl, j, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_m, C);
    cb_pop_front(cb_l, C);
    cb_pop_front(cb_o, C * NJ);
    cb_pop_front(cb_mx, 1);
    cb_pop_front(cb_rl, 1);
    cb_pop_front(cb_t, NJ);
}

void kernel_main() {
    constexpr uint32_t KC = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr uint32_t NJ = get_compile_time_arg_val(3);
    constexpr uint32_t scale_f32 = get_compile_time_arg_val(4);
    constexpr uint32_t RQ = get_compile_time_arg_val(5);
    constexpr bool EXA = get_compile_time_arg_val(6) & 1;           // fast approximate exp: partials
    constexpr bool EXA_C = (get_compile_time_arg_val(6) >> 1) & 1;  // and combine
    const uint32_t is_combiner = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 24);
    partial<KC, Ht, RQ, scale_f32, EXA>();

    if (is_combiner) {
        reconfig_data_format(6, 6);
        combine<C, NJ, scale_f32, EXA_C>();
    }
}
