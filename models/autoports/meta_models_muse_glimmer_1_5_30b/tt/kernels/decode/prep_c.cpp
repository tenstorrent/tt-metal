// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Prep core compute: RMS norm + RoPE of the user's q heads and k in one pass, v / rms, sigmoid(g / rms); after the SDPA
// reduce: divide by the sum of exp, gate.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/reduce.hpp"
namespace {
constexpr VectorMode TOP = VectorMode::R;
constexpr uint32_t USERS = d::TWO ? 2 : 1;  // of this core, one after the other
FORCE_INLINE void take(uint32_t t) {
    cb_wait_front(t, 1);
    cb_pop_front(t, 1);
}
FORCE_INLINE void mul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o, TOP);
}
FORCE_INLINE void add(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o, TOP);
}
FORCE_INLINE void sub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o, TOP);
}
FORCE_INLINE void sum16(uint32_t t) {
    sfpu_row_sum_init();
    sfpu_row_sum_band_pair<0, 1>(t);
    sfpu_row_sum_band_pair<2, 3>(t);
}
FORCE_INLINE void begin_pack() {
    tile_regs_commit();
    tile_regs_wait();
}
FORCE_INLINE void copy_from(uint32_t cb) {  // all inputs are fp32, of 16 rows; the reduced sums of 32
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}
FORCE_INLINE void put(uint32_t cb, uint32_t from, uint32_t at) { pack_tile<true>(from, cb, at); }
}  // namespace
void kernel_main() {
    d::await_inputs();
    compute_kernel_hw_startup(d::P_IN, d::P_IN, d::P_NRM);
    copy_init(d::P_IN);
    // the position's cos / sin: angle addition
    cb_reserve_back(d::P_ROPE, 4 * USERS);
    for (uint32_t w = 0; w < USERS; ++w) {
        cb_wait_front(d::P_TAB, 8);
        for (uint32_t i = 0; i < 2; ++i) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {  // cos A, sin A, cos B, sin B
                copy_tile(d::P_TAB, 2 * k + i, k);
            }
            mul(0, 2, 4);
            mul(1, 3, 5);
            sub(4, 5, 4);
            mul(1, 2, 5);
            mul(0, 3, 6);
            add(5, 6, 5);
            begin_pack();
            put(d::P_ROPE, 4, 4 * w + i);
            put(d::P_ROPE, 5, 4 * w + 2 + i);
            tile_regs_release();
        }
        cb_pop_front(d::P_TAB, 8);
    }
    cb_push_back(d::P_ROPE, 4 * USERS);
    cb_wait_front(d::P_ROPE, 4 * USERS);
    cb_wait_front(d::P_SCALE, 1);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const bool global = (l < 32 ? GLOBAL_LO >> l : GLOBAL_HI >> (l - 32)) & 1;
        for (uint32_t w = 0; w < USERS; ++w) {
            take(d::T_PIN);
            cb_wait_front(d::P_INVX, w + 1);
            // 1 / sqrt(mean q^2 + eps rms(h)^2) (q is a function of the unnormalised h), times 3.87 / sqrt(128) in q's rows
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(d::P_IN, 12 * w + i, 1);
                mul(1, 1, i ? 1 : 0);
                if (i) {
                    add(0, 1, 0);
                }
            }
            sum16(0);
            copy_tile(d::P_INVX, w, 1);
            mul(1, 1, 1);
            recip_tile_init();
            recip_tile(1, TOP);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x3C000000);  // 1 / 128
            mul_unary_tile(1, 0x3727C5AC);  // 1e-5
            add(0, 1, 0);
            rsqrt_tile_init();
            rsqrt_tile(0, TOP);
            copy_tile(d::P_SCALE, 0, 1);
            mul(0, 1, 0);
            begin_pack();
            pack_reconfig_data_format(d::P_NRM);
            cb_reserve_back(d::P_NRM, 1);
            pack_tile(0, d::P_NRM);
            cb_push_back(d::P_NRM, 1);
            tile_regs_release();
            cb_wait_front(d::P_NRM, 1);
            cb_reserve_back(d::P_Q, 4);
            cb_reserve_back(d::P_KV, 8);
            for (uint32_t i = 0; i < 2; ++i) {  // dims (i, i + 2) rotate together
                tile_regs_acquire();
                copy_tile(d::P_IN, 12 * w + i, 0);
                copy_tile(d::P_IN, 12 * w + i + 2, 1);
                copy_tile(d::P_NRM, 0, 6);
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(0, 6, TOP);
                sfpu_mul_bcast_col(1, 6, TOP);
                if (!global) {
                    copy_tile(d::P_ROPE, 4 * w + i, 2);
                    copy_tile(d::P_ROPE, 4 * w + 2 + i, 3);
                    mul(0, 3, 4);
                    mul(1, 3, 5);
                    mul(0, 2, 0);
                    mul(1, 2, 1);
                    sub(0, 5, 0);
                    add(1, 4, 1);
                }
                begin_pack();
                pack_reconfig_data_format(d::P_Q);
                put(d::P_Q, 0, i);
                put(d::P_Q, 1, i + 2);
                pack_reconfig_data_format(d::P_KV);
                put(d::P_KV, 0, i);
                put(d::P_KV, 1, i + 2);
                tile_regs_release();
            }
            cb_pop_front(d::P_NRM, 1);
            tile_regs_acquire();
            copy_tile(d::P_INVX, w, 6);
            sfpu_mul_bcast_col_init();
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(d::P_IN, 12 * w + 8 + i, i);
                sfpu_mul_bcast_col(i, 6, TOP);
            }
            begin_pack();
            for (uint32_t i = 0; i < 4; ++i) {
                put(d::P_KV, i, 4 + i);
            }
            tile_regs_release();
            cb_push_back(d::P_Q, 4);
            cb_push_back(d::P_KV, 8);
        }
        for (uint32_t w = 0; w < USERS; ++w) {  // the gates: nothing waits for them yet
            tile_regs_acquire();
            copy_tile(d::P_INVX, w, 6);
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(d::P_IN, 12 * w + 4 + i, i);
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(i, 6, TOP);
                sigmoid_tile_init();
                sigmoid_tile<TOP>(i);
            }
            begin_pack();
            pack_reconfig_data_format(d::P_G);
            cb_reserve_back(d::P_G, 4);
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, d::P_G);
            }
            cb_push_back(d::P_G, 4);
            tile_regs_release();
        }
        cb_pop_front(d::P_INVX, USERS);
        for (uint32_t w = 0; w < USERS; ++w) {
            take(d::T_R2);
            cb_wait_front(d::P_G, 4);
            copy_from(d::P_R2);
            const d::Range r = d::range(l, d::position(get_arg_val<uint32_t>(0) + 16 * w));
            uint32_t groups = 0;
            for (uint32_t m = 0; m < 64; ++m) {
                groups |= (d::n_blocks(r, m) > 0) << m / 8;
            }
            tile_regs_acquire();
            strips::reduce(d::P_R2, 8 * w, d::P_S2, w, groups);
            strips::spread();
            copy_from(d::P_G);
            recip_tile_init();
            recip_tile(7, TOP);  // column 0: 1 / sum of exp
            for (uint32_t i = 0; i < 4; ++i) {
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(1 + i, 7, TOP);
                copy_tile(d::P_G, i, 5);
                mul(1 + i, 5, i);
            }
            begin_pack();
            pack_reconfig_data_format(d::P_OUT);
            cb_reserve_back(d::P_OUT, 4);
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, d::P_OUT);
            }
            cb_push_back(d::P_OUT, 4);
            tile_regs_release();
            cb_pop_front(d::P_G, 4);
            pack_reconfig_data_format(d::P_NRM);
        }
    }
}
