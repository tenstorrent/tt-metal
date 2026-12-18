// SPDX-License-Identifier: Apache-2.0
// Prefill gate|down split, compute: per tile row, the NG gate tiles fp32 -> fp32 (exact: unpacked to DEST as fp32)
// and the NX latent-x tiles fp32 -> bf16 (PF_ROUND=1: rounded to 1+6 mantissa bits first, the exact LoFi operand).
// CT: cb_in, cb_g, cb_x, NG, NX (NG, NX <= 8, NX even). RT: n_tr.
#include <cstdint>
#ifndef PF_ROUND
#define PF_ROUND 0
#endif
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#ifdef TRISC_MATH
#include "../../fused/kernels/sfpu_round.h"
#endif

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = get_compile_time_arg_val(2);
    constexpr uint32_t NG = get_compile_time_arg_val(3);
    constexpr uint32_t NX = get_compile_time_arg_val(4);
    constexpr uint32_t NT = NG + NX;
    const uint32_t n_tr = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_in, cb_g);
    copy_init(cb_in);
#if PF_ROUND
    MATH((ncf_sfpu::round_srcb_init()));
#endif
    for (uint32_t tr = 0; tr < n_tr; ++tr) {
        cb_wait_front(cb_in, NT);
        // gate tiles, fp32 through
        cb_reserve_back(cb_g, NG);
        pack_reconfig_data_format(cb_g);
        for (uint32_t j0 = 0; j0 < NG; j0 += 4) {
            const uint32_t nb = NG - j0 < 4 ? NG - j0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < nb; ++j) {
                copy_tile(cb_in, j0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nb; ++j) {
                pack_tile<true>(j, cb_g, j0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_g, NG);
        // latent x tiles -> bf16
        cb_reserve_back(cb_x, NX);
        pack_reconfig_data_format(cb_x);
        for (uint32_t j0 = 0; j0 < NX; j0 += 2) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; ++j) {
                copy_tile(cb_in, NG + j0 + j, j);
#if PF_ROUND
                MATH((_llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_round_srcb<8>, j, VectorMode::RC)));
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 2; ++j) {
                pack_tile<true>(j, cb_x, j0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_x, NX);
        cb_pop_front(cb_in, NT);
    }
}
