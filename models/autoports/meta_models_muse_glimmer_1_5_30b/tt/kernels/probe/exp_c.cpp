// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Probe: exp(a + b) of the attention (decode/attend.hpp) on N tiles of 16 rows, a in rows 0-7 and b in rows 8-15; V 1: LLK's exp on the sum.
// The cycles of 4 tiles, REP times, are taken on the first tile's sums.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/attend.hpp"
constexpr uint32_t V = get_compile_time_arg_val(0), N = get_compile_time_arg_val(1), REP = 64;
void apply() {
    if constexpr (V == 1) {
        attn::sfpi_init();
        attn::fold(0);
        exp_tile_init<false>();
        exp_tile<false, false, InputClamping::ClampToNegative, 4>(0, VectorMode::R);
    } else {
        attn::exp_init();
        attn::exp_halves(0);
        attn::exp_done();
    }
}
void kernel_main() {
    const uint32_t res = get_arg_val<uint32_t>(0);
    constexpr uint32_t A = 0, O = 1;
    compute_kernel_hw_startup(A, O);
    copy_init(A);
    cb_reserve_back(A, N);
    cb_push_back(A, N);
    cb_wait_front(A, N);
    cb_reserve_back(O, N);
    for (uint32_t t = 0; t < N; ++t) {
        tile_regs_acquire();
        copy_tile(A, t, 0);
        apply();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, O);
        tile_regs_release();
    }
    cb_push_back(O, N);
    tile_regs_acquire();
    if constexpr (V == 1) {
        exp_tile_init<false>();
    } else {
        attn::exp_init();
    }
    MATH(({ tensix_sync(); reinterpret_cast<volatile uint32_t*>(res)[0] = (uint32_t)ckernel::read_wall_clock(); }));
    for (uint32_t r = 0; r < REP; ++r) {
        for (uint32_t i = 0; i < 4; ++i) {
            if constexpr (V == 1) {
                exp_tile<false, false, InputClamping::ClampToNegative, 4>(i, VectorMode::R);
            } else {
                attn::exp_halves(i);
            }
        }
    }
    MATH(({ tensix_sync(); reinterpret_cast<volatile uint32_t*>(res)[1] = (uint32_t)ckernel::read_wall_clock(); }));
    attn::exp_done();
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}
