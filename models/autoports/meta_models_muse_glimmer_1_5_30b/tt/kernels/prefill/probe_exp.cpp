// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// One core: the exp of score_exp.hpp over fp32 tiles in L1, SCT tiles per DEST section, as the attention uses it (tests/test_prefill_exp.py).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
constexpr uint32_t CB_X = 0, CB_TP = 1, CB_OUT = 2;
#include "score_exp.hpp"
void kernel_main() {
    [[maybe_unused]] volatile uint32_t* res = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0));
    compute_kernel_hw_startup(CB_X, CB_OUT);
    copy_init(CB_X);
    [[maybe_unused]] uint32_t cycles = 0;
    for (uint32_t t = 0; t < TILES; t += SCT) {
        if (t % 8 == 0) {  // another user of the macros in between, as gate_sigmoid and merge_heads are: its state must not matter
            // as before gate_sigmoid: the math thread's SFPU ops wait until the pack thread's exp is finished (packed() of compute.hpp)
            cb_reserve_back(CB_TP, 1); cb_push_back(CB_TP, 1); cb_wait_front(CB_TP, 1); cb_pop_front(CB_TP, 1);
            tile_regs_acquire();
            copy_tile(CB_X, t, 0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
            PACK((tensix_sync()));
            exp_init();
        }
        tile_regs_acquire();
        for (uint32_t i = 0; i < SCT; ++i) copy_tile(CB_X, t + i, i);
        tile_regs_commit();
        tile_regs_wait();
        PACK(({
            tensix_sync();
            const uint32_t t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
            cycles -= t0;
        }));
        exp_tiles(SCT);
        PACK(({
            tensix_sync();
            const uint32_t t1 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
            cycles += t1;
        }));
        for (uint32_t i = 0; i < SCT; ++i) pack_tile<true>(i, CB_OUT, t + i);
        tile_regs_release();
    }
    PACK((res[0] = cycles));
}
