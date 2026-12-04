// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts (pf_xp.hpp): compute. fp32 DST; CB_INT unpacks to DST as fp32 (exact partial reload).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_xp.hpp"

using namespace pfxp;

void kernel_main() {
    const uint32_t n_items = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_INT);
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t mb = get_arg_val<uint32_t>(ARG_ITEMS + 3 * it + 2);
        cb_reserve_back(CB_ACT, MB * 4);
        for (uint32_t kb = 0; kb < KB; kb++) {
            cb_wait_front(CB_X, MB * KBT);
            cb_wait_front(CB_W, 64);
            for (uint32_t r = 0; r < mb; r++) {
                for (uint32_t p = 0; p < 2; p++) {
                    tile_regs_acquire();
                    if (kb > 0) {
                        reconfig_data_format_srca(CB_W, CB_INT);
                        copy_init(CB_INT);
                        cb_wait_front(CB_INT, 4);
                        for (uint32_t t = 0; t < 4; t++) {
                            copy_tile(CB_INT, t, t);
                        }
                        cb_pop_front(CB_INT, 4);
                        reconfig_data_format_srca(CB_INT, CB_W);
                    }
                    matmul_init(CB_X, CB_W, 0);
                    for (uint32_t t = 0; t < 4; t++) {
                        const uint32_t n = (t < 2 ? 0 : 4) + 2 * p + (t % 2);
                        for (uint32_t k = 0; k < KBT; k++) {
                            matmul_tiles(CB_X, CB_W, r * KBT + k, n * KBT + k, t);
                        }
                    }
                    if (kb + 1 < KB) {
                        tile_regs_commit();
                        cb_reserve_back(CB_INT, 4);
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_INT);
                        for (uint32_t t = 0; t < 4; t++) {
                            pack_tile(t, CB_INT);
                        }
                        tile_regs_release();
                        cb_push_back(CB_INT, 4);
                    } else {
                        silu_tile_init();
                        silu_tile(0);
                        silu_tile(1);
                        mul_binary_tile_init();
                        mul_binary_tile(0, 2, 0);
                        mul_binary_tile(1, 3, 1);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_ACT);
                        pack_tile(0, CB_ACT);
                        pack_tile(1, CB_ACT);
                        tile_regs_release();
                    }
                }
            }
            cb_pop_front(CB_X, MB * KBT);
            cb_pop_front(CB_W, 64);
        }
        cb_push_back(CB_ACT, MB * 4);
        // D: act [mb, 4] x 16 groups of [4 k, 4 n] bf8 tiles
        cb_wait_front(CB_ACT, MB * 4);
        reconfig_data_format(CB_DW, CB_ACT);
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t g = 0; g < 16; g++) {
            cb_wait_front(CB_DW, 16);
            for (uint32_t r = 0; r < mb; r++) {
                tile_regs_acquire();
                matmul_init(CB_ACT, CB_DW, 0);
                for (uint32_t n = 0; n < 4; n++) {
                    for (uint32_t k = 0; k < 4; k++) {
                        matmul_tiles(CB_ACT, CB_DW, r * 4 + k, k * 4 + n, n);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(CB_OUT, 4);
                tile_regs_wait();
                for (uint32_t n = 0; n < 4; n++) {
                    pack_tile(n, CB_OUT);
                }
                tile_regs_release();
                cb_push_back(CB_OUT, 4);
            }
            cb_pop_front(CB_DW, 16);
        }
        cb_pop_front(CB_ACT, MB * 4);
        reconfig_data_format(CB_W, CB_X);
    }
}
