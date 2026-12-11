// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts (pf_xp.hpp): compute. fp32 DST, full sync (8 fp32 tiles per block).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_xp.hpp"

using namespace pfxp;

void kernel_main() {
#if defined(PFXP_DYN)  // items handed over one by one by the reader: (valid, slot, rt0, mb) pages
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_ACT);
    for (;;) {
        cb_wait_front(CB_IT, 1);
        const uint32_t valid = read_tile_value(CB_IT, 0, 0);
        const uint32_t mb = read_tile_value(CB_IT, 0, 3);
        cb_pop_front(CB_IT, 1);
        if (!valid) {
            break;
        }
#else
#if defined(PFXP_ITEMS_DRAM)
    cb_wait_front(CB_IT, 1);
    const uint32_t n_items = read_tile_value(CB_IT, 0, 0);
#else
    const uint32_t n_items = get_arg_val<uint32_t>(4);
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_ACT);
    for (uint32_t it = 0; it < n_items; it++) {
#if defined(PFXP_ITEMS_DRAM)
        const uint32_t mb = read_tile_value(CB_IT, 0, 1 + 3 * it + 2);
#else
        const uint32_t mb = get_arg_val<uint32_t>(ARG_ITEMS + 3 * it + 2);
#endif
#endif
        // GU + swiglu (PFXP_GU_STREAM: the reader pushes GU per K chunk and D per bank; the first row tile waits for
        // each as it needs it, the later rows find them all in L1; same math order, so bitwise equal)
#if !defined(PFXP_GU_STREAM)
        cb_wait_front(CB_W, KT * 8);
#endif
#if defined(PFXP_WACT)
        cb_wait_front(CB_WT, MB);
#endif
        cb_reserve_back(CB_ACT, MB * 4);
        pack_reconfig_data_format(CB_ACT);
        for (uint32_t r = 0; r < mb; r++) {
#if defined(PFXP_XRM)
            // the row tile's 64 x tiles: tilize the 4 row-major K chunks first (tilize uses DST)
            reconfig_data_format_srca(CB_W, CB_XRM);
            pack_reconfig_data_format(CB_X);
            tilize_init(CB_XRM, XC, CB_X);
            for (uint32_t c = 0; c < KT / XC; c++) {
                cb_wait_front(CB_XRM, XC);
                cb_reserve_back(CB_X, XC);
                tilize_block(CB_XRM, XC, CB_X);
                cb_push_back(CB_X, XC);
                cb_pop_front(CB_XRM, XC);
            }
            tilize_uninit(CB_XRM, CB_X);
            reconfig_data_format_srca(CB_XRM, CB_W);
            pack_reconfig_data_format(CB_ACT);
#endif
            tile_regs_acquire();
            matmul_block_init(CB_X, CB_W, 0, 8, 1, XC);
            for (uint32_t c = 0; c < KT / XC; c++) {
#if defined(PFXP_GU_STREAM)
                if (r == 0) {
                    cb_wait_front(CB_W, (c + 1) * XC * 8);
                }
#endif
                cb_wait_front(CB_X, XC);
                for (uint32_t k = 0; k < XC; k++) {
                    matmul_block(CB_X, CB_W, k, (c * XC + k) * 8, 0, 0, 8, 1, XC);
                }
                cb_pop_front(CB_X, XC);
            }
            silu_tile_init();
            for (uint32_t t = 0; t < 4; t++) {
                silu_tile(t);
            }
            mul_binary_tile_init();
            for (uint32_t t = 0; t < 4; t++) {
                mul_binary_tile(t, 4 + t, t);
            }
#if defined(PFXP_WACT)
            // routing weight on the activation rows (fp32 DST): (w act) @ D == w (act @ D)
            reconfig_data_format_srca(CB_W, CB_WT);
            copy_init(CB_WT);
            copy_tile(CB_WT, r, 4);
            mul_binary_tile_init();
            for (uint32_t t = 0; t < 4; t++) {
                mul_binary_tile(t, 4, t);
            }
            reconfig_data_format_srca(CB_WT, CB_W);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) {
                pack_tile(t, CB_ACT);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_W, KT * 8);
#if defined(PFXP_WACT)
        cb_pop_front(CB_WT, MB);
#endif
        cb_push_back(CB_ACT, MB * 4);
        // D
        cb_wait_front(CB_ACT, MB * 4);
#if !defined(PFXP_GU_STREAM)
        cb_wait_front(CB_DW, 4 * NT);
#endif
        pack_reconfig_data_format(CB_OUT);
#if defined(PFXP_WACT)
        // weighted activations: D in groups of 8 output tiles, packed untilized (512-B row segments)
        pack_untilize_dest_init<8, 8>(CB_OUT);
        matmul_block_init(CB_ACT, CB_DW, 0, 8, 1, 4);
        for (uint32_t r = 0; r < mb; r++) {
            for (uint32_t g = 0; g < 8; g++) {
#if defined(PFXP_GU_STREAM)
                if (r == 0) {
                    cb_wait_front(CB_DW, 32 * (g + 1));  // bank g: output columns 8g ..
                }
#endif
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) {
                    matmul_block(CB_ACT, CB_DW, r * 4 + k, k * NT + 8 * g, 0, 0, 8, 1, 4);
                }
                tile_regs_commit();
                cb_reserve_back(CB_OUT, 8);
                tile_regs_wait();
                pack_untilize_dest<8, 8>(CB_OUT, 1, 0);
                tile_regs_release();
                cb_push_back(CB_OUT, 8);
            }
        }
        pack_untilize_uninit(CB_OUT);
#elif defined(PFXP_RMOUT)
        cb_wait_front(CB_WT, MB);
        pack_untilize_dest_init<4, 4>(CB_OUT);
        for (uint32_t r = 0; r < mb; r++) {
            for (uint32_t g = 0; g < 16; g++) {
                const uint32_t n0 = 8 * (g / 2) + 4 * (g % 2);
#if defined(PFXP_GU_STREAM)
                if (r == 0) {
                    cb_wait_front(CB_DW, 32 * (g / 2 + 1));
                }
#endif
                tile_regs_acquire();
                matmul_block_init(CB_ACT, CB_DW, 0, 4, 1, 4);
                for (uint32_t k = 0; k < 4; k++) {
                    matmul_block(CB_ACT, CB_DW, r * 4 + k, k * NT + n0, 0, 0, 4, 1, 4);
                }
                reconfig_data_format_srca(CB_DW, CB_WT);
                copy_init(CB_WT);
                copy_tile(CB_WT, r, 4);
                mul_binary_tile_init();
                for (uint32_t t = 0; t < 4; t++) {
                    mul_binary_tile(t, 4, t);
                }
                reconfig_data_format_srca(CB_WT, CB_DW);
                tile_regs_commit();
                cb_reserve_back(CB_OUT, 4);
                tile_regs_wait();
                pack_untilize_dest<4, 4>(CB_OUT, 1, 0);
                tile_regs_release();
                cb_push_back(CB_OUT, 4);
            }
        }
        pack_untilize_uninit(CB_OUT);
        cb_pop_front(CB_WT, MB);
#else
        matmul_block_init(CB_ACT, CB_DW, 0, 8, 1, 4);
        for (uint32_t r = 0; r < mb; r++) {
            for (uint32_t b = 0; b < 8; b++) {
#if defined(PFXP_GU_STREAM)
                if (r == 0) {
                    cb_wait_front(CB_DW, 32 * (b + 1));
                }
#endif
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) {
                    matmul_block(CB_ACT, CB_DW, r * 4 + k, k * NT + 8 * b, 0, 0, 8, 1, 4);
                }
                tile_regs_commit();
                cb_reserve_back(CB_OUT, 8);
                tile_regs_wait();
                for (uint32_t n = 0; n < 8; n++) {
                    pack_tile(n, CB_OUT);
                }
                tile_regs_release();
                cb_push_back(CB_OUT, 8);
            }
        }
#endif
        cb_pop_front(CB_DW, 4 * NT);
        cb_pop_front(CB_ACT, MB * 4);
    }
#if defined(PFXP_ITEMS_DRAM) && !defined(PFXP_DYN)
    cb_pop_front(CB_IT, 1);
#endif
}
