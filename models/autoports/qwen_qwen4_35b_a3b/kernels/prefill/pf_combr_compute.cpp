// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine, row-major slabs (pf_combr.hpp): compute. DST full sync (8 fp32 tiles).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/compat/pin_compute.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_combr.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfcr;

void kernel_main() {
    const uint32_t nu = pfca::n(4);
    compute_kernel_hw_startup(CB_RM, CB_T);
    for (uint32_t u = 0; u < nu; u++) {
        // the previous unit left srcA configured for CB_SH (fp32, unpack to dest); tilize_init does not reconfigure
        // the unpacker's data format, so a core's second unit tilized bf16 rows as fp32 (garbage)
        reconfig_data_format_srca(CB_RM);
        tilize_init(CB_RM, CG, CB_T);
        for (uint32_t k = 0; k < K; k++) {
            cb_wait_front(CB_RM, CG);
            cb_reserve_back(CB_T, CG);
            tilize_block(CB_RM, CG, CB_T);
            cb_push_back(CB_T, CG);
            cb_pop_front(CB_RM, CG);
        }
        tilize_uninit(CB_RM, CB_T);
        cb_wait_front(CB_T, K * CG);
#if defined(PFC_SHG)
        cb_wait_front(CB_SH, 1);
#endif
        pack_reconfig_data_format(CB_O);
        for (uint32_t n = 0; n < CG; n++) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_T);
            copy_init(CB_T);
            for (uint32_t k = 0; k < 8; k++) {
                copy_tile(CB_T, k * CG + n, k);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(4, 5, 4);
            add_binary_tile(6, 7, 6);
            add_binary_tile(0, 2, 0);
            add_binary_tile(4, 6, 4);
            add_binary_tile(0, 4, 0);
#if defined(PFC_SHG)
            copy_init(CB_T);
            copy_tile(CB_T, 8 * CG + n, 1);  // the shared expert's tile
            reconfig_data_format_srca(CB_SH);
            copy_init(CB_SH);
            copy_tile(CB_SH, 0, 2);  // its gate (column 0)
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(1, 2, VectorMode::RC);
            add_binary_tile_init();
            add_binary_tile(1, 0, 0);
#else
            cb_wait_front(CB_SH, 1);
            reconfig_data_format_srca(CB_SH);
            copy_init(CB_SH);
            copy_tile(CB_SH, 0, 1);
            cb_pop_front(CB_SH, 1);
            add_binary_tile_init();
            add_binary_tile(1, 0, 0);
#endif
            tile_regs_commit();
            cb_reserve_back(CB_O, 1);
            tile_regs_wait();
            pack_tile(0, CB_O);
            tile_regs_release();
            cb_push_back(CB_O, 1);
        }
        cb_pop_front(CB_T, K * CG);
#if defined(PFC_SHG)
        cb_pop_front(CB_SH, 1);
#endif
        pack_reconfig_data_format(CB_T);
    }
}
