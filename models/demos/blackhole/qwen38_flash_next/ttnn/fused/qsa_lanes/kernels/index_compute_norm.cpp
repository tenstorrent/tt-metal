// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes index program, norm core compute (fp32 dest): rms_norm of the index query rows; the lanes' pooled keys as
// one matmul over all window tile rows (a row's other tiles add exact zeros); rms_norm of the pooled rows. Compile-time
// args: 0 window tile rows.
#include "../../qsa_block/kernels/rms_norm_mirror.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "index_lanes.h"

using namespace index_verify;

void kernel_main() {
    constexpr uint32_t depth = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(cb_x, cb_x, cb_xmm2);
    rms_norm_rows<head_tiles, 128, cb_x, cb_scaler, cb_eps, cb_gamma_q, cb_xmm2, cb_ex2, cb_ex2pe, cb_fusion, cb_nq>(1);

    cb_wait_front(cb_sel, depth);
    cb_wait_front(cb_win, depth * head_tiles);
    reconfig_data_format<SrcOrder::Reverse>(cb_sel, cb_win);
    matmul_init(cb_sel, cb_win);
    pack_reconfig_data_format(cb_pooled);
    cb_reserve_back(cb_pooled, head_tiles);
    for (uint32_t n = 0; n < head_tiles; ++n) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < depth; ++k) {
            matmul_tiles(cb_sel, cb_win, k, k * head_tiles + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_pooled);
        tile_regs_release();
    }
    cb_push_back(cb_pooled, head_tiles);
    cb_pop_front(cb_win, depth * head_tiles);
    cb_pop_front(cb_sel, depth);

    rms_norm_rows<
        head_tiles,
        128,
        cb_pooled,
        cb_scaler,
        cb_eps,
        cb_gamma_k,
        cb_xmm2,
        cb_ex2,
        cb_ex2pe,
        cb_fusion,
        cb_nk>(1);
}
