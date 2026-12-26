// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_verify, norm core compute (fp32 dest): rms_norm of the index query tile row; the pooled keys as the verify's
// pool-select matmul (select [32, 64] x window [64, 128]: per output tile both K tiles accumulated in DEST, as
// ttnn.matmul under HiFi4 and fp32 dest), packed bf16; rms_norm of the pooled rows.

#include "rms_norm_mirror.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "index_verify_cbs.h"

using namespace index_verify;

void kernel_main() {
    compute_kernel_hw_startup(cb_x, cb_x, cb_xmm2);
    rms_norm_rows<head_tiles, 128, cb_x, cb_scaler, cb_eps, cb_gamma_q, cb_xmm2, cb_ex2, cb_ex2pe, cb_fusion, cb_nq>(1);

    CircularBuffer(cb_sel).wait_front(select_tiles);
    CircularBuffer(cb_win).wait_front(window_tiles);
    reconfig_data_format<SrcOrder::Reverse>(cb_sel, cb_win);
    matmul_init(cb_sel, cb_win);
    pack_reconfig_data_format(cb_pooled);
    CircularBuffer(cb_pooled).reserve_back(head_tiles);
    for (uint32_t n = 0; n < head_tiles; ++n) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < select_tiles; ++k) {
            matmul_tiles(cb_sel, cb_win, k, k * head_tiles + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_pooled);
        tile_regs_release();
    }
    CircularBuffer(cb_pooled).push_back(head_tiles);
    CircularBuffer(cb_win).pop_front(window_tiles);
    CircularBuffer(cb_sel).pop_front(select_tiles);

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
