// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab MoE reduce, compute: per unit tilize the R x W expert row segment and multiply by the 32 x R score matrix, plus
// the diagonal gate tile times the shared partial.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_rm = get_named_compile_time_arg_val("cb_rm");
    constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("cb_ctl");
    constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_shared = get_named_compile_time_arg_val("cb_shared");
    constexpr uint32_t W = get_named_compile_time_arg_val("width");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t sub = 4;
    CircularBuffer ctl(cb_ctl), rm(cb_rm), rows(cb_rows), scores(cb_scores), out(cb_out), shared(cb_shared);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_scores, cb_rows, cb_out);
    for (uint32_t u = 0; u < units; ++u) {
        ctl.wait_front(1);
        const uint32_t r_tiles = ctl.read_tile_value(0, 0);
        ctl.pop_front(1);
        rm.wait_front(top_k * W);
        rows.reserve_back(top_k * W);
        reconfig_data_format_srca(cb_rm);
        pack_reconfig_data_format(cb_rows);
        tilize_init(cb_rm, W, cb_rows);
        for (uint32_t r = 0; r < r_tiles; ++r) {
            tilize_block(cb_rm, W, cb_rows, r * W, r * W);
        }
        tilize_uninit(cb_rm, cb_rows);
        rows.push_back(top_k * W);
        rm.pop_front(top_k * W);
        rows.wait_front(top_k * W);
        scores.wait_front(top_k + 1);
        shared.wait_front(W);
        reconfig_data_format<SrcOrder::Reverse>(cb_scores, cb_rows);
        pack_reconfig_data_format(cb_out);
        matmul_block_init(cb_scores, cb_rows, 0, sub, 1, top_k);
        for (uint32_t w = 0; w < W; w += sub) {
            tile_regs_acquire();
            for (uint32_t r = 0; r < r_tiles; ++r) {
                matmul_block(cb_scores, cb_rows, r, r * W + w, 0, false, sub, 1, top_k);
            }
            matmul_block(cb_scores, cb_shared, top_k, w, 0, false, sub, 1, top_k);
            tile_regs_commit();
            tile_regs_wait();
            out.reserve_back(sub);
            for (uint32_t i = 0; i < sub; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            out.push_back(sub);
        }
        rows.pop_front(top_k * W);
        scores.pop_front(top_k + 1);
        shared.pop_front(W);
    }
}
