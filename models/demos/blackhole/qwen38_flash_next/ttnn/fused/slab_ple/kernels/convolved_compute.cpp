// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Convolved rows, compute: per four tiles the taps' shifted rows accumulate in cb_sum; then silu, + gated, + residual.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                   tile_rows = get_named_compile_time_arg_val("tile_rows"),
                   taps = get_named_compile_time_arg_val("taps");
constexpr uint32_t cb_residual = 0, cb_gated = 1, cb_rows = 2, cb_before = 3, cb_taps = 4, cb_shift = 5, cb_sum = 6,
                   cb_out = 16;
constexpr uint32_t W = 4;
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    CircularBuffer residual(cb_residual), gated(cb_gated), rows(cb_rows), before(cb_before), tap(cb_taps),
        shift(cb_shift), sum(cb_sum), out(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_shift, cb_rows, cb_sum);
    shift.wait_front(2 * (taps - 1));
    for (uint32_t u = first; u < end; ++u) {
        if (u == first || u % tile_rows == 0) {
            if (u != first) {
                tap.pop_front(taps * hidden);
            }
            tap.wait_front(taps * hidden);
        }
        residual.wait_front(hidden);
        gated.wait_front(hidden);
        rows.wait_front(hidden);
        before.wait_front(hidden);
        for (uint32_t i = 0; i < hidden; i += W) {
            pack_reconfig_data_format(cb_sum);
            sum.reserve_back(W);
            for (uint32_t k = 0; k < taps; ++k) {
                tile_regs_acquire();
                if (k + 1 < taps) {
                    reconfig_data_format<SrcOrder::Reverse>(cb_shift, cb_rows);
                    matmul_block_init(cb_shift, cb_rows, 0, W, 1, 1);
                    matmul_block(cb_shift, cb_rows, 2 * k, i, 0, false, W, 1, 1);
                    matmul_block(cb_shift, cb_before, 2 * k + 1, i, 0, false, W, 1, 1);
                    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_taps);
                    for (uint32_t j = 0; j < W; ++j) {
                        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_taps, k * hidden + i + j, j);
                    }
                } else {  // the last tap reads the row itself
                    reconfig_data_format(cb_rows, cb_taps);
                    mul_init(cb_rows, cb_taps);
                    for (uint32_t j = 0; j < W; ++j) {
                        mul_tiles(cb_rows, cb_taps, i + j, k * hidden + i + j, j);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(k > 0);
                for (uint32_t j = 0; j < W; ++j) {
                    pack_tile<true>(j, cb_sum, j);
                }
                tile_regs_release();
            }
            pack_reconfig_l1_acc(0);
            sum.push_back(W);
            sum.wait_front(W);
            pack_reconfig_data_format(cb_out);
            reconfig_data_format_srca(cb_sum);
            copy_init(cb_sum);
            tile_regs_acquire();
            for (uint32_t j = 0; j < W; ++j) {
                copy_tile(cb_sum, j, j);
            }
            silu_tile_init();
            for (uint32_t j = 0; j < W; ++j) {
                silu_tile(j);
            }
            reconfig_data_format_srca(cb_gated);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gated);
            for (uint32_t j = 0; j < W; ++j) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gated, i + j, j);
            }
            for (uint32_t j = 0; j < W; ++j) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_residual, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            out.reserve_back(W);
            for (uint32_t j = 0; j < W; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            out.push_back(W);
            sum.pop_front(W);
        }
        residual.pop_front(hidden);
        gated.pop_front(hidden);
        rows.pop_front(hidden);
        before.pop_front(hidden);
    }
}
