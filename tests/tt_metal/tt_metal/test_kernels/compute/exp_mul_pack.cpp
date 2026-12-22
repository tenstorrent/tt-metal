// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/exp_mul_pack.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t num_batches = get_compile_time_arg_val(0);
    constexpr uint32_t batch_pairs = get_compile_time_arg_val(1);
    constexpr uint32_t dst_exp_start = get_compile_time_arg_val(2);
    constexpr uint32_t dst_mul_start = get_compile_time_arg_val(3);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(4);
    constexpr uint32_t use_single_tile_api = get_compile_time_arg_val(5);
    constexpr uint32_t guard_dst = get_compile_time_arg_val(6);
    constexpr uint32_t kNoGuardSlot = 8U;
    constexpr bool has_guard = guard_dst < kNoGuardSlot;

    constexpr uint32_t cb_x_id = tt::CBIndex::c_0;
    constexpr uint32_t cb_y_id = tt::CBIndex::c_1;
    constexpr uint32_t cb_out_exp_id = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_mul_id = tt::CBIndex::c_17;

    CircularBuffer cb_x(cb_x_id);
    CircularBuffer cb_y(cb_y_id);
    CircularBuffer cb_out_exp(cb_out_exp_id);
    CircularBuffer cb_out_mul(cb_out_mul_id);

    compute_kernel_hw_startup(cb_x_id, cb_y_id, cb_out_exp_id);
    copy_init(cb_x_id);
    if constexpr (scale_bits == 0x3F800000U) {
        exp_mul_21f_pack_init();
    } else {
        exp_mul_21f_pack_init<scale_bits>();
    }

    constexpr uint32_t out_per_batch = batch_pairs + (has_guard ? 1U : 0U);
    for (uint32_t batch = 0U; batch < num_batches; ++batch) {
        cb_x.wait_front(batch_pairs);
        cb_y.wait_front(batch_pairs);

        tile_regs_acquire();
        for (uint32_t i = 0U; i < batch_pairs; ++i) {
            copy_tile(cb_x_id, i, dst_exp_start + i);
            copy_tile(cb_y_id, i, dst_mul_start + i);
        }
        if constexpr (has_guard) {
            copy_tile(cb_y_id, 0U /*in_tile_index*/, guard_dst);
        }
        tile_regs_commit();

        tile_regs_wait();
        cb_out_exp.reserve_back(out_per_batch);
        cb_out_mul.reserve_back(out_per_batch);
        // Exercise the num_tiles == 0 early-return guard before mutating DEST.
        exp_mul_21f_pack_tiles(dst_exp_start, dst_mul_start, 0U /*num_tiles*/);
        if constexpr (use_single_tile_api != 0U) {
            // Interleave pack_tile between consecutive exp_mul_21f_pack_tile calls.
            for (uint32_t i = 0U; i < batch_pairs; ++i) {
                exp_mul_21f_pack_tile(dst_exp_start + i, dst_mul_start + i);
                pack_tile(dst_exp_start + i, cb_out_exp_id);
                pack_tile(dst_mul_start + i, cb_out_mul_id);
            }
        } else {
            exp_mul_21f_pack_tiles(dst_exp_start, dst_mul_start, batch_pairs);
            for (uint32_t i = 0U; i < batch_pairs; ++i) {
                pack_tile(dst_exp_start + i, cb_out_exp_id);
                pack_tile(dst_mul_start + i, cb_out_mul_id);
            }
        }
        if constexpr (has_guard) {
            pack_tile(guard_dst, cb_out_exp_id);
            pack_tile(guard_dst, cb_out_mul_id);
        }
        cb_out_exp.push_back(out_per_batch);
        cb_out_mul.push_back(out_per_batch);
        tile_regs_release();

        cb_x.pop_front(batch_pairs);
        cb_y.pop_front(batch_pairs);
    }
}
