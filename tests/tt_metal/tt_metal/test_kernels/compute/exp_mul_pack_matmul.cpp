// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/exp_mul_pack.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

// Pipelined SyncHalf overlap test: TRISC_MATH runs FPU matmul_tiles under a
// single matmul_init while TRISC_PACK runs exp_mul_21f_pack_tile + pack_tile
// on the opposite DEST half.
void kernel_main() {
    constexpr uint32_t num_sections = get_compile_time_arg_val(0);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(1);

    constexpr uint32_t cb_a_id = tt::CBIndex::c_0;
    constexpr uint32_t cb_b_id = tt::CBIndex::c_1;
    constexpr uint32_t cb_out_exp_id = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_mul_id = tt::CBIndex::c_17;
    constexpr uint32_t dst_exp = 0U;
    constexpr uint32_t dst_mul = 1U;
    constexpr uint32_t out_per_section = 1U;

    CircularBuffer cb_a(cb_a_id);
    CircularBuffer cb_b(cb_b_id);
    CircularBuffer cb_out_exp(cb_out_exp_id);
    CircularBuffer cb_out_mul(cb_out_mul_id);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_id, cb_b_id, cb_out_exp_id);
    matmul_init(cb_a_id, cb_b_id);
    exp_mul_21f_pack_init<scale_bits>();

    cb_a.wait_front(num_sections);
    cb_b.wait_front(num_sections);

    for (uint32_t s = 0U; s < num_sections; ++s) {
        const uint32_t b_next = (s + 1U < num_sections) ? (s + 1U) : 0U;

        tile_regs_acquire();
        matmul_tiles(cb_a_id, cb_b_id, s, s, dst_exp);
        matmul_tiles(cb_a_id, cb_b_id, s, b_next, dst_mul);
        tile_regs_commit();

        tile_regs_wait();
        exp_mul_21f_pack_tile(dst_exp, dst_mul);
        cb_out_exp.reserve_back(out_per_section);
        cb_out_mul.reserve_back(out_per_section);
        pack_tile(dst_exp, cb_out_exp_id);
        pack_tile(dst_mul, cb_out_mul_id);
        cb_out_exp.push_back(out_per_section);
        cb_out_mul.push_back(out_per_section);
        tile_regs_release();
    }

    cb_a.pop_front(num_sections);
    cb_b.pop_front(num_sections);
}
