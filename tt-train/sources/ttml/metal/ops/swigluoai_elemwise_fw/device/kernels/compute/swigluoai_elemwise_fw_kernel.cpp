// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The swigluoai activation of two [.,I] tensors, gate and up, tile by tile.
// Per-block math in swigluoai_fw_compute.hpp.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "tt-train/sources/ttml/metal/common/swigluoai_fw_compute.hpp"

constexpr uint32_t num_rows_per_core = get_compile_time_arg_val(0);
constexpr uint32_t block_size = get_compile_time_arg_val(1);
constexpr uint32_t Wt = get_compile_time_arg_val(2);
constexpr uint32_t alpha_bits = get_compile_time_arg_val(3);
constexpr uint32_t limit_bits = get_compile_time_arg_val(4);

constexpr uint32_t cb_gate = tt::CBIndex::c_0;
constexpr uint32_t cb_up = tt::CBIndex::c_1;
constexpr uint32_t cb_output = tt::CBIndex::c_2;

// The activation's two numbers, as swigluoai_fw_tile reads them.
struct Constants {
    static constexpr float alpha = __builtin_bit_cast(float, alpha_bits);
    static constexpr float limit = __builtin_bit_cast(float, limit_bits);
};

void kernel_main() {
    compute_kernel_hw_startup(cb_gate, cb_up, cb_output);
    copy_init(cb_gate);

    for (uint32_t row = 0; row < num_rows_per_core; ++row) {
        for (uint32_t col = 0; col < Wt; col += block_size) {
            cb_wait_front(cb_gate, block_size);
            cb_wait_front(cb_up, block_size);

            swigluoai_fw_block<Constants, cb_gate, cb_up, cb_output, block_size>();

            cb_pop_front(cb_gate, block_size);
            cb_pop_front(cb_up, block_size);
        }
    }
}
