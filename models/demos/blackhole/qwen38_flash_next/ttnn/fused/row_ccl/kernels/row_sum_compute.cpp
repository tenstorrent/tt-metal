// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The row reduce-scatter's sum (fp32 dest): for each page of a packed slot, the line_devices ranks' bf16 pages through
// DST as fp32, summed position-wise on the SFPU in rank order ((r0 + r1) + r2) + r3, packed bf16.
// Compile-time args: 0 line_devices (at most 4: one DST acquire holds 4 fp32 tiles), 1 input CB, 2 output CB,
// 3 pages per slot.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t line_devices = get_compile_time_arg_val(0);
constexpr uint32_t cb_in = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = get_compile_time_arg_val(2);
constexpr uint32_t pages_per_slot = get_compile_time_arg_val(3);
static_assert(line_devices >= 2 && line_devices <= 4, "one DST acquire holds the line's fp32 tiles");

void kernel_main() {
    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    CircularBuffer(cb_in).wait_front(line_devices * pages_per_slot);
    CircularBuffer(cb_out).reserve_back(pages_per_slot);
    for (uint32_t h = 0; h < pages_per_slot; ++h) {
        tile_regs_acquire();
        copy_init(cb_in);
        for (uint32_t q = 0; q < line_devices; ++q) {
            copy_tile(cb_in, q * pages_per_slot + h, q);
        }
        add_binary_tile_init();
        for (uint32_t q = 1; q < line_devices; ++q) {
            add_binary_tile(0, q, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    CircularBuffer(cb_out).push_back(pages_per_slot);
    CircularBuffer(cb_in).pop_front(line_devices * pages_per_slot);
}
