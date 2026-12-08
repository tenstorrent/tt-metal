// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter markov step, fused add (DSV41_DRAFT_MADD), compute: c = a + b on the staged fp32 runs with the LLK sequence of
// ttnn.add on fp32 operands (binary_ng eltwise_binary_sfpu_no_bcast: both operands unpacked to fp32 DST, add_binary_tile
// with RNE rounding mode, fp32 DST), so every element is the stock sum bit for bit.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_c = get_compile_time_arg_val(2);
    compute_kernel_hw_startup(cb_a, cb_c);
    copy_init(cb_a);
    add_binary_tile_init();
    CircularBuffer a(cb_a), b(cb_b), c(cb_c);
    a.wait_front(1);
    b.wait_front(1);
    c.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_a);
    copy_tile(cb_a, 0, 0);
    reconfig_data_format_srca(cb_a, cb_b);
    copy_init(cb_b);
    copy_tile(cb_b, 0, 1);
    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
    reconfig_data_format_srca(cb_b, cb_a);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_c);
    tile_regs_release();
    c.push_back(1);
    a.pop_front(1);
    b.pop_front(1);
}
