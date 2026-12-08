// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head collapse tail (DSV41_HEAD_COLLTAIL), compute: x = fp32(bf16(y)) (unary typecast fp32 -> bf16, which leaves the rounded value
// as masked fp32 in DST, so packing fp32 equals the stock bf16 round trip) and x * x (binary_ng SFPU mul_binary_tile): the LLK calls of the
// typecast / typecast / multiply programs of DSV41DeviceHead.forward.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xx = get_compile_time_arg_val(2);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(3);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(4);
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_x);
    CircularBuffer in(cb_in), x(cb_x), xx(cb_xx);
    for (uint32_t k = 0; k < nt; ++k) {
        in.wait_front(1);
        x.reserve_back(1);
        xx.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_in);
        copy_tile(cb_in, 0, 0);
        copy_tile(cb_in, 0, 1);
        typecast_tile_init<DF_IN, DF_OUT>();
        typecast_tile<DF_IN, DF_OUT>(0);
        typecast_tile<DF_IN, DF_OUT>(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x);
        pack_tile(1, cb_xx);
        tile_regs_release();
        x.push_back(1);
        xx.push_back(1);
        in.pop_front(1);
    }
}
