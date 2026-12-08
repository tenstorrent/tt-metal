// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hidden taps concat (DSV41_SPEC_TAPCAT), compute: bf16(x) per tile (unary typecast fp32 -> bf16), the LLK call of the typecast program of
// SpecDecoder._hidden.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_o = get_compile_time_arg_val(1);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(2);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(3);
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_o);
    CircularBuffer in(cb_in), o(cb_o);
    for (uint32_t k = 0; k < nt; ++k) {
        in.wait_front(1);
        o.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_in);
        copy_tile(cb_in, 0, 0);
        typecast_tile_init<DF_IN, DF_OUT>();
        typecast_tile<DF_IN, DF_OUT>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_o);
        tile_regs_release();
        o.push_back(1);
        in.pop_front(1);
    }
}
