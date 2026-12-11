// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 matmul test kernel for the compare harness (pattern "matmul").
// Per core: an Mt x Nt block of output tiles; in0 streams one row of Kt tiles per step (c_0), in1 holds the
// whole Kt x Nt block (c_1, preloaded), out = c_16 in row-major tile order.
// Runtime args: [Mt, Kt, Nt]. Fidelity comes from the compute config (MATH_FIDELITY).

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t Mt = get_arg_val<uint32_t>(0);
    const uint32_t Kt = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in0);
    DataflowBuffer in1(cb_in1);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_init(cb_in0, cb_in1);

    in1.wait_front(Kt * Nt);
    for (uint32_t m = 0; m < Mt; ++m) {
        in0.wait_front(Kt);
        for (uint32_t n = 0; n < Nt; ++n) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(cb_in0, cb_in1, k, k * Nt + n, 0);
            }
            tile_regs_commit();
            out.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            out.push_back(1);
        }
        in0.pop_front(Kt);
    }
    in1.pop_front(Kt * Nt);
}
