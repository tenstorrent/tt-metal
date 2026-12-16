// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

// One-tile ELWMUL, out = in0 * in1, at the kernel's MATH_FIDELITY.
void kernel_main() {
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);
    binary_tiles_init<true, EltwiseBinaryType::ELWMUL>(dfb::in0, dfb::in1);

    dfb_out.reserve_back(1);
    dfb_in0.wait_front(1);
    dfb_in1.wait_front(1);
    tile_regs_acquire();
    mul_tiles(dfb::in0, dfb::in1, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, dfb::out);
    tile_regs_release();
    dfb_in0.pop_front(1);
    dfb_in1.pop_front(1);
    dfb_out.push_back(1);
}
