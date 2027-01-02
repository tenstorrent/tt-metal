// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Accumulate one output chunk in FP32 DEST and pack it once.

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t first_unit = get_arg(args::first_unit);
    const uint32_t unit_stride = get_arg(args::unit_stride);
    const uint32_t total_units = get_arg(args::total_units);
    constexpr uint32_t tiles = get_arg(args::chunk_tiles);

    DataflowBuffer dfb_grad(dfb::grad);
    DataflowBuffer dfb_onehot(dfb::onehot);
    DataflowBuffer dfb_count(dfb::count);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::onehot, dfb::grad, dfb::out);
    matmul_init(dfb::onehot, dfb::grad);

    for (uint32_t u = first_unit; u < total_units; u += unit_stride) {
        dfb_count.wait_front(1);
#if defined(ARCH_BLACKHOLE)
        // The reader wrote the count through L1; make sure this core does not read a stale cached copy (#11816).
        asm volatile("fence");
#endif
        const uint32_t n = dfb_count.read_tile_value(0, 0);
        dfb_count.pop_front(1);

        tile_regs_acquire();
        for (uint32_t m = 0; m < n; ++m) {
            dfb_onehot.wait_front(1);
            dfb_grad.wait_front(tiles);
            for (uint32_t t = 0; t < tiles; ++t) {
                matmul_tiles(dfb::onehot, dfb::grad, 0, t, t);
            }
            dfb_onehot.pop_front(1);
            dfb_grad.pop_front(tiles);
        }
        tile_regs_commit();

        dfb_out.reserve_back(tiles);
        tile_regs_wait();
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile(t, dfb::out, t);
        }
        tile_regs_release();
        dfb_out.push_back(tiles);
    }
}
