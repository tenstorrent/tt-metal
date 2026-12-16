// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t in0_cb = dfb::in0;
    constexpr uint32_t in1_cb = dfb::in1;
    constexpr uint32_t out_cb = dfb::out;
    const uint32_t num_in0_tiles = 1;
    const uint32_t num_in1_tiles = 1;
    const uint32_t num_out_tiles = 1;
    const uint32_t in0_tile_index = 0;
    const uint32_t in1_tile_index = 0;
    const uint32_t out_tile_index = 0;
    const bool transpose = false;
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_cb, in1_cb, out_cb);
    matmul_init(in0_cb, in1_cb);

    DataflowBuffer cb0(dfb::in0);
    DataflowBuffer cb1(dfb::in1);
    DataflowBuffer cb_out(dfb::out);

    cb_out.reserve_back(num_out_tiles);
    tile_regs_acquire();
    cb0.wait_front(num_in0_tiles);
    cb1.wait_front(num_in1_tiles);
    matmul_tiles(in0_cb, in1_cb, in0_tile_index, in1_tile_index, out_tile_index);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    cb0.pop_front(num_in0_tiles);
    cb1.pop_front(num_in1_tiles);
    tile_regs_release();
    cb_out.push_back(num_out_tiles);
}
