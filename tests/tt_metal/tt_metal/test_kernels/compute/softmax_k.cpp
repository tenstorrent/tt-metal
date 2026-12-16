// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/experimental/softmax_k.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_rows = get_arg(args::num_rows);
    constexpr std::uint32_t k = get_arg(args::k);

    DataflowBuffer input(dfb::in);
    DataflowBuffer output(dfb::out);
    const std::uint32_t in_id = input.get_id();
    const std::uint32_t out_id = output.get_id();

    compute_kernel_hw_startup(in_id, out_id);
    input.wait_front(1);
    output.reserve_back(1);

    copy_init(in_id);
    softmax_k_tile_init();
    tile_regs_acquire();
    copy_tile(in_id, 0, 0);
    softmax_k_tile<num_rows>(0, k);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_id);
    tile_regs_release();

    input.pop_front(1);
    output.push_back(1);
}
