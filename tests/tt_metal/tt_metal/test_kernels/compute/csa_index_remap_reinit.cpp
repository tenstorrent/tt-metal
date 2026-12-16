// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/csa_index_remap.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr std::uint32_t count = get_compile_time_arg_val(0);
    constexpr std::uint32_t block = 3;
    DataflowBuffer input(dfb::in0);
    DataflowBuffer output(dfb::out);
    compute_kernel_hw_startup(dfb::in0, dfb::out);
    copy_init(dfb::in0);

    for (std::uint32_t tile = 0; tile < count; tile += block) {
        input.wait_front(block);
        output.reserve_back(block);
        tile_regs_acquire();
        for (std::uint32_t i = 0; i < block; ++i) {
            copy_tile(dfb::in0, i, i);
        }
        csa_index_remap_init();
        csa_index_remap<256>(1);
        tile_regs_commit();
        tile_regs_wait();
        for (std::uint32_t i = 0; i < block; ++i) {
            pack_tile(i, dfb::out);
        }
        tile_regs_release();
        input.pop_front(block);
        output.push_back(block);
    }
}
