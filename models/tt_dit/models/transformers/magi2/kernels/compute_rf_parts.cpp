// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner sum of parts (rf_kernels.sum_parts): per row-tile, out = ((x_0 + x_1) + x_2) + ... in fp32 (SFPU
// adds of exact fp32 tiles, the order of the ttnn.add chain it replaces). Dest (fp32): 0 = sum, 1 = next part.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "work_split.hpp"

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
constexpr uint32_t P = get_compile_time_arg_val(2);
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const uint32_t count = core_work().count;
    CircularBuffer cbx(CB_X), cbo(CB_OUT);
    copy_init(CB_X);
    for (uint32_t i = 0; i < count; ++i) {
        cbx.wait_front(P);
        tile_regs_acquire();
        copy_tile(CB_X, 0, 0);
        for (uint32_t t = 1; t < P; ++t) {
            copy_init(CB_X);
            copy_tile(CB_X, t, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        cbx.pop_front(P);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(0, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
        copy_init(CB_X);
    }
}
