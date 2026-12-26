// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Shared expert activation, compute: silu(gate) * up in fp32 DEST; for a row's last unit the sigmoid of its scalar
// gate.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    constexpr uint32_t half = get_named_compile_time_arg_val("half");
    CircularBuffer in(0), out(16);
    compute_kernel_hw_startup(0, 0, 16);
    copy_init(0);
    for (uint32_t u = first; u < end; ++u) {
        in.wait_front(2);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        if (u % (half + 1) == half) {
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(0);
        } else {
            silu_tile_init();
            silu_tile<false>(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(0, 16);
        tile_regs_release();
        out.push_back(1);
        in.pop_front(2);
    }
}
