// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR low rank, compute: per unit the sum of the devices' partial tiles: silu on a rank tile (cb 16), 2 sigmoid(x) on
// the injection tile, whose first columns are the branches' injection logits (cb 17).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1);
    constexpr uint32_t used = get_named_compile_time_arg_val("used"),
                       devices = get_named_compile_time_arg_val("devices");
    constexpr uint32_t cb_in = 0, cb_rank = 16, cb_inject = 17;
    CircularBuffer in(cb_in);
    compute_kernel_hw_startup(cb_in, cb_in, cb_rank);
    copy_init(cb_in);
    for (uint32_t u = first; u < first + count; ++u) {
        in.wait_front(devices);
        tile_regs_acquire();
        for (uint32_t d = 0; d < devices; ++d) {
            copy_tile(cb_in, d, d);
        }
        add_binary_tile_init();
        for (uint32_t d = 1; d < devices; ++d) {
            add_binary_tile(0, d, 0);
        }
        const bool inject = u % used + 1 == used;
        if (inject) {
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false, false>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x40000000u);
        } else {
            silu_tile_init();
            silu_tile<false>(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        const uint32_t cb = inject ? cb_inject : cb_rank;
        CircularBuffer(cb).reserve_back(1);
        pack_tile(0, cb);
        tile_regs_release();
        CircularBuffer(cb).push_back(1);
        in.pop_front(devices);
    }
}
