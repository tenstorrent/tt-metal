// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    const auto rows = get_arg_val<uint32_t>(1), first = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(4, 4, 5);
    copy_init(4);
    for (uint32_t r = first; r < rows; r += workers) {
        cb_wait_front(4, 3);
        cb_reserve_back(5, 3);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3; ++i) {
            copy_tile(4, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 3; ++i) {
            pack_tile(i, 5);
        }
        tile_regs_release();
        cb_pop_front(4, 3);
        cb_push_back(5, 3);
    }
}
