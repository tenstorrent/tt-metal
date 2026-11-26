// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection activation (tt/fused/hc_act.py), compute (fp32 dest, di unpacked to it exactly): per di tile, the
// chain's activation and its rounding to bf16 once (as hc_read's di reducers, kernels/hc_read/dsum_compute.cpp):
//   column < lowrank_tiles: act = bf16(silu(di)) -> cb_act;   the inject column (inject only): gains =
//   bf16(sigmoid(di)) -> cb_gain.
// Named compile-time args: cb_di, cb_act, cb_gain, di_tiles, lowrank_tiles, grid_y.
// Common runtime args: 0 units per core, 1 cores with one more (this core's units as in the reader).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t cb_di = get_named_compile_time_arg_val("cb_di");
    constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t di_tiles = get_named_compile_time_arg_val("di_tiles");
    constexpr uint32_t lowrank_tiles = get_named_compile_time_arg_val("lowrank_tiles");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    const uint32_t units_base = get_common_arg_val<uint32_t>(0);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    unary_op_init_common(cb_di, cb_act);
    for (uint32_t u = first_unit; u < end; ++u) {
        const bool is_gain = u % di_tiles >= lowrank_tiles;
        const uint32_t cb_out = is_gain ? cb_gain : cb_act;
        cb_wait_front(cb_di, 1);
        tile_regs_acquire();
        copy_tile_init(cb_di);
        copy_tile(cb_di, 0, 0);
        if (is_gain) {
            sigmoid_tile_init();
            sigmoid_tile(0);
        } else {
            silu_tile_init();
            silu_tile(0);
        }
        tile_regs_commit();
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_di, 1);
    }
}
