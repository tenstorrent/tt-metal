// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend merge compute (32-bit dest): the parts' weighted values summed, x the scales x sigmoid(gate).
// Compile-time arg: 0 landing tiles (even).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "attend.h"
#include "attend_sfpu.h"

using namespace attend;

constexpr uint32_t pairs = get_compile_time_arg_val(0);

void kernel_main() {
    compute_kernel_hw_startup(CB_LAND, CB_LAND, CB_GATED);
    cb_wait_front(CB_LAND, pairs);
    add_init(CB_LAND, CB_LAND, true);
    tile_regs_acquire();
    for (uint32_t i = 0; i < pairs; i += 2) {
        add_tiles(CB_LAND, CB_LAND, i, i + 1, 0);
    }
    cb_wait_front(CB_GATE, 1);
    reconfig_data_format_srca(CB_GATE);
    copy_init(CB_GATE);
    copy_tile(CB_GATE, 0, 2);
    sigmoid_tile_init();
    sigmoid_tile(2);
    cb_wait_front(CB_SCALE, 1);
    reconfig_data_format_srca(CB_SCALE);
    copy_init(CB_SCALE);
    copy_tile(CB_SCALE, 0, 1);
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, merge_gate, 0, VectorMode::None)));
    tile_regs_commit();
    cb_reserve_back(CB_GATED, 1);
    tile_regs_wait();
    pack_tile(0, CB_GATED);
    tile_regs_release();
    cb_push_back(CB_GATED, 1);
    cb_pop_front(CB_LAND, pairs);
    cb_pop_front(CB_GATE, 1);
    cb_pop_front(CB_SCALE, 1);
}
