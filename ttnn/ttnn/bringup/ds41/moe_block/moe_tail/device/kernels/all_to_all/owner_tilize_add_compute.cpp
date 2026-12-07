// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// owner_tilize_add_compute: an owner-rows tail worker's compute (MoEBlockConfig.shared_owner_tail) - y_own's row tiles
// tilized (CB_ROWS -> CB_TILIZED) up to tilize_ahead row tiles ahead, then each row tile + the shared expert's tiles
// into CB_OUTPUT (owner_worker_reader's schedule: the tilizes overlap the shared expert's move to this chip). The add
// is worker_tilize_add_compute's (and ttnn.add's of two bfloat16 tiles: fp32_dest_acc_en off).

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/ttnn/bringup/ds41/common/kernel_lib/tilize_helpers.hpp"
#include "../tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb)
constexpr uint32_t CB_ROWS = 0, CB_TILIZED = 1, CB_SHARED_EXPERT = 2, CB_OUTPUT = 3;

void kernel_main() {
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr uint32_t tilize_ahead = get_named_compile_time_arg_val(moe_tail_named_args::kTilizeAhead);
    const uint32_t owned_row_tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_ROWS, CB_SHARED_EXPERT, CB_OUTPUT);
    uint32_t tilized = 0;
    for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
        const uint32_t ahead_end =
            row_tile + tilize_ahead < owned_row_tiles ? row_tile + tilize_ahead : owned_row_tiles;
        for (; tilized < ahead_end; ++tilized) {
            // (one row tile, worker_columns tiles wide: waits for / pops CB_ROWS, reserves / pushes CB_TILIZED)
            ds41_compute_kernel_lib::tilize<worker_columns, CB_ROWS, CB_TILIZED>(1);
        }
        cb_wait_front(CB_TILIZED, worker_columns);
        cb_wait_front(CB_SHARED_EXPERT, worker_columns);
        cb_reserve_back(CB_OUTPUT, worker_columns);
        reconfig_data_format(CB_TILIZED, CB_SHARED_EXPERT);
        pack_reconfig_data_format(CB_OUTPUT);
        add_init(CB_TILIZED, CB_SHARED_EXPERT);
        tile_regs_acquire();
        for (uint32_t column = 0; column < worker_columns; ++column) {
            add_tiles(CB_TILIZED, CB_SHARED_EXPERT, column, column, column);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t column = 0; column < worker_columns; ++column) {
            pack_tile(column, CB_OUTPUT);
        }
        tile_regs_release();
        cb_push_back(CB_OUTPUT, worker_columns);
        cb_pop_front(CB_TILIZED, worker_columns);
        cb_pop_front(CB_SHARED_EXPERT, worker_columns);
    }
}
