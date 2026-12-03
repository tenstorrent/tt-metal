// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2 D-quant: the down core's quantized y (the quantize branch's y_quant pass) with and without the per-row sum of
// squares riding the same SFPU loads (e2_y_quant_ss.hpp). A row tile = 32 tokens x 8 column tiles (Ergo: 256 columns a
// down core), 4 DEST passes of 2 tiles (the branch's pass width for 8 columns: largest divisor <= 3), block 2 tiles.
// The matmul is replaced by a copy of y (bf16 tiles from cb_y) into DEST.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/cb_api.h"
#include "e2_y_quant_ss.hpp"

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cells = get_compile_time_arg_val(2);
    constexpr uint32_t cb_part = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);  // 8
    constexpr uint32_t R = get_compile_time_arg_val(5);
    constexpr uint32_t QFMT = get_compile_time_arg_val(6);  // 1 fp8, 2 int8
    constexpr bool SUMSQ = get_compile_time_arg_val(7) != 0;
    constexpr bool SS_ADD = get_compile_time_arg_val(7) != 2;  // 2: store each pass's partials, no RISC add
    constexpr uint32_t PW = 2;  // pass width (tiles)
    constexpr auto fmt = static_cast<quantized_row::Format>(QFMT);

    compute_kernel_hw_startup(cb_y, cb_y, cb_out);
    y_quant::init();
    copy_init(cb_y);
    pack_untilize_dest_init<PW, NT>(cb_out);
    for (uint32_t r = 0; r < R; ++r) {
        cb_wait_front(cb_y, NT);
        cb_reserve_back(cb_out, NT);
        cb_reserve_back(cb_cells, 1);
        uint32_t cells = 0, sums = 0;
        PACK((cells = get_local_cb_interface(cb_cells).fifo_wr_ptr << 4));
        if constexpr (SUMSQ) {
            cb_reserve_back(cb_part, 1);
            PACK((sums = get_local_cb_interface(cb_part).fifo_wr_ptr << 4));
        }
        for (uint32_t p = 0; p < NT / PW; ++p) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < PW; ++j) {
                copy_tile(cb_y, p * PW + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            y_quant::quantize_pass<fmt, PW, PW, SUMSQ, SS_ADD>(cells, 16, p, sums);
            pack_untilize_dest<PW, NT>(cb_out, 1, p);
            tile_regs_release();
        }
        cb_push_back(cb_out, NT);
        cb_push_back(cb_cells, 1);
        if constexpr (SUMSQ) {
            cb_push_back(cb_part, 1);
        }
        cb_pop_front(cb_y, NT);
    }
}
