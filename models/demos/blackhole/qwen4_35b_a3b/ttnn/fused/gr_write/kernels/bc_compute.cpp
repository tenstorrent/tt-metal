// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_write, "bc" form: for the core's `cols` tiles, out = res + bf16(block * coef) in two passes (all products, then
// all adds) so each FPU op is initialised once: FPU column-broadcast multiply packed to bf16, then FPU add of the
// residual. Named compile-time args: cb_block, cb_res, cb_coef, cb_upd, cb_out, cols.  No runtime args.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_upd = get_named_compile_time_arg_val("cb_upd");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");

    compute_kernel_hw_startup(cb_block, cb_coef, cb_upd);
    CircularBuffer(cb_coef).wait_front(1);
    CircularBuffer(cb_block).wait_front(cols);
    CircularBuffer(cb_upd).reserve_back(cols);
    mul_bcast_cols_init(cb_block, cb_coef);
    for (uint32_t j = 0; j < cols; ++j) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_block, cb_coef, j, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_upd);
        tile_regs_release();
    }
    CircularBuffer(cb_upd).push_back(cols);
    CircularBuffer(cb_block).pop_front(cols);
    CircularBuffer(cb_coef).pop_front(1);

    CircularBuffer(cb_res).wait_front(cols);
    CircularBuffer(cb_upd).wait_front(cols);
    CircularBuffer(cb_out).reserve_back(cols);
    binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_res, cb_upd);
    for (uint32_t j = 0; j < cols; ++j) {
        tile_regs_acquire();
        add_tiles(cb_res, cb_upd, j, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    CircularBuffer(cb_out).push_back(cols);
    CircularBuffer(cb_res).pop_front(cols);
    CircularBuffer(cb_upd).pop_front(cols);
}
