// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill write, compute: per unit (cols block tiles, 4 x cols residual tiles, 4 coefficient tiles): upd =
// bf16(block
// * coef_b) (FPU column broadcast), out = res + upd (FPU add), in two passes (as gr_write "bc").  Named compile-time
// args: cb_block, cb_res, cb_coef, cb_upd, cb_out, cols.  Runtime args: 0 unit count.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"

using namespace ckernel;

void kernel_main() {
    const uint32_t unit_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_upd = get_named_compile_time_arg_val("cb_upd");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t branches = 4;

    compute_kernel_hw_startup(cb_block, cb_coef, cb_upd);
    DataflowBuffer block(cb_block);
    DataflowBuffer res(cb_res);
    DataflowBuffer coef(cb_coef);
    DataflowBuffer upd(cb_upd);
    DataflowBuffer out(cb_out);
    for (uint32_t u = 0; u < unit_count; ++u) {
        coef.wait_front(branches);
        block.wait_front(cols);
        upd.reserve_back(branches * cols);
        reconfig_data_format(cb_block, cb_coef);
        pack_reconfig_data_format(cb_upd);
        mul_bcast_cols_init(cb_block, cb_coef);
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t j = 0; j < cols; ++j) {
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_block, cb_coef, j, b, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_upd);
                tile_regs_release();
            }
        }
        upd.push_back(branches * cols);
        block.pop_front(cols);
        coef.pop_front(branches);

        res.wait_front(branches * cols);
        upd.wait_front(branches * cols);
        out.reserve_back(branches * cols);
        reconfig_data_format(cb_res, cb_upd);
        pack_reconfig_data_format(cb_out);
        binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_res, cb_upd);
        for (uint32_t t = 0; t < branches * cols; ++t) {
            tile_regs_acquire();
            add_tiles(cb_res, cb_upd, t, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        out.push_back(branches * cols);
        res.pop_front(branches * cols);
        upd.pop_front(branches * cols);
    }
}
