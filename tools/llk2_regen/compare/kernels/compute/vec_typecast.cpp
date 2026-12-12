// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 typecast kernel for the llk2::vec_typecast tests (pattern "eltwise", 1 input): each tile of in0 copied into
// Dest, typecast_tile<IN, OUT> on it, then packed (ttnn's eltwise_typecast: copy_tile, typecast_tile_init hoisted,
// typecast_tile per Dest index, pack_tile; DataFormatReconfig disabled). Its 2.0 twin is vec_typecast_llk2.cpp.
// Named args: in_dtype, out_dtype (tt-metal DataFormat values, as ttnn passes them).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {

constexpr uint32_t in_dtype = get_named_compile_time_arg_val("in_dtype");
constexpr uint32_t out_dtype = get_named_compile_time_arg_val("out_dtype");

}  // namespace

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    typecast_tile_init<in_dtype, out_dtype>();

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
            typecast_tile<in_dtype, out_dtype>(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(i, cb_out, i);
        }
        tile_regs_release();
        out.push_back(block);
        in0.pop_front(block);
    }
}
