// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 untilize kernel for the llk2::untilize tests (pattern "untilize"): each tile row of in0 (block tiles)
// becomes 32 row-major rows in c_16. Its 2.0 twin is untilize_op_llk2.cpp. One of:
//   (default)         kernel_lib's untilize helper (fast_untilize for bf16 with block >= 2, else pack_untilize;
//                     the untilize / untilize_with_unpadding kernels: untilize_metal2.cpp)
//   BLOCK_CT=n        pack_untilize_init/block/uninit<n, block> directly, block / n blocks per row (the codegen
//                     kernel compute_untilize.cpp)
//   UNTILIZE_DEST     copy_tile of the row into Dest, then pack_untilize_dest<block> (permute's XW transpose path)
// Named args: num_blocks (tile rows), block (tiles per row). CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
#if defined(BLOCK_CT)
    constexpr uint32_t bct = BLOCK_CT;
    pack_untilize_init<bct, block>(cb_in, cb_out);
    for (uint32_t r = 0; r < num_blocks; ++r) {
        out.reserve_back(block);
        for (uint32_t b = 0; b < block / bct; ++b) {
            in0.wait_front(bct);
            pack_untilize_block<bct, block>(cb_in, 1, cb_out, b);
            in0.pop_front(bct);
        }
        out.push_back(block);
    }
    pack_untilize_uninit(cb_out);
#elif defined(UNTILIZE_DEST)
    copy_init(cb_in);
    pack_untilize_dest_init<block>(cb_out);
    for (uint32_t r = 0; r < num_blocks; ++r) {
        in0.wait_front(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
        }
        tile_regs_commit();
        in0.pop_front(block);
        out.reserve_back(block);
        tile_regs_wait();
        pack_untilize_dest<block>(cb_out);
        tile_regs_release();
        out.push_back(block);
    }
    pack_untilize_uninit(cb_out);
#else
    compute_kernel_lib::untilize<
        block,
        cb_in,
        cb_out,
        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(in0, out, num_blocks);
#endif
}
