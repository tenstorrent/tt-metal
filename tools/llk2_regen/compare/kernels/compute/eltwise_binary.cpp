// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 element-wise binary test kernel for the compare harness (pattern "eltwise", 2 inputs).
// out = in0 OP in1 with OP from the define OP_ADD (default), OP_SUB or OP_MUL.
// SWAP_OPERANDS computes in1 OP in0 instead (the harness's negative control: wrong operand order).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, in1 = c_1, out = c_16.

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

#if defined(OP_SUB)
#define OP_TYPE EltwiseBinaryType::ELWSUB
#define OP_TILES sub_tiles
#elif defined(OP_MUL)
#define OP_TYPE EltwiseBinaryType::ELWMUL
#define OP_TILES mul_tiles
#else
#define OP_TYPE EltwiseBinaryType::ELWADD
#define OP_TILES add_tiles
#endif

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_out = 16;
#ifdef SWAP_OPERANDS
    constexpr uint32_t cb_a = cb_in1;
    constexpr uint32_t cb_b = cb_in0;
#else
    constexpr uint32_t cb_a = cb_in0;
    constexpr uint32_t cb_b = cb_in1;
#endif

    DataflowBuffer in0(cb_in0);
    DataflowBuffer in1(cb_in1);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_a, cb_b, cb_out);
    binary_tiles_init<true, OP_TYPE>(cb_a, cb_b);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        in1.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            OP_TILES(cb_a, cb_b, i, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        out.push_back(block);
        in0.pop_front(block);
        in1.pop_front(block);
    }
}
