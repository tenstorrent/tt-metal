// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 add / sub / mul with broadcast for the op:llk2::eltwise_binary tests (compare harness, pattern "eltwise",
// 2 streamed inputs of one shape). Its 2.0 twin is eltwise_binary_llk2.cpp.
// Each block of `block` tiles is seen as rt x ct tiles (named arg rt, ct = block / rt), row-major. out = in0 OP in1':
//   none    in1' = in1 tile (r, c)                    add_tiles / sub_tiles / mul_tiles
//   ROW     in1' = row 0 of in1 tile (0, c)           any_tiles_bcast<ROW> (add_tiles_bcast_rows, mul_tiles_bcast_rows)
//   COL     in1' = column 0 of in1 tile (r, 0)        any_tiles_bcast<COL> (sub_tiles_bcast_cols, mul_tiles_bcast_cols)
//   SCALAR  in1' = datum [0, 0] of in1 tile (0, 0)    any_tiles_bcast<SCALAR>
// Defines: OP_ADD (default) | OP_SUB | OP_MUL; BCAST_ROW | BCAST_COL | BCAST_SCALAR (default none).
// Named args: num_blocks, block (harness), rt. CBs: in0 = c_0, in1 = c_1, out = c_16.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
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

#if defined(BCAST_ROW)
#define BCAST_TYPE BroadcastType::ROW
#elif defined(BCAST_COL)
#define BCAST_TYPE BroadcastType::COL
#elif defined(BCAST_SCALAR)
#define BCAST_TYPE BroadcastType::SCALAR
#else
#define BCAST_TYPE BroadcastType::NONE
#endif

void kernel_main() {
    constexpr uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr uint32_t rt = get_named_compile_time_arg_val("rt");
    constexpr uint32_t ct = block / rt;
    static_assert(rt * ct == block, "rt must divide the block");

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in0);
    DataflowBuffer in1(cb_in1);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in0, cb_in1, cb_out);
    if constexpr (BCAST_TYPE == BroadcastType::NONE) {
        binary_tiles_init<true, OP_TYPE>(cb_in0, cb_in1);
    } else {
        bcast_init<OP_TYPE, BCAST_TYPE>(cb_in0, cb_in1);
    }

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        in1.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t r = 0; r < rt; ++r) {
            for (uint32_t c = 0; c < ct; ++c) {
                const uint32_t i = r * ct + c;
                if constexpr (BCAST_TYPE == BroadcastType::NONE) {
                    OP_TILES(cb_in0, cb_in1, i, i, i);
                } else {
                    const uint32_t j =
                        BCAST_TYPE == BroadcastType::ROW ? c : (BCAST_TYPE == BroadcastType::COL ? r * ct : 0);
                    any_tiles_bcast<OP_TYPE, BCAST_TYPE>(cb_in0, cb_in1, i, j, i);
                }
            }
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
