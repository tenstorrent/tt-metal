// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 two-operand SFPU kernel for the llk2::vec_binary tests (pattern "eltwise", 2 inputs). Per chunk of `chunk`
// tiles: the in0 tiles copied to Dest 0..chunk-1 and the in1 tiles to chunk..2*chunk-1, the op on each pair
// (result in the in0 tile), packed. Its 2.0 twin is vec_binary_op_llk2.cpp.
// Defines (one of): VB_ADD (add_binary_tile), VB_SUB (sub_binary_tile), VB_MUL (mul_binary_tile), VB_MAX
// (binary_max_tile); each after its *_init, called after the copies as binary_ng and softmax do.
//   VB_ROUND_NE   DstRoundingMode::NearestEven (VB_ADD, VB_SUB)
//   VB_BCAST_COL  sfpu_{add,sub,mul}_bcast_col after sfpu_bcast_col_init: in1 is one tile (role "tile", never
//                 popped) copied to Dest chunk; the in0 tiles 0..chunk-1 each take its column 0 (softmax's layout:
//                 data 0..2, column 3)
//   VB_INTERLEAVED  pair j at Dest 2j (in0) and 2j+1 (in1), as binary_ng's (0, 1, 0)
// Named args: num_tiles (harness), chunk. Runtime args: [num_blocks, block]; CBs: in0 = c_0, in1 = c_1, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef VB_ROUND_NE
#define VB_ROUND ckernel::DstRoundingMode::NearestEven
#else
#define VB_ROUND ckernel::DstRoundingMode::Default
#endif

namespace {

inline void op_init() {
#if defined(VB_BCAST_COL)
    sfpu_bcast_col_init();
#elif defined(VB_ADD)
    add_binary_tile_init();
#elif defined(VB_SUB)
    sub_binary_tile_init();
#elif defined(VB_MUL)
    mul_binary_tile_init();
#elif defined(VB_MAX)
    binary_max_tile_init();
#endif
}

inline void op(uint32_t a, uint32_t b) {
#if defined(VB_BCAST_COL) && defined(VB_ADD)
    sfpu_add_bcast_col(a, b);
#elif defined(VB_BCAST_COL) && defined(VB_SUB)
    sfpu_sub_bcast_col(a, b);
#elif defined(VB_BCAST_COL) && defined(VB_MUL)
    sfpu_mul_bcast_col(a, b);
#elif defined(VB_ADD)
    add_binary_tile<VB_ROUND>(a, b, a);
#elif defined(VB_SUB)
    sub_binary_tile<VB_ROUND>(a, b, a);
#elif defined(VB_MUL)
    mul_binary_tile(a, b, a);
#elif defined(VB_MAX)
    binary_max_tile(a, b, a);
#endif
}

}  // namespace

void kernel_main() {
    constexpr uint32_t num_tiles = get_named_compile_time_arg_val("num_tiles");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    static_assert(num_tiles % chunk == 0, "the chunk divides the core's tiles");

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in0);
    DataflowBuffer in1(cb_in1);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in0, cb_in1, cb_out);
    copy_init(cb_in0);
#ifdef VB_BCAST_COL
    in1.wait_front(1);
#endif

    for (uint32_t n = 0; n < num_tiles / chunk; ++n) {
        in0.wait_front(chunk);
#ifndef VB_BCAST_COL
        in1.wait_front(chunk);
#endif
        out.reserve_back(chunk);
        tile_regs_acquire();
        for (uint32_t j = 0; j < chunk; ++j) {
#if defined(VB_BCAST_COL)
            copy_tile(cb_in0, j, j);
#elif defined(VB_INTERLEAVED)
            copy_tile(cb_in0, j, 2 * j);
            copy_tile(cb_in1, j, 2 * j + 1);
#else
            copy_tile(cb_in0, j, j);
            copy_tile(cb_in1, j, chunk + j);
#endif
        }
#ifdef VB_BCAST_COL
        copy_tile(cb_in1, 0, chunk);
#endif
        op_init();
        for (uint32_t j = 0; j < chunk; ++j) {
#if defined(VB_BCAST_COL)
            op(j, chunk);
#elif defined(VB_INTERLEAVED)
            op(2 * j, 2 * j + 1);
#else
            op(j, chunk + j);
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < chunk; ++j) {
#ifdef VB_INTERLEAVED
            pack_tile<true>(2 * j, cb_out, j);
#else
            pack_tile<true>(j, cb_out, j);
#endif
        }
        tile_regs_release();
        out.push_back(chunk);
        in0.pop_front(chunk);
#ifndef VB_BCAST_COL
        in1.pop_front(chunk);
#endif
    }
}
