// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 row-reduce kernel for the llk2::reduce tests (pattern "reduce_row"): the traced 1.0 calls, as the model's
// kernels make them. Twin of reduce_op_llk2.cpp.
// in0 = c_0 streams one row of Wt tiles per step, in1 = c_1 the scaler tile (preloaded), out = c_16 one tile per row.
// Named args: Ht, Wt (harness), group (rows per Dest acquire, divides Ht), n_skip (the last n_skip tiles of each row
// are not reduced: the row length is Wt - n_skip, a run-time value).
// Defines:
//   REDUCE_MAX  SDPA's streaming reduce_c_row_group: reduce_block_max_row_init_runtime / _runtime / _uninit_runtime
//               per group of rows; with SEED, in2 = c_2 streams one tile per row (the previous max) that is first
//               copied into Dest with sdpa_reduce_copy_tile_to_dst_init_short + copy_tile. The reduce mask is
//               cleared before the pack, as in SDPA.
//   REDUCE_SUM  the norms' reduce_init<SUM, REDUCE_ROW> / reduce_tile per tile / pack_tile / reduce_uninit (the pack
//               masks every column but 0, as 1.0's reduce pack does).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {
constexpr uint32_t Ht = get_named_compile_time_arg_val("Ht");
constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
constexpr uint32_t group = get_named_compile_time_arg_val("group");
constexpr uint32_t n_skip = get_named_compile_time_arg_val("n_skip");
constexpr uint32_t cb_in = 0;
constexpr uint32_t cb_scaler = 1;
constexpr uint32_t cb_prev = 2;
constexpr uint32_t cb_out = 16;
static_assert(Ht % group == 0, "group divides the rows per core");
}  // namespace

void kernel_main() {
    DataflowBuffer in(cb_in);
    DataflowBuffer scaler(cb_scaler);
    DataflowBuffer out(cb_out);
#ifdef SEED
    DataflowBuffer prev(cb_prev);
#endif
    const uint32_t n = get_arg_val<uint32_t>(1) - n_skip;  // the row length, at run time

#if defined(REDUCE_MAX)
    compute_kernel_hw_startup(cb_in, cb_scaler, cb_out);
    scaler.wait_front(1);
    for (uint32_t g = 0; g < Ht / group; ++g) {
        tile_regs_acquire();
#ifdef SEED
        prev.wait_front(group);
        // sdpa_reduce_copy_tile_to_dst_init_short(cb_prev) (sdpa compute_common.hpp)
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            0, true /*transpose within 16x16 face*/, cb_prev)));
        MATH((llk_math_eltwise_unary_datacopy_init<
              DataCopyType::A2D,
              DST_ACCUM_MODE,
              BroadcastType::NONE,
              false,
              PackMode::Default>(cb_prev)));
        for (uint32_t i = 0; i < group; ++i) {
            copy_tile(cb_prev, i, i);
        }
#endif
        in.wait_front(group * Wt);
        reduce_block_max_row_init_runtime(cb_out, n, cb_in, cb_scaler);
        for (uint32_t i = 0; i < group; ++i) {
            reduce_block_max_row_runtime(cb_in, cb_scaler, i * Wt, i);
        }
        reduce_block_max_row_uninit_runtime(cb_in);
        tile_regs_commit();
        out.reserve_back(group);
        tile_regs_wait();
        for (uint32_t i = 0; i < group; ++i) {
            pack_tile<false>(i, cb_out);
        }
        tile_regs_release();
        out.push_back(group);
        in.pop_front(group * Wt);
#ifdef SEED
        prev.pop_front(group);
#endif
    }
#elif defined(REDUCE_SUM)
    // A row sum runs as an MVMUL with the scaler in SrcA and the data in SrcB.
    compute_kernel_hw_startup(cb_scaler, cb_in, cb_out);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_in, cb_scaler, cb_out);
    scaler.wait_front(1);
    for (uint32_t g = 0; g < Ht / group; ++g) {
        in.wait_front(group * Wt);
        tile_regs_acquire();
        for (uint32_t i = 0; i < group; ++i) {
            for (uint32_t w = 0; w < n; ++w) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_in, cb_scaler, i * Wt + w, 0, i);
            }
        }
        tile_regs_commit();
        out.reserve_back(group);
        tile_regs_wait();
        for (uint32_t i = 0; i < group; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        out.push_back(group);
        in.pop_front(group * Wt);
    }
    reduce_uninit();
#else
#error "define REDUCE_MAX or REDUCE_SUM"
#endif
}
