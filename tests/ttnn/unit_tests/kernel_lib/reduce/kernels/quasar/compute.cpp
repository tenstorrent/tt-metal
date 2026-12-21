// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// compute_kernel_lib::reduce on every compute thread of a cluster, each thread reducing the units the STRIDED `in` ring
// deals it. A unit is a block of Ht x Wt tiles in row-major order; the thread reduces it with REDUCE_INPUT_POLICY and
// REDUCE_FP32_MODE and packs the unit's results (Ht tiles for REDUCE_ROW, Wt for REDUCE_COL, one for REDUCE_SCALAR)
// into the STRIDED `out` ring. The indexed policies address a unit's tiles by their position in the thread's own batch,
// which the unpacker turns into ring entries `position * stride` on from the read cursor.
//
// The post-reduce operation is chosen by a define: REDUCE_POST_MULTIPLIER_BITS (multiply by that float), or
// REDUCE_POST_RECIP (reciprocal); neither gives NoOp.
//
// The scaler ring is read by every thread (an all-consumer binding): each waits for the one scaler tile and pops it
// at the end.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#ifdef REDUCE_POST_RECIP
#include "api/compute/eltwise_unary/recip.h"
#endif

#ifndef REDUCE_FP32_MODE
#define REDUCE_FP32_MODE ReduceFp32Mode::Fast
#endif

namespace {

constexpr DataFormat input_format = static_cast<DataFormat>(unpack_src_format[dfb::in]);

#if defined(REDUCE_POST_MULTIPLIER_BITS)
struct PostReduce {
    ALWI void operator()(uint32_t dst_idx) const {
        compute_kernel_lib::detail::reduce_post_mul_tile<input_format>(dst_idx, REDUCE_POST_MULTIPLIER_BITS);
    }
};
#elif defined(REDUCE_POST_RECIP)
struct PostReduce {
    ALWI void operator()(uint32_t dst_idx) const {
        recip_tile_init();
        recip_tile(dst_idx);
    }
};
#else
using PostReduce = compute_kernel_lib::NoOp;
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t rounds = get_arg(args::rounds);
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Wt = get_arg(args::Wt);

    compute_kernel_hw_startup(dfb::in, dfb::scaler, dfb::out);

    DataflowBuffer in(dfb::in);
    DataflowBuffer scaler(dfb::scaler);
    DataflowBuffer out(dfb::out);

    constexpr bool helper_pops_input =
        REDUCE_INPUT_POLICY == compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile ||
        REDUCE_INPUT_POLICY == compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop;

    for (uint32_t round = 0; round < rounds; ++round) {
        compute_kernel_lib::reduce<
            REDUCE_OP,
            REDUCE_DIM,
            dfb::in,
            dfb::scaler,
            dfb::out,
            REDUCE_INPUT_POLICY,
            compute_kernel_lib::ReduceDataFormatReconfigMode::NONE,
            REDUCE_FP32_MODE>(
            in,
            scaler,
            out,
            compute_kernel_lib::ReduceInputBlockShape::of(Ht, Wt),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            PostReduce{});
        if constexpr (!helper_pops_input) {
            // WaitUpfrontNoPop leaves the unit in the ring for its caller; drop it before the next one.
            in.pop_front(Ht * Wt);
        }
    }

    // The helper waits for the scaler tile and never pops it.
    scaler.pop_front(1);
}
