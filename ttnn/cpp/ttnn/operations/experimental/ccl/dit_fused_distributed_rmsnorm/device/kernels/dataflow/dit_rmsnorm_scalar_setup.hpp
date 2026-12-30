// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Shared writer-side setup for the fused Wan2.2 distributed RMSNorm op.
 *
 * The WRITER (both the is_tp_1 drain-only writer and the forwarder-AG worker
 * writer) always populates the compute kernel's reduce-scalar / epsilon CBs and
 * reads the RoPE transformation matrix. Doing this in the writer (rather than
 * the reader) lets the reader issue its first input-tile read immediately, so
 * compute's PRE sum-of-squares starts as early as possible.
 *
 * Both writers call this with their own CB ids / accessor, so the logic lives
 * in exactly one place.
 */

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"

// Generate the SUM (pre) and AVG (post, scaled by reduce_factor == 1/H_full)
// reduce scalars + the bcast-col epsilon tile, then — if RoPE is fused — read
// the single transformation-matrix tile into its CB. `tmat_acc` is only
// dereferenced when fuse_rope is true; callers without RoPE may pass any
// TensorAccessor (it is never read).
template <
    uint32_t sum_cb,
    uint32_t avg_cb,
    uint32_t eps_cb,
    uint32_t transmat_cb,
    uint32_t reduce_factor,
    bool fuse_rope,
    typename TMatAccessor,
    typename SumDFB,
    typename AvgDFB,
    typename EpsDFB,
    typename TransmatDFB>
FORCE_INLINE void dit_rmsnorm_generate_scalars_and_transmat(
    SumDFB& sum_dfb,
    AvgDFB& avg_dfb,
    EpsDFB& eps_dfb,
    TransmatDFB& transmat_dfb,
    uint32_t eps_bits,
    const TMatAccessor& tmat_acc) {
    ASSERT(sum_dfb.get_id() == sum_cb);
    ASSERT(avg_dfb.get_id() == avg_cb);
    ASSERT(eps_dfb.get_id() == eps_cb);
    ASSERT(transmat_dfb.get_id() == transmat_cb);
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<sum_cb, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(sum_dfb);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        avg_cb,
        ckernel::PoolType::AVG,
        ckernel::ReduceDim::REDUCE_ROW,
        reduce_factor>(avg_dfb);
    generate_bcast_col_scalar(eps_dfb, eps_bits);

    if constexpr (fuse_rope) {
        Noc noc;
        transmat_dfb.reserve_back(1);
        noc.async_read(tmat_acc, transmat_dfb, tmat_acc.get_aligned_page_size(), {.page_id = 0}, {});
        noc.async_read_barrier();
        transmat_dfb.push_back(1);
    }
}
