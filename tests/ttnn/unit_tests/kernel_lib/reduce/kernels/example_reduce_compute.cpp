// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Example: reduce a [batches, Ht, Wt] tile block with the algorithm the host chose.
// See ttnn/cpp/ttnn/kernel_lib/reduce_algorithm_selection.md for how to choose it.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

namespace ckl = compute_kernel_lib;

constexpr auto algorithm = static_cast<ckl::ReduceAlgorithm>(get_compile_time_arg_val(0));
constexpr auto pool_type = static_cast<ckernel::PoolType>(get_compile_time_arg_val(1));
constexpr auto reduce_dim = static_cast<ckernel::ReduceDim>(get_compile_time_arg_val(2));
constexpr uint32_t Ht = get_compile_time_arg_val(3);
constexpr uint32_t Wt = get_compile_time_arg_val(4);
constexpr uint32_t batches = get_compile_time_arg_val(5);
constexpr uint32_t partial_elements = get_compile_time_arg_val(6);
constexpr uint32_t scale_bits = get_compile_time_arg_val(7);
constexpr uint32_t col_group = get_compile_time_arg_val(8);

constexpr uint32_t cb_input = 0;
constexpr uint32_t cb_auxiliary = 1;
constexpr uint32_t cb_output = 16;

void kernel_main() {
    compute_kernel_hw_startup(cb_input, cb_auxiliary, cb_output);
    DataflowBuffer input(cb_input), auxiliary(cb_auxiliary), output(cb_output);

    constexpr bool has_partial = partial_elements != 0;
    ckl::reduce<
        pool_type,
        reduce_dim,
        cb_input,
        cb_auxiliary,
        cb_output,
        ckl::ReduceInputPolicy::BulkWaitBulkPop,
        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Fast,
        algorithm,
        ckl::ReduceWithinTile::Collapse,
        scale_bits>(
        input,
        auxiliary,
        output,
        ckl::ReduceInputBlockShape::of(Ht, Wt, batches),
        ckl::ReduceInputMemoryLayout::contiguous(),
        ckl::NoAccumulation{},
        ckl::NoOp{},
        ckl::reduce_partial_mode(algorithm, has_partial),
        col_group);

    // reduce() waits for the auxiliary tiles but never pops them, so several calls can share them.
    auxiliary.pop_front(ckl::reduce_auxiliary_tile_count(has_partial));
}
