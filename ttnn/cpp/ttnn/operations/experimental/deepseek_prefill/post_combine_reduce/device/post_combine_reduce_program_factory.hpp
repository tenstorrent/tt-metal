// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "post_combine_reduce_types.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

struct PostCombineReduceProgramFactory {
    // Per-coord program build.  The post_combine_reduce kernels are coord-invariant
    // (no fabric, no per-device row index), so this factory uses the no-coord
    // overload and the framework replicates the same descriptor across the mesh.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PostCombineReduceParams& operation_attributes,
        const PostCombineReduceInputs& tensor_args,
        ttnn::Tensor& tensor_return_value);
};

// Adds the reduce, signalling each row batch.
void append_post_combine_reduce_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const PostCombineReduceParams& operation_attributes,
    const PostCombineReduceInputs& tensor_args,
    const ttnn::Tensor& output,
    const tt::tt_metal::CoreRangeSet& available_cores,
    uint32_t num_row_batches,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& row_batch_signaler);

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
