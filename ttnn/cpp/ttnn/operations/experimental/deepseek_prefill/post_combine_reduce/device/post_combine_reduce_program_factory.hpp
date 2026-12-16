// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "post_combine_reduce_types.hpp"

#include "ttnn/device_operation.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

struct PostCombineReduceProgramFactory {
    // Per-coord program build.  The post_combine_reduce kernels are coord-invariant
    // (no fabric, no per-device row index), so this factory uses the no-coord
    // overload and the framework replicates the same descriptor across the mesh.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PostCombineReduceParams& operation_attributes,
        const PostCombineReduceInputs& tensor_args,
        std::vector<ttnn::Tensor>& tensor_return_value);
};

// fuse_rs: one program per device: the ring reduce-scatter of the combine output (its reader waits per row slice:
// FC_SLICE_WAIT in ring_reduce_scatter_minimal_async_reader.cpp) plus the combine on every core the reduce-scatter
// does not use, producing the slices in the order the reduce-scatter reads them and signalling it after each.
struct PostCombineReduceRsProgram {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const PostCombineReduceParams& operation_attributes,
        const PostCombineReduceInputs& tensor_args,
        std::vector<ttnn::Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
