// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "routed_expert_combine_types.hpp"
#include "ttnn/distributed/types.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

// Combine's view of the merged op's inputs.
combine::CombineInputs combine_inputs(const RoutedExpertCombineInputs& tensor_args);

struct RoutedExpertCombineProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const RoutedExpertCombineParams& operation_attributes,
        const RoutedExpertCombineInputs& tensor_args,
        ttnn::Tensor& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine
