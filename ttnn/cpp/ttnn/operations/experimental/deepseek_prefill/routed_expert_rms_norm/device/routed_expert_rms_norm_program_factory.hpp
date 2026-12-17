// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "routed_expert_rms_norm_types.hpp"

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

struct RoutedExpertRmsNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const RoutedExpertRmsNormParams& operation_attributes,
        const RoutedExpertRmsNormInputs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm
