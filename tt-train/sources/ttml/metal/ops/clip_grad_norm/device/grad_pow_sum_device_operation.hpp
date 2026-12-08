// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "grad_pow_sum_device_operation_types.hpp"
#include "grad_pow_sum_program_factory.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

struct GradPowSumDeviceOperation {
    using operation_attributes_t = GradPowSumAttributes;
    using tensor_args_t = GradPowSumTensorArgs;
    using spec_return_value_t = GradPowSumSpecReturn;
    using tensor_return_value_t = GradPowSumTensorReturn;
    using program_factory_t = std::variant<GradPowSumProgramFactory>;

    static void validate_on_program_cache_miss(const GradPowSumAttributes&, const GradPowSumTensorArgs&);

    static GradPowSumSpecReturn compute_output_specs(const GradPowSumAttributes&, const GradPowSumTensorArgs&);

    static GradPowSumTensorReturn create_output_tensors(const GradPowSumAttributes&, const GradPowSumTensorArgs&);
};

}  // namespace ttml::metal::ops::clip_grad_norm::device

namespace ttnn::prim {

ttml::metal::ops::clip_grad_norm::device::GradPowSumTensorReturn ttml_grad_pow_sum(
    const std::vector<ttnn::Tensor>& grads, float p);

}  // namespace ttnn::prim
