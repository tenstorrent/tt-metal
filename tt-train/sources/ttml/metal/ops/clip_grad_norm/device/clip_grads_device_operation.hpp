// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "clip_grads_device_operation_types.hpp"
#include "clip_grads_program_factory.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

struct ClipGradsDeviceOperation {
    using operation_attributes_t = ClipGradsAttributes;
    using tensor_args_t = ClipGradsTensorArgs;
    using spec_return_value_t = ClipGradsSpecReturn;
    using tensor_return_value_t = ClipGradsTensorReturn;
    using program_factory_t = std::variant<ClipGradsProgramFactory>;

    static void validate_on_program_cache_miss(const ClipGradsAttributes&, const ClipGradsTensorArgs&);

    static ClipGradsSpecReturn compute_output_specs(const ClipGradsAttributes&, const ClipGradsTensorArgs&);

    static ClipGradsTensorReturn create_output_tensors(const ClipGradsAttributes&, const ClipGradsTensorArgs&);

    static ttsl::hash::hash_t compute_program_hash(const ClipGradsAttributes&, const ClipGradsTensorArgs&);
};

}  // namespace ttml::metal::ops::clip_grad_norm::device

namespace ttnn::prim {

ttml::metal::ops::clip_grad_norm::device::ClipGradsTensorReturn ttml_clip_grads(
    const std::vector<ttnn::Tensor>& grads, const std::vector<ttnn::Tensor>& pow_sums, float max_norm, float p);

}  // namespace ttnn::prim
