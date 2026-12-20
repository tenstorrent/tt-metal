// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "clip_grads_device_operation.hpp"

#include "clip_grad_norm_common.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

void ClipGradsDeviceOperation::validate_on_program_cache_miss(
    const ClipGradsAttributes& args, const ClipGradsTensorArgs& tensor_args) {
    const auto& pow_sums = tensor_args.pow_sums;
    TT_FATAL(!pow_sums.empty(), "ClipGrads: no partial sums");
    for (const auto& pow_sum : pow_sums) {
        check_device_tensor(pow_sum, "ClipGrads", "partial sum", {.dtypes = {tt::tt_metal::DataType::FLOAT32}});
        const auto& shape = pow_sum.logical_shape();
        TT_FATAL(
            shape.rank() == 4U && shape[1] == 1U && shape[2] == 1U && shape[3] == 1U,
            "ClipGrads: partial sums must be [k, 1, 1, 1], one value per tile, got {}",
            shape);
        // The reader counts partials in 32x32 tiles of the padded shape, so other tiles would miscount them.
        check_default_tile(pow_sum, "ClipGrads", "partial sum");
        check_tile_padding(pow_sum, "ClipGrads", "partial sum");
        TT_FATAL(
            pow_sum.memory_config() == pow_sums.front().memory_config(),
            "ClipGrads: all partial sums must share one memory config");
        check_same_device(pow_sum, pow_sums.front(), "ClipGrads", "partial sum", "first partial sum");
    }
    check_grads(tensor_args.grads, "ClipGrads");
    if (!tensor_args.grads.empty()) {
        check_same_device(tensor_args.grads.front(), pow_sums.front(), "ClipGrads", "gradients", "partial sums");
    }
    check_p(args.p, "ClipGrads");
}

ClipGradsSpecReturn ClipGradsDeviceOperation::compute_output_specs(
    const ClipGradsAttributes& /*args*/, const ClipGradsTensorArgs& tensor_args) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1U, 1U}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, tensor_args.pow_sums.front().memory_config()));
}

ClipGradsTensorReturn ClipGradsDeviceOperation::create_output_tensors(
    const ClipGradsAttributes& args, const ClipGradsTensorArgs& tensor_args) {
    return ttnn::create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.pow_sums.front().device());
}

// max_norm reaches the kernels only as a compute runtime arg, which ClipGradsProgramFactory::override_runtime_arguments
// re-applies on every cache hit, so it is left out of the key. p stays in it: it picks the kernels' code path.
ttsl::hash::hash_t ClipGradsDeviceOperation::compute_program_hash(
    const ClipGradsAttributes& args, const ClipGradsTensorArgs& tensor_args) {
    ClipGradsAttributes keyed_args = args;
    keyed_args.max_norm = 0.0F;
    return tt::tt_metal::operation::hash_operation<ClipGradsDeviceOperation>(keyed_args, tensor_args);
}

}  // namespace ttml::metal::ops::clip_grad_norm::device

namespace ttnn::prim {

ttml::metal::ops::clip_grad_norm::device::ClipGradsTensorReturn ttml_clip_grads(
    const std::vector<ttnn::Tensor>& grads, const std::vector<ttnn::Tensor>& pow_sums, float max_norm, float p) {
    using OperationType = ttml::metal::ops::clip_grad_norm::device::ClipGradsDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{.max_norm = max_norm, .p = p},
        OperationType::tensor_args_t{.grads = grads, .pow_sums = pow_sums});
}

}  // namespace ttnn::prim
