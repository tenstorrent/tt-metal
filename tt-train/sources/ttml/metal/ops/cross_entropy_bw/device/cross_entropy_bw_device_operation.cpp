// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "cross_entropy_bw_device_operation.hpp"

#include "cross_entropy_bw_program_factory.hpp"
#include "metal/common/tensor_validation.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::cross_entropy_bw::device {

void CrossEntropyBackwardDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto& target_tensor = tensor_args.target;
    const auto& preallocated_output_tensor = tensor_args.preallocated_output;
    check_device_tensor(input_tensor, "CrossEntropyBackward", "Input");
    check_device_tensor(
        target_tensor,
        "CrossEntropyBackward",
        "Target",
        {.dtypes = {tt::tt_metal::DataType::UINT32}, .layout = tt::tt_metal::Layout::ROW_MAJOR});

    // The reader walks one row-major target page per batch-channel slice of the input
    // (page = tile_row / Ht over NC * Ht rows) and sizes each page read from the target's
    // inner dim. Pinning both the target's page width and its page count to the input keeps
    // every page index the reader can form inside the target allocation.
    const auto& target_shape = target_tensor.logical_shape();
    TT_FATAL(
        target_shape[-1] == input_tensor.logical_shape()[-2],
        "CrossEntropyBackward: target inner dim ({}) must equal input sequence dim ({})",
        target_shape[-1],
        input_tensor.logical_shape()[-2]);
    const auto& input_padded_shape = input_tensor.padded_shape();
    const uint64_t input_nc_pages =
        input_padded_shape.volume() / (static_cast<uint64_t>(input_padded_shape[-2]) * input_padded_shape[-1]);
    const uint64_t target_pages = target_shape.volume() / target_shape[-1];
    TT_FATAL(
        target_pages == input_nc_pages,
        "CrossEntropyBackward: target must supply one page per input batch-channel slice, got {} page(s) for {} "
        "slice(s)",
        target_pages,
        input_nc_pages);

    if (preallocated_output_tensor.has_value()) {
        check_device_tensor(preallocated_output_tensor.value(), "CrossEntropyBackward", "Preallocated Output");
    }
}

CrossEntropyBackwardDeviceOperation::spec_return_value_t CrossEntropyBackwardDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }
    auto input_logical_shape = tensor_args.input.logical_shape();
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(input_logical_shape),
        tt::tt_metal::TensorLayout(
            tensor_args.input.dtype(), tt::tt_metal::Layout::TILE, tensor_args.input.memory_config()));
}

CrossEntropyBackwardDeviceOperation::tensor_return_value_t CrossEntropyBackwardDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    tensor_return_value_t output_tensor;

    spec_return_value_t output_specs = compute_output_specs(args, tensor_args);

    if (tensor_args.preallocated_output.has_value()) {
        output_tensor = tensor_args.preallocated_output.value();
    } else {
        output_tensor = ttnn::create_device_tensor(output_specs, tensor_args.input.device());
    }

    return output_tensor;
}

// Hashes what the default key hashes (every attribute, the full spec of every tensor, which optional tensors are
// passed). It is custom only to skip the canonical key string the default key also builds on every dispatch.
ttsl::hash::hash_t CrossEntropyBackwardDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return tt::tt_metal::operation::hash_operation<CrossEntropyBackwardDeviceOperation>(args, tensor_args);
}

}  // namespace ttml::metal::ops::cross_entropy_bw::device

namespace ttnn::prim {

ttml::metal::ops::cross_entropy_bw::device::CrossEntropyBackwardDeviceOperation::tensor_return_value_t
ttml_cross_entropy_bw(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& target_tensor,
    float scaler,
    const std::optional<ttnn::Tensor>& preallocated_output,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    using OperationType = ttml::metal::ops::cross_entropy_bw::device::CrossEntropyBackwardDeviceOperation;

    auto operation_attributes =
        OperationType::operation_attributes_t{.scaler = scaler, .sub_core_grids = sub_core_grids};
    auto tensor_args = OperationType::tensor_args_t{
        .input = input_tensor,
        .target = target_tensor,
        .preallocated_output = preallocated_output,
    };

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
