// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "untilize_codegen_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "untilize_codegen_supported.hpp"
#include "untilize_codegen_cb_plan.hpp"

#include <tt_stl/reflection.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::prim {

void UntilizeCodegenDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // supported_by_codegen() is a scope predicate over layout/dtype/memory config, all of which
    // answer for a host tensor too, so the native op's structural preconditions must be asserted
    // here as well -- otherwise create_output_tensors()/the program factory reach input.device()
    // and input.buffer() first and fail on a null instead of on the established error.
    TT_FATAL(
        tensor_args.input.storage_type() == ttnn::StorageType::DEVICE, "Operands to untilize need to be on device!");
    TT_FATAL(tensor_args.input.is_allocated(), "Operands to untilize need to be allocated in buffers on device!");
    TT_FATAL(
        ttnn::operations::data_movement::untilize_codegen::supported_by_codegen(
            tensor_args.input, operation_attributes.output_mem_config),
        "UntilizeCodegenDeviceOperation invoked for a case not supported by the codegen implementation");
}

UntilizeCodegenDeviceOperation::spec_return_value_t UntilizeCodegenDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::tt_metal;
    const auto& input_tensor = tensor_args.input;
    DataType output_dtype = ttnn::operations::data_movement::untilize_output_dtype(input_tensor.dtype());

    const auto& logical_shape = input_tensor.logical_shape();
    const bool tile_aligned =
        logical_shape[-2] % tt::constants::TILE_HEIGHT == 0 && logical_shape[-1] % tt::constants::TILE_WIDTH == 0;
    if (!tile_aligned) {
        // Mirrors native UntilizeWithUnpaddingDeviceOperation::compute_output_specs: the writer
        // (build_with_unpadding) strips physical tile padding down to the logical shape, so the
        // output tensor is genuinely compact -- padded_shape == logical_shape, not the input's
        // tile-grid-rounded padded_shape.
        return TensorSpec(
            logical_shape,
            TensorLayout(output_dtype, PageConfig(Layout::ROW_MAJOR), operation_attributes.output_mem_config));
    }

    // Tile-aligned: same scheme as native UntilizeDeviceOperation::compute_output_specs. The
    // output keeps the input's PADDED shape (so the program factory can write in full physical
    // tile-rows), with only the logical_shape metadata cropping it back down on read.
    return TensorSpec(
        logical_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            output_dtype,
            PageConfig(Layout::ROW_MAJOR),
            operation_attributes.output_mem_config,
            logical_shape,
            input_tensor.padded_shape()));
}

UntilizeCodegenDeviceOperation::tensor_return_value_t UntilizeCodegenDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

// The CB tier is a function of the L1 that is free right now (choose_codegen_cb_plan samples it on
// every dispatch), so it is part of the cache key: an occupancy change that crosses a tier is a
// cache miss that rebuilds with the new depths, not a hit that replays a plan sized for L1 that is
// no longer free. Only the codegen tiers are ever keyed here -- a case for which no codegen plan
// fits is routed to the native prim by ttnn::untilize before it reaches this op.
ttsl::hash::hash_t UntilizeCodegenDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto chosen = untilize_codegen_detail::choose_codegen_cb_plan(operation_attributes, tensor_args);
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<UntilizeCodegenDeviceOperation>, operation_attributes, tensor_args, chosen.tier);
}

Tensor untilize_codegen(const Tensor& input, tt::tt_metal::MemoryConfig output_mem_config) {
    return ttnn::device_operation::launch<UntilizeCodegenDeviceOperation>(
        UntilizeCodegenOperationAttributes{
            .output_mem_config = std::move(output_mem_config),
            .llk2 = tt::tt_metal::experimental::llk2::Switch::at_launch()},
        UntilizeCodegenTensorArgs{.input = input});
}

}  // namespace ttnn::prim
