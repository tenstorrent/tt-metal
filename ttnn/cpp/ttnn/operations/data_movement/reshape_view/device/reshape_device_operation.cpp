// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/reshape_view/device/reshape_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::prim {

ReshapeViewDeviceOperation::program_factory_t ReshapeViewDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.input.layout() == Layout::ROW_MAJOR) {
        return ReshapeViewRMProgramFactory{};
    }
    if (reshape_view_tiled_keeps_last_dim(operation_attributes, tensor_args.input)) {
        return ReshapeViewTiledRowsProgramFactory{};
    }
    return ReshapeViewTiledProgramFactory{};
}

void ReshapeViewDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    const Tensor& input_tensor_a = tensor_args.input;
    TT_FATAL(input_tensor_a.storage_type() == StorageType::DEVICE, "Operands to reshape need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands need to be allocated in buffers on device!");
    TT_FATAL(
        input_tensor_a.dtype() == DataType::BFLOAT16 or input_tensor_a.dtype() == DataType::UINT32 or
            input_tensor_a.dtype() == DataType::FLOAT32 or input_tensor_a.dtype() == DataType::INT32 or
            input_tensor_a.dtype() == DataType::UINT8,
        "Can only work with bfloat16/float32 or int32/uint32/uint8 tensors");
}

ReshapeViewDeviceOperation::spec_return_value_t ReshapeViewDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return tt::tt_metal::TensorSpec(
        operation_attributes.logical_output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            tensor_args.input.dtype(),
            tt::tt_metal::PageConfig(tensor_args.input.layout()),
            operation_attributes.output_mem_config,
            operation_attributes.logical_output_shape,
            operation_attributes.padded_output_shape));
}

ttnn::Tensor ReshapeViewDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

ttsl::hash::hash_t ReshapeViewDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    log_trace(tt::LogOp, "ReshapeViewDeviceOperation::compute_program_hash is called");

    auto program_factory = select_program_factory(operation_attributes, tensor_args);
    const uint32_t num_dest_write_slots = std::holds_alternative<ReshapeViewRMProgramFactory>(program_factory)
                                              ? reshape_rm_num_dest_write_slots(operation_attributes, tensor_args)
                                              : 0u;

    if (std::holds_alternative<ReshapeViewTiledRowsProgramFactory>(program_factory) &&
        reshape_view_tiled_rows_is_shape_free(operation_attributes, tensor_args.input)) {
        // The row counts and tile ranges are runtime args, and the program runs
        // on the whole grid; the key keeps the row (dtype and last dim) and the
        // buffers.
        const auto& input = tensor_args.input;
        return tt::tt_metal::operation::hash_operation<ReshapeViewDeviceOperation>(
            program_factory.index(),
            operation_attributes.output_mem_config,
            input.dtype(),
            input.memory_config(),
            input.logical_shape()[-1],
            input.padded_shape()[-1],
            input.tensor_spec().tile());
    }

    // On Quasar the tiled program's pair count can depend on the L1 free at build time, so two calls with the same
    // specs can need different programs.
    const uint32_t tiled_num_pairs =
        std::holds_alternative<ReshapeViewTiledProgramFactory>(program_factory)
            ? ReshapeViewTiledProgramFactory::num_pairs(operation_attributes, tensor_args.input)
            : 0u;

    // don't hash on operation_attributes_t::recreate_mapping_tensor
    return tt::tt_metal::operation::hash_operation<ReshapeViewDeviceOperation>(
        operation_attributes.logical_output_shape,
        operation_attributes.padded_output_shape,
        num_dest_write_slots,
        operation_attributes.output_mem_config,
        operation_attributes.sub_core_grid.has_value(),
        operation_attributes.sub_core_grid.has_value() ? operation_attributes.sub_core_grid.value()
                                                       : CoreRangeSet(CoreRange({0, 0}, {0, 0})),
        tensor_args,
        program_factory.index(),
        tiled_num_pairs);
}

ttnn::Tensor reshape_view(
    const Tensor& input,
    const ttnn::Shape& logical_output_shape,
    const ttnn::Shape& padded_output_shape,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    bool recreate_mapping_tensor,
    const std::optional<CoreRangeSet>& sub_core_grid,
    bool runtime_shapes) {
    return ttnn::device_operation::launch<ReshapeViewDeviceOperation>(
        ReshapeViewParams{
            logical_output_shape,
            padded_output_shape,
            output_mem_config,
            recreate_mapping_tensor,
            sub_core_grid,
            runtime_shapes},
        ReshapeViewInputs{input});
}

}  // namespace ttnn::prim
