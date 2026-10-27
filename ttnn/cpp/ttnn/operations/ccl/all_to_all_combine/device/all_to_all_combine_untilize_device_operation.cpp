// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_combine_untilize_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::ccl {

void AllToAllCombineUntilizeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& metadata_tensor = tensor_args.metadata_tensor;
    const auto& mapping_tensor = tensor_args.mapping_tensor;

    TT_FATAL(input_tensor.layout() == tt::tt_metal::Layout::TILE, "Input tensor must be in tile layout");
    TT_FATAL(input_tensor.dtype() == tt::tt_metal::DataType::BFLOAT16, "Input tensor must be bfloat16");
    TT_FATAL(!input_tensor.memory_config().is_sharded(), "Input tensor must be interleaved");
    TT_FATAL(
        metadata_tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR, "Metadata tensor must be in row major layout");
    TT_FATAL(metadata_tensor.dtype() == tt::tt_metal::DataType::UINT16, "Metadata tensor must be uint16");
    TT_FATAL(mapping_tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR, "Mapping tensor must be in row major layout");
    TT_FATAL(mapping_tensor.dtype() == tt::tt_metal::DataType::UINT16, "Mapping tensor must be uint16");
    // The planners read mapping and metadata one DRAM bank at a time.
    for (const auto* tensor : {&metadata_tensor, &mapping_tensor}) {
        TT_FATAL(
            tensor->memory_config() == ttnn::DRAM_MEMORY_CONFIG,
            "Metadata and mapping tensors must be DRAM interleaved, got {}",
            tensor->memory_config());
    }
    TT_FATAL(!operation_attributes.output_mem_config.is_sharded(), "Output memory config must not be sharded");
    TT_FATAL(
        operation_attributes.worker_core_range_set.ranges().size() == 1,
        "Worker cores must form one rectangle (the hit-block list is multicast to it), got {}",
        operation_attributes.worker_core_range_set);

    const auto& input_shape = input_tensor.logical_shape();
    const auto& metadata_shape = metadata_tensor.logical_shape();
    const auto& mapping_shape = mapping_tensor.logical_shape();
    TT_FATAL(
        input_shape.rank() == 4 && metadata_shape.rank() == 4 && mapping_shape.rank() == 4,
        "Input, metadata, and mapping tensors must all be rank 4");

    const auto num_devices = input_tensor.device()->get_view().num_devices();
    const uint32_t experts = mapping_shape[2];
    TT_FATAL(experts % num_devices == 0, "Experts {} must be evenly divisible by devices {}", experts, num_devices);
    TT_FATAL(
        input_shape[0] == experts / num_devices,
        "Input dim 0 {} must be the experts per device {} (all_to_all_combine without local_reduce)",
        input_shape[0],
        experts / num_devices);

    // all_to_all_combine reads row slot * B * S + token of the input, so each expert's rows are the B * S tokens.
    const uint32_t tokens = metadata_shape[1] * metadata_shape[2];
    TT_FATAL(
        input_shape[1] * input_shape[2] == tokens,
        "Input rows per expert {} must equal the metadata tokens {}",
        input_shape[1] * input_shape[2],
        tokens);
    // Tile padding sits at the end of each (expert, B) slice of S rows; with B == 1 that is the end of the expert's
    // tokens, which the kernels handle. Padding between B slices is not supported.
    const bool rows_padded_between_batches = input_shape[1] > 1 && input_shape[2] % TILE_HEIGHT != 0;
    TT_FATAL(
        !rows_padded_between_batches,
        "Input dim 2 {} must be a multiple of the tile height {} when dim 1 ({}) is above 1",
        input_shape[2],
        TILE_HEIGHT,
        input_shape[1]);

    const uint32_t tiles_per_row = input_shape[3] / TILE_WIDTH;
    TT_FATAL(input_shape[3] % TILE_WIDTH == 0, "Hidden size {} must be a multiple of the tile width", input_shape[3]);
    TT_FATAL(
        operation_attributes.num_width_chunks > 0 && tiles_per_row % operation_attributes.num_width_chunks == 0,
        "num_width_chunks {} must divide the {} tiles of a row",
        operation_attributes.num_width_chunks,
        tiles_per_row);
}

void AllToAllCombineUntilizeDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& /*tensor_args*/) {}

AllToAllCombineUntilizeDeviceOperation::spec_return_value_t
AllToAllCombineUntilizeDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::tt_metal;
    const auto& input_tensor = tensor_args.input_tensor;
    return TensorSpec(
        input_tensor.logical_shape(),
        TensorLayout(input_tensor.dtype(), PageConfig(Layout::ROW_MAJOR), operation_attributes.output_mem_config));
}

AllToAllCombineUntilizeDeviceOperation::tensor_return_value_t
AllToAllCombineUntilizeDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor.device());
}

}  // namespace ttnn::operations::ccl

namespace ttnn::prim {
ttnn::Tensor all_to_all_combine_untilize(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& expert_mapping_tensor,
    const ttnn::Tensor& expert_metadata_tensor,
    const ttnn::MemoryConfig& memory_config,
    const uint32_t num_width_chunks,
    const CoreRangeSet& worker_core_range_set) {
    using OperationType = ttnn::operations::ccl::AllToAllCombineUntilizeDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .output_mem_config = memory_config,
            .num_width_chunks = num_width_chunks,
            .worker_core_range_set = worker_core_range_set,
        },
        OperationType::tensor_args_t{
            .input_tensor = input_tensor,
            .mapping_tensor = expert_mapping_tensor,
            .metadata_tensor = expert_metadata_tensor});
}
}  // namespace ttnn::prim
