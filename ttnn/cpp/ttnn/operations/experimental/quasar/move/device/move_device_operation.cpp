// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_device_operation.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::prim::qsr {

MoveDeviceOperation::program_factory_t MoveDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /*tensor_args*/) {
    switch (operation_attributes.move_op_parallelization_strategy) {
        case MoveOpParallelizationStrategy::MULTI_CORE_SHARDED: return MoveShardedProgramFactory{};
        case MoveOpParallelizationStrategy::MULTI_CORE_OVERLAP: return MoveOverlapProgramFactory{};
        case MoveOpParallelizationStrategy::MULTI_CORE: return MoveProgramFactory{};
        default: TT_FATAL(false, "Invalid move operation parallelization strategy");
    }
}

void MoveDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const Tensor& input_tensor = tensor_args.input_tensor;
    const Tensor& output_tensor = tensor_args.output_tensor;

    validate_on_program_cache_hit(operation_attributes, tensor_args);

    TT_FATAL(
        input_tensor.dtype() == output_tensor.dtype(),
        "ttnn.move: input and output tensors must have the same dtype. Input dtype: {}, Output dtype: {}",
        input_tensor.dtype(),
        output_tensor.dtype());

    if (operation_attributes.move_op_parallelization_strategy == MoveOpParallelizationStrategy::MULTI_CORE_SHARDED) {
        TT_FATAL(
            input_tensor.memory_config().is_sharded(),
            "ttnn.move: MULTI_CORE_SHARDED strategy requires input tensor to be sharded. Got memory layout: {}",
            input_tensor.memory_config().memory_layout());

        TT_FATAL(
            input_tensor.shard_spec().has_value(),
            "ttnn.move: MULTI_CORE_SHARDED strategy requires input tensor to have shard spec");

        TT_FATAL(
            operation_attributes.output_mem_config.is_sharded(),
            "ttnn.move: MULTI_CORE_SHARDED strategy requires output memory config to be sharded. Got memory layout: {}",
            operation_attributes.output_mem_config.memory_layout());

        TT_FATAL(
            output_tensor.shard_spec().has_value(),
            "ttnn.move: MULTI_CORE_SHARDED strategy requires output tensor to have shard spec");
    }

    if (operation_attributes.move_op_parallelization_strategy == MoveOpParallelizationStrategy::MULTI_CORE_OVERLAP) {
        auto compute_with_storage_grid_size = input_tensor.device()->compute_with_storage_grid_size();
        TT_FATAL(
            (compute_with_storage_grid_size.x > 1 and compute_with_storage_grid_size.y > 1),
            "ttnn.move: MULTI_CORE_OVERLAP strategy requires at least 2x2 compute grid. Got: {}x{}",
            compute_with_storage_grid_size.x,
            compute_with_storage_grid_size.y);
    }
}

void MoveDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const Tensor& input_tensor = tensor_args.input_tensor;
    const Tensor& output_tensor = tensor_args.output_tensor;

    // Validate tensors are located on device with valid buffers
    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "ttnn.move: input tensor must be on device on cache hit. Got storage type: {}",
        input_tensor.storage_type());

    TT_FATAL(input_tensor.is_allocated(), "ttnn.move: input tensor buffer must be allocated on cache hit");

    TT_FATAL(
        output_tensor.storage_type() == StorageType::DEVICE,
        "ttnn.move: output tensor must be on device on cache hit. Got storage type: {}",
        output_tensor.storage_type());

    TT_FATAL(output_tensor.is_allocated(), "ttnn.move: output tensor buffer must be allocated on cache hit");

    // MULTI_CORE stages pages through a DFB placed at the bottom of the program-local L1 region. ttnn.move has
    // already freed the input (it is a ghost view), so the DFB allocator and its clash check do not see it: if an
    // L1 input starts below the end of the staging region, the staging writes would overwrite input pages before
    // they are read. Checked here (it depends on buffer addresses, so also on a cache hit) rather than risk a
    // silently corrupted move.
    if (operation_attributes.move_op_parallelization_strategy == MoveOpParallelizationStrategy::MULTI_CORE &&
        input_tensor.mesh_buffer().device_local_config().buffer_type == tt::tt_metal::BufferType::L1) {
        const auto& allocator = *input_tensor.device()->allocator();
        const uint64_t staging_start = tt::align(
            allocator.get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
            allocator.get_alignment(tt::tt_metal::BufferType::DRAM));
        const uint64_t staging_end =
            staging_start + (static_cast<uint64_t>(MoveProgramFactory::num_staging_entries) *
                             MoveProgramFactory::staging_entry_size(input_tensor, output_tensor));
        const uint64_t input_address = input_tensor.mesh_buffer().address();
        TT_FATAL(
            input_address >= staging_end,
            "ttnn.move: the L1 input at address {} is too low in L1 to move: its staging buffer would occupy [{}, {}) "
            "and overwrite input data before it is read. Free some L1 below the input, or move it from a "
            "higher address.",
            input_address,
            staging_start,
            staging_end);
    }
}

MoveDeviceOperation::spec_return_value_t MoveDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    // Output spec is same as output tensor spec
    return tensor_args.output_tensor.tensor_spec();
}

MoveDeviceOperation::tensor_return_value_t MoveDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    // Output tensor is already created and passed in tensor_args
    return tensor_args.output_tensor;
}

tt::tt_metal::operation::OpPerformanceModelGeneral<MoveDeviceOperation::tensor_return_value_t>
MoveDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& output_tensor = tensor_return_value;
    const int ideal_dev_clock_cycles = operations::data_movement::common_tm_bw_model(input_tensor, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        {input_tensor}, output_tensor, ideal_dev_clock_cycles);
    return result;
}

}  // namespace ttnn::prim::qsr

namespace ttnn::prim::qsr {
ttnn::prim::qsr::MoveDeviceOperation::tensor_return_value_t move(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const ttnn::prim::qsr::MoveOpParallelizationStrategy& move_op_parallelization_strategy,
    bool src_and_dst_overlap) {
    using OperationType = ttnn::prim::qsr::MoveDeviceOperation;
    bool backwards = false;
    if (move_op_parallelization_strategy == ttnn::prim::qsr::MoveOpParallelizationStrategy::MULTI_CORE) {
        const auto* src_buffer = &input_tensor.mesh_buffer();
        const auto* dst_buffer = &output_tensor.mesh_buffer();
        // Walk pages backwards whenever dst sits above an overlapping src in the same memory (L1 or DRAM), so each
        // src page is read before a dst write can reach it.
        const bool src_and_dst_same_memory =
            src_buffer->device_local_config().buffer_type == dst_buffer->device_local_config().buffer_type;
        const uint32_t src_base = src_buffer->address();
        const uint32_t dst_base = dst_buffer->address();
        const uint32_t copy_size_bytes = dst_buffer->device_local_size();
        const bool ranges_overlap = (src_base < dst_base + copy_size_bytes) && (dst_base < src_base + copy_size_bytes);
        backwards = src_and_dst_same_memory && ranges_overlap && (dst_base > src_base);
    }
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .output_mem_config = output_mem_config,
            .move_op_parallelization_strategy = move_op_parallelization_strategy,
            .backwards = backwards,
            .single_core =
                move_op_parallelization_strategy == ttnn::prim::qsr::MoveOpParallelizationStrategy::MULTI_CORE &&
                src_and_dst_overlap},
        OperationType::tensor_args_t{.input_tensor = input_tensor, .output_tensor = output_tensor});
}
}  // namespace ttnn::prim::qsr
