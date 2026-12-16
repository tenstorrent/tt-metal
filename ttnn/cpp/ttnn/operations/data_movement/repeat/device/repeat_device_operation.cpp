// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ttnn/operations/data_movement/repeat/device/repeat_program_factory_last_dim.hpp"
#include "ttnn/operations/data_movement/repeat/device/repeat_program_factory_higher_dim.hpp"
#include "ttnn/operations/data_movement/repeat/device/repeat_device_operation.hpp"
#include "ttnn/operations/data_movement/repeat/device/repeat_utils.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::prim {

RepeatDeviceOperation::program_factory_t RepeatDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /*tensor_args*/) {
    // m_tile_page_size_bytes > 0 -> higher-dim tile factory; else last-dim or higher-dim RM.
    if (operation_attributes.m_tile_page_size_bytes > 0) {
        return RepeatProgramFactoryHigherDim{};
    }
    if (operation_attributes.m_is_last_dim) {
        return RepeatProgramFactoryLastDim{};
    }
    return RepeatProgramFactoryHigherDim{};
}

void RepeatDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const Tensor& input_tensor_a = tensor_args.input;
    TT_FATAL(input_tensor_a.storage_type() == ttnn::StorageType::DEVICE, "Operands to repeat need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands need to be allocated in buffers on device!");

    if (operation_attributes.m_tile_page_size_bytes > 0) {
        TT_FATAL(input_tensor_a.layout() == tt::tt_metal::Layout::TILE, "Tile-native repeat requires TILE layout");
    } else {
        TT_FATAL(
            input_tensor_a.layout() == tt::tt_metal::Layout::ROW_MAJOR, "ROW_MAJOR repeat requires ROW_MAJOR layout");
        TT_FATAL(
            input_tensor_a.dtype() == tt::tt_metal::DataType::UINT16 or
                input_tensor_a.dtype() == tt::tt_metal::DataType::BFLOAT16 or
                input_tensor_a.dtype() == tt::tt_metal::DataType::UINT32 or
                input_tensor_a.dtype() == tt::tt_metal::DataType::INT32 or
                input_tensor_a.dtype() == tt::tt_metal::DataType::FLOAT32,
            "Can only work with UINT16, BFLOAT16, UINT32, INT32, FLOAT32 data types");
    }

    if (tensor_args.optional_output_tensor.has_value()) {
        const auto& out = tensor_args.optional_output_tensor.value();
        const auto& input_shape = input_tensor_a.logical_shape();
        auto expected_shape = input_shape;
        const int32_t effective_repeat_dim =
            operation_attributes.m_repeat_dim >= 0
                ? operation_attributes.m_repeat_dim
                : (operation_attributes.m_is_last_dim ? static_cast<int32_t>(input_shape.rank()) - 1 : 1);
        expected_shape[effective_repeat_dim] *= operation_attributes.m_num_repeats;
        TT_FATAL(out.logical_shape() == expected_shape, "Repeat optional output shape mismatch");
        TT_FATAL(out.dtype() == input_tensor_a.dtype(), "Repeat optional output dtype mismatch");
        TT_FATAL(out.layout() == input_tensor_a.layout(), "Repeat optional output layout mismatch");
        TT_FATAL(out.device() == input_tensor_a.device(), "Repeat optional output must be on the same device");
    }
}

RepeatDeviceOperation::spec_return_value_t RepeatDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& input_tensors) {
    if (input_tensors.optional_output_tensor.has_value()) {
        return input_tensors.optional_output_tensor->tensor_spec();
    }

    const auto& input_tensor_a = input_tensors.input;
    const auto& input_shape = input_tensor_a.logical_shape();
    auto output_shape = input_shape;
    // Fallback dim 1 = rep_dim slot in the higher-dim factory's collapsed (higher, rep_dim, lower, W) view.
    const int32_t effective_repeat_dim =
        operation_attributes.m_repeat_dim >= 0
            ? operation_attributes.m_repeat_dim
            : (operation_attributes.m_is_last_dim ? static_cast<int32_t>(input_shape.rank()) - 1 : 1);
    output_shape[effective_repeat_dim] *= operation_attributes.m_num_repeats;

    auto mem_config = operation_attributes.m_output_mem_config;
    if (mem_config.is_sharded()) {
        // Derive output shard_spec: user spec, scale input spec, or synthesise fresh.
        if (!mem_config.shard_spec().has_value()) {
            std::optional<tt::tt_metal::ShardSpec> derived;
            if (input_tensor_a.memory_config().is_sharded() && input_tensor_a.shard_spec().has_value()) {
                derived = operations::data_movement::repeat::adjust_repeat_shard_spec_to_shape(
                    *input_tensor_a.shard_spec(),
                    input_shape,
                    output_shape,
                    effective_repeat_dim,
                    operation_attributes.m_num_repeats);
            }
            if (!derived.has_value()) {
                derived = operations::data_movement::repeat::generate_repeat_shard_spec(
                    input_tensor_a, output_shape, mem_config.memory_layout(), mem_config.buffer_type());
            }
            if (derived.has_value()) {
                mem_config = MemoryConfig(mem_config.memory_layout(), mem_config.buffer_type(), derived);
            }
        }
    }
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::TensorLayout(
            input_tensor_a.dtype(), tt::tt_metal::PageConfig(input_tensor_a.layout()), mem_config));
}

RepeatDeviceOperation::tensor_return_value_t RepeatDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& input_tensors) {
    if (input_tensors.optional_output_tensor.has_value()) {
        return input_tensors.optional_output_tensor.value();
    }
    return create_device_tensor(
        compute_output_specs(operation_attributes, input_tensors), input_tensors.input.device());
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> RepeatDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor) {
    const auto& input_tensor = tensor_args.input;
    int ideal_dev_clock_cycles = operations::data_movement::common_tm_bw_model(input_tensor, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        {input_tensor}, output_tensor, ideal_dev_clock_cycles);
    return result;
}

RepeatDeviceOperation::tensor_return_value_t repeat(
    const Tensor& input,
    uint32_t m_num_repeats,
    bool m_is_last_dim,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    std::optional<Tensor> optional_output_tensor) {
    using OperationType = RepeatDeviceOperation;
    const auto attributes = [&](const tt::tt_metal::MemoryConfig& mem_config) {
        return OperationType::operation_attributes_t{
            .m_num_repeats = m_num_repeats, .m_is_last_dim = m_is_last_dim, .m_output_mem_config = mem_config};
    };
    return ttnn::operations::data_movement::launch_with_aligned_shard_rows(
        input,
        output_mem_config,
        optional_output_tensor,
        [&] {
            return OperationType::compute_output_specs(
                attributes(output_mem_config),
                OperationType::tensor_args_t{.input = input, .optional_output_tensor = optional_output_tensor});
        },
        [&](const Tensor& launch_input, const std::optional<tt::tt_metal::MemoryConfig>& explicit_mem_config) {
            return ttnn::device_operation::launch<OperationType>(
                attributes(explicit_mem_config.value_or(output_mem_config)),
                OperationType::tensor_args_t{
                    .input = launch_input,
                    .optional_output_tensor = explicit_mem_config.has_value() ? std::nullopt : optional_output_tensor});
        });
}

RepeatDeviceOperation::tensor_return_value_t repeat_tile(
    const Tensor& input,
    uint32_t num_repeats,
    int32_t repeat_dim,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    uint32_t tile_higher_pages,
    uint32_t tile_rep_dim_pages,
    uint32_t tile_lower_pages,
    uint32_t tile_page_size_bytes,
    std::optional<Tensor> optional_output_tensor) {
    using OperationType = RepeatDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .m_num_repeats = num_repeats,
            .m_is_last_dim = false,
            .m_output_mem_config = output_mem_config,
            .m_tile_higher_pages = tile_higher_pages,
            .m_tile_rep_dim_pages = tile_rep_dim_pages,
            .m_tile_lower_pages = tile_lower_pages,
            .m_tile_page_size_bytes = tile_page_size_bytes,
            .m_repeat_dim = repeat_dim},
        OperationType::tensor_args_t{.input = input, .optional_output_tensor = std::move(optional_output_tensor)});
}
}  // namespace ttnn::prim
