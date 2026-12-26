// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/operation.hpp"
#include "ttnn/operations/data_movement/repeat/device/repeat_device_operation_types.hpp"
#include "ttnn/operations/data_movement/repeat/device/repeat_program_factory_last_dim.hpp"
#include "ttnn/operations/data_movement/repeat/device/repeat_program_factory_higher_dim.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

struct RepeatDeviceOperation {
    using operation_attributes_t = RepeatParams;
    using tensor_args_t = RepeatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<RepeatProgramFactoryLastDim, RepeatProgramFactoryHigherDim>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // A zero-volume output has nothing to write, and a program for it never completes.
    static bool skip_launch(
        const operation_attributes_t& /*operation_attributes*/,
        const tensor_args_t& /*tensor_args*/,
        const tensor_return_value_t& output) {
        return output.logical_shape().volume() == 0;
    }

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& input_tensors);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& input_tensors);

    static tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> create_op_performance_model(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& output_tensor);
};

RepeatDeviceOperation::tensor_return_value_t repeat(
    const Tensor& input,
    uint32_t m_num_repeats,
    bool m_is_last_dim,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    std::optional<Tensor> optional_output_tensor = std::nullopt);

RepeatDeviceOperation::tensor_return_value_t repeat_tile(
    const Tensor& input,
    uint32_t num_repeats,
    int32_t repeat_dim,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    uint32_t tile_higher_pages,
    uint32_t tile_rep_dim_pages,
    uint32_t tile_lower_pages,
    uint32_t tile_page_size_bytes,
    std::optional<Tensor> optional_output_tensor = std::nullopt);
}  // namespace ttnn::prim
