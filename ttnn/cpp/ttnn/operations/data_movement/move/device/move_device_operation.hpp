// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include "ttnn/tensor/tensor.hpp"
#include "move_device_operation_types.hpp"
#include "move_program_factory.hpp"
#include "move_overlap_program_factory.hpp"
#include "move_sharded_program_factory.hpp"
#include "move_bank_split_program_factory.hpp"
#include "ttnn/operation.hpp"

namespace ttnn::prim {

struct MoveDeviceOperation {
    // Type aliases
    using operation_attributes_t = ttnn::prim::MoveOperationAttributes;
    using tensor_args_t = ttnn::prim::MoveTensorArgs;
    using tensor_return_value_t = Tensor;
    using spec_return_value_t = tt::tt_metal::TensorSpec;

    using program_factory_t = std::
        variant<MoveProgramFactory, MoveOverlapProgramFactory, MoveShardedProgramFactory, MoveBankSplitProgramFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_hit(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> create_op_performance_model(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);
};

}  // namespace ttnn::prim

namespace ttnn::prim {
ttnn::prim::MoveDeviceOperation::tensor_return_value_t move(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const ttnn::prim::MoveOpParallelizationStrategy& move_op_parallelization_strategy,
    uint32_t bank_split_pages_per_batch = 1);
}  // namespace ttnn::prim
