// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "concat_program_factory.hpp"
#include "concat_s2s_tiled_program_factory.hpp"
#include "concat_s2s_rm_program_factory.hpp"
#include "concat_s2s_multi_program_factory.hpp"
#include "concat_block_sharded_program_factory.hpp"
#include "concat_tiled_unaligned_program_factory.hpp"
#include "concat_tiled_row_shift_program_factory.hpp"

#include "concat_device_operation_types.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operation.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::prim {

struct ConcatDeviceOperation {
    using operation_attributes_t = ConcatParams;
    using tensor_args_t = ConcatInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<
        ConcatProgramFactory,
        ConcatS2STiledProgramFactory,
        ConcatS2SRMProgramFactory,
        ConcatS2SMultiProgramFactory,
        ConcatBlockShardedProgramFactory,
        ConcatTiledUnalignedProgramFactory,
        ConcatTiledRowShiftProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);

    // A zero-volume output has nothing to write, and the program factories divide by its empty dims.
    static bool skip_launch(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        const tensor_return_value_t& output) {
        if (output.logical_shape().volume() != 0) {
            return false;
        }
        validate_on_program_cache_miss(operation_attributes, tensor_args);
        return true;
    }

    static tt::tt_metal::operation::OpPerformanceModelGeneral<std::vector<Tensor>> create_op_performance_model(
        const std::vector<Tensor>& input_tensors,
        const std::vector<std::optional<const Tensor>>& optional_input_tensors,
        std::vector<Tensor>& output_tensors);
};

}  // namespace ttnn::prim

namespace ttnn::prim {
ttnn::prim::ConcatDeviceOperation::tensor_return_value_t concat(
    const std::vector<Tensor>& input_tensors,
    std::int64_t dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<ttnn::CoreRangeSet>& sub_core_grids = std::nullopt,
    bool runtime_shapes = false);
}  // namespace ttnn::prim

namespace ttnn::operations::data_movement {

// Ref: https://pytorch.org/docs/stable/generated/torch.cat.html#torch.cat
// Notes: Non-empty tensors provided must have the same shape, except in the cat dimension.
Tensor concat_impl(
    const std::vector<Tensor>& input_tensors,
    std::int64_t dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<ttnn::CoreRangeSet>& sub_core_grids = std::nullopt,
    bool runtime_shapes = false);

// Max buffer alignment across inputs and the resolved output buffer type (RM width-concat NOC rule).
uint32_t rm_width_concat_common_alignment(
    const std::vector<Tensor>& tensors, const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::operations::data_movement
