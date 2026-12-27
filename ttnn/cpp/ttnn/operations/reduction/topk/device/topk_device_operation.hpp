// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

#include "ttnn/operations/reduction/topk/device/topk_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/command_list_params.hpp"

#include <optional>
#include <tuple>
#include <variant>

namespace ttnn::prim {

struct TopKDeviceOperation {
    using operation_attributes_t = TopkParams;
    using tensor_args_t = TopkInputs;
    using spec_return_value_t = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    // Values, indices, then the multi-core factory's gathered values and gathered indices: L1 tensors sharded on
    // its final core (see TopKMultiCoreProgramFactory::create_gather_tensors), absent for the single-core factory
    // and the indices one in fused-key mode. ttnn::prim::topk returns the first two.
    using tensor_return_value_t = std::tuple<Tensor, Tensor, std::optional<Tensor>, std::optional<Tensor>>;

    struct TopKSingleCoreProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
        static ttnn::command_list::CmdListBindings map_cmd_list_parameters(
            const operation_attributes_t&,
            const tensor_args_t&,
            const tt::tt_metal::ProgramSpec&,
            const tt::tt_metal::ProgramRunArgs&);
    };

    struct TopKMultiCoreProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
        static std::tuple<std::optional<Tensor>, std::optional<Tensor>> create_gather_tensors(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            const Tensor& index_tensor);
    };

    using program_factory_t = std::variant<TopKSingleCoreProgramFactory, TopKMultiCoreProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::prim

namespace ttnn::prim {
std::tuple<ttnn::Tensor, ttnn::Tensor> topk(
    const Tensor& input_tensor,
    uint32_t k,
    int8_t dim,
    bool largest,
    bool sorted,
    bool stable,
    const tt::tt_metal::MemoryConfig& memory_config,
    const tt::tt_metal::CoreRangeSet& sub_core_grids,
    const std::optional<Tensor>& indices_tensor = std::nullopt,
    const std::optional<std::tuple<Tensor, Tensor>>& preallocated_output_tensors = std::nullopt,
    std::optional<uint32_t> output_k = std::nullopt,
    std::optional<uint32_t> prefetcher_signal_addr = std::nullopt);
}  // namespace ttnn::prim
