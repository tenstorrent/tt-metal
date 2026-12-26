// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "moe_gate_mm_device_operation_types.hpp"

namespace ttnn::operations::experimental::deepseek::moe::moe_gate_mm {

struct MoEGateMMDeviceOperation {
    using operation_attributes_t = moe_gate_mm::operation_attributes_t;
    using tensor_args_t = moe_gate_mm::tensor_args_t;
    using spec_return_value_t = moe_gate_mm::spec_return_value_t;
    using tensor_return_value_t = moe_gate_mm::tensor_return_value_t;

    struct ProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);

        static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_coordinate = std::nullopt);
    };
    using program_factory_t = std::variant<ProgramFactory>;

    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);

    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& input_tensor,
        const Tensor& w_tensor,
        const Tensor& output_tensor,
        uint32_t layer_id,
        uint32_t column_id);
};

}  // namespace ttnn::operations::experimental::deepseek::moe::moe_gate_mm
