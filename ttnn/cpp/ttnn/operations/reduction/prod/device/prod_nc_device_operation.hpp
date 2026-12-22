// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "prod_nc_device_operation_types.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/command_list_params.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

#include <variant>

namespace ttnn::prim {

struct ProdNcDeviceOperation {
    using operation_attributes_t = ProdNcParams;
    using tensor_args_t = ProdNcInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ProdNcProgramFactory {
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

    using program_factory_t = std::variant<ProdNcProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);
};

ttnn::Tensor prod_nc(
    const ttnn::Tensor& input,
    const ttnn::Tensor& output,
    int64_t dim,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    bool fast_and_approximate_mode = false);

}  // namespace ttnn::prim
