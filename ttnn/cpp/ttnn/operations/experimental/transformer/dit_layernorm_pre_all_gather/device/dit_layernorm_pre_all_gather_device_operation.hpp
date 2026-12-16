// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

#include "dit_layernorm_pre_all_gather_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct PreAllGatherWelfordProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const DitLayernormPreAllGatherParams& operation_attributes,
        const DitLayernormPreAllGatherInputs& tensor_args,
        Tensor& output);
};

struct PreAllGatherDeviceOperation {
    using operation_attributes_t = DitLayernormPreAllGatherParams;
    using tensor_args_t = DitLayernormPreAllGatherInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<PreAllGatherWelfordProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor dit_layernorm_pre_all_gather(
    const Tensor& input,
    const Tensor& recip_tensor,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const tt::tt_metal::MemoryConfig& memory_config);

}  // namespace ttnn::prim
