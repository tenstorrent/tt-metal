// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>

#include "ozaki_slice_b_device_operation_types.hpp"
#include "ozaki_slice_b_program_factory.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiSliceBDeviceOperation {
    using operation_attributes_t = OzakiSliceBParams;
    using tensor_args_t = OzakiSliceBInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<OzakiSliceBProgramFactory>;

    static void validate_on_program_cache_hit(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& weight_tensor,
        uint32_t num_slices_b,
        uint32_t bits_b,
        bool transpose_b,
        const std::optional<MemoryConfig>& memory_config,
        const std::optional<CoreRangeSet>& sub_core_grids);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
