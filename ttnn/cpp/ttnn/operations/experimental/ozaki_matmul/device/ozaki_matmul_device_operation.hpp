// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <variant>

#include "ozaki_matmul_device_operation_types.hpp"
#include "ozaki_matmul_l1_resident_program_factory.hpp"
#include "ozaki_matmul_streaming_program_factory.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

struct OzakiMatmulDeviceOperation {
    using operation_attributes_t = OzakiMatmulParams;
    using tensor_args_t = OzakiMatmulInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t =
        std::variant<OzakiMatmulL1ResidentProgramFactory, OzakiMatmulStreamingProgramFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static ttsl::hash::hash_t compute_program_hash(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_hit(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static bool should_inline_slice_b(
        const Tensor& input_tensor,
        const Tensor& weight_tensor,
        const std::optional<Tensor>& bias_tensor,
        const std::optional<Tensor>& residual_tensor,
        OzakiActivation activation,
        uint32_t num_slices_a,
        uint32_t num_slices_b,
        uint32_t max_bit_sum,
        bool transpose_a,
        bool transpose_b,
        const std::optional<MemoryConfig>& memory_config,
        const std::optional<CoreRangeSet>& sub_core_grids);

    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& input_tensor,
        const Tensor& weight_sliced_tensor,
        const std::optional<Tensor>& bias_tensor,
        const std::optional<Tensor>& residual_tensor,
        OzakiActivation activation,
        uint32_t num_slices_a,
        uint32_t num_slices_b,
        uint32_t max_bit_sum,
        bool transpose_a,
        const std::optional<MemoryConfig>& memory_config,
        const std::optional<CoreRangeSet>& sub_core_grids,
        bool inline_slice_b = false,
        bool transpose_b = false);
};

}  // namespace ttnn::operations::experimental::ozaki_matmul
