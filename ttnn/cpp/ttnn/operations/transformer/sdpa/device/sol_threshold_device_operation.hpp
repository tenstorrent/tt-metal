// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "ttnn/operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_threshold_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_threshold_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

struct SolThresholdDeviceOperation {
    using operation_attributes_t = SolThresholdParams;
    using tensor_args_t = SolThresholdInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;
    using program_factory_t = std::variant<SolThresholdMeshWorkloadFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

ttnn::Tensor sol_threshold(
    const ttnn::Tensor& q_bar,
    const ttnn::Tensor& kc,
    std::size_t local_seq_len,
    std::size_t logical_n,
    uint32_t ring_size,
    float tau,
    float scale,
    const std::string& thresh_type = "diag",
    uint32_t block_size = 64,
    const std::optional<ttnn::Tensor>& logical_n_tensor = std::nullopt,
    std::optional<CoreCoord> compute_grid_size = std::nullopt);

}  // namespace ttnn::prim
