// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "ttnn/operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_pool_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_pool_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

struct SolPoolDeviceOperation {
    using operation_attributes_t = SolPoolParams;
    using tensor_args_t = SolPoolInputs;
    using spec_return_value_t = SolPoolResultSpec;
    using tensor_return_value_t = SolPoolResult;
    using program_factory_t = std::variant<SolPoolMeshWorkloadFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

SolPoolResult sol_pool(
    const ttnn::Tensor& input_q,
    const ttnn::Tensor& input_k,
    const ttnn::Tensor& input_v,
    std::size_t logical_n,
    uint32_t block_size = 64,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    const std::optional<ttnn::Tensor>& logical_n_tensor = std::nullopt,
    std::optional<CoreCoord> compute_grid_size = std::nullopt,
    bool pack_kvc = false);

}  // namespace ttnn::prim
