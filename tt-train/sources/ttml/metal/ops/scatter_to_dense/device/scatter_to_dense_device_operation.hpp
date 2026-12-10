// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "metal/ttnn_all_includes.hpp"
#include "scatter_to_dense_device_operation_types.hpp"
#include "scatter_to_dense_program_factory.hpp"

namespace ttml::metal::ops::scatter_to_dense::device {

struct ScatterToDenseDeviceOperation {
    using operation_attributes_t = ttml::metal::ops::scatter_to_dense::device::operation_attributes_t;
    using tensor_args_t = ttml::metal::ops::scatter_to_dense::device::tensor_args_t;
    using spec_return_value_t = ttml::metal::ops::scatter_to_dense::device::spec_return_value_t;
    using tensor_return_value_t = ttml::metal::ops::scatter_to_dense::device::tensor_return_value_t;
    using program_factory_t = std::variant<ScatterToDenseProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttml::metal::ops::scatter_to_dense::device

namespace ttnn::prim {

// A dense [N, 1, S, local_V] TILE bf16 tensor, zero except each row's ids that fall in this device's vocabulary window
// (see ScatterToDenseParams), which receive their values (1.0 without values). One write per output tile.
ttml::metal::ops::scatter_to_dense::device::ScatterToDenseDeviceOperation::tensor_return_value_t ttml_scatter_to_dense(
    const ttnn::Tensor& ids,
    const std::optional<ttnn::Tensor>& values,
    uint32_t k,
    uint32_t local_V,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    uint32_t first_v = 0U);

}  // namespace ttnn::prim
