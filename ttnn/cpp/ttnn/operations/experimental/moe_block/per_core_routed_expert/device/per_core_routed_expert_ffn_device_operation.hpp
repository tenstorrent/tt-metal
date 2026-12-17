// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "per_core_routed_expert_ffn_program_factory.hpp"
#include "per_core_routed_expert_ffn_types.hpp"

#include <tt-metalium/experimental/program_descriptor_patching.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

struct PerCoreRoutedExpertFfnDeviceOperation {
    using operation_attributes_t = PerCoreRoutedExpertFfnParams;
    using tensor_args_t = PerCoreRoutedExpertFfnInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;
    using program_factory_t = std::variant<PerCoreRoutedExpertFfnProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // the attributes and tensors, and the L1 free for the circular buffers (the program's unit size follows it)
    // Row-free: x's, x_tail's and x_row_index's row counts leave the hash; the reader's row words are rewritten on
    // each cache hit.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::vector<tt::tt_metal::DynamicRuntimeArg> get_dynamic_runtime_args(
        const operation_attributes_t&,
        const tensor_args_t&,
        const tensor_return_value_t&,
        const std::optional<ttnn::MeshCoordinate>& = std::nullopt);
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

ttnn::Tensor per_core_routed_expert_moe(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& x_row_index,
    uint32_t max_rows_per_expert,
    ttnn::operations::experimental::moe_block::per_core_routed_expert::RoutedExpertActivation activation,
    tt::tt_metal::MathFidelity math_fidelity,
    const std::optional<ttnn::Tensor>& x_tail);

}  // namespace ttnn::prim
