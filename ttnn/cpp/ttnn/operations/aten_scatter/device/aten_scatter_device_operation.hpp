// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_scatter_device_operation_types.hpp"
#include "aten_scatter_program_factory.hpp"

namespace ttnn::operations::aten_scatter {

// index_copy_ / scatter_ (and their reduce forms) written into x in place; the op returns x.
// The public entry (aten_scatter.cpp) checks the contract before launching; the device operation checks the
// devices and the preallocated output.
struct AtenScatterDeviceOperation {
    using operation_attributes_t = AtenScatterParams;
    using tensor_args_t = AtenScatterInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenScatterProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only the preallocated output's identity with x can differ on a hit.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    // Every attribute but value_bits (re-applied by override_runtime_arguments) plus the tensor specs.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::aten_scatter

namespace ttnn::prim {

Tensor aten_scatter(
    const Tensor& x,
    const Tensor& index,
    const std::optional<Tensor>& src,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_scatter::AtenScatterParams& params);

}  // namespace ttnn::prim
