// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_strided_copy_device_operation_types.hpp"
#include "aten_strided_copy_program_factory.hpp"

namespace ttnn::operations::aten_strided_copy {

// out[i_0, ..., i_{n-1}] = flat(src)[storage_offset + sum_k i_k * stride[k]], a new contiguous TILE tensor.
//
// Framework call order: create_output_tensors, compute_program_hash, then on a hit validate_on_program_cache_hit +
// the factory's override_runtime_arguments, on a miss validate_on_program_cache_miss + the factory's
// create_mesh_workload (every program from AtenStridedCopyProgramFactory::create_descriptor).
struct AtenStridedCopyDeviceOperation {
    using operation_attributes_t = AtenStridedCopyParams;
    using tensor_args_t = AtenStridedCopyInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenStridedCopyMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The support contract, the view bounds and the preallocated output.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // An equal key already passed the miss checks; only the output's aliasing (an address) can differ.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    // The specs, size, output memory config and the solved plan's structure_hash; stride and storage_offset are
    // left out (the override writes every runtime-arg value they change), as generic_op's descriptor hash did.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python contract check:std::invalid_argument for a malformed view (ValueError), then UnsupportedAxisValue for
// dtype / layout / tile shape. The public entry calls it before anything is allocated.
void check_support(const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs);

}  // namespace ttnn::operations::aten_strided_copy

namespace ttnn::prim {

Tensor aten_strided_copy(
    const Tensor& src,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_strided_copy::AtenStridedCopyParams& params);

}  // namespace ttnn::prim
