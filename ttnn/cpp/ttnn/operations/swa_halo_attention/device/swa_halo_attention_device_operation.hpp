// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "swa_halo_attention_device_operation_types.hpp"
#include "swa_halo_attention_program_factory.hpp"

namespace ttnn::operations::swa_halo_attention {

// MiMo-V2-Flash sliding-window attention fused with the SP halo exchange and the update of the slot's KV ring.
// One program per mesh coordinate (SwaHaloAttentionMeshWorkloadFactory); slot / start / end are device scalars, so
// the compiled workload depends only on the shapes, scale, num_links, cluster_axis, the fabric flavour and the mesh.
struct SwaHaloAttentionDeviceOperation {
    using operation_attributes_t = SwaHaloAttentionParams;
    using tensor_args_t = SwaHaloAttentionInputs;
    using spec_return_value_t = ttnn::operations::swa_halo_attention::spec_return_value_t;
    using tensor_return_value_t = ttnn::operations::swa_halo_attention::tensor_return_value_t;
    using program_factory_t = std::variant<SwaHaloAttentionMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The whole Python contract (support refusals, shape contract, geometry, grid) plus the preallocated output.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // An equal key already passed the miss validator: only what the key leaves out (each tensor's mesh, the
    // preallocated output) is checked again.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    // Attributes, the input specs and the mesh shape; not whether an output was supplied (its spec is fixed).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python validate() in its order: UnsupportedAxisValue (SUPPORTED axes, dtype match), std::invalid_argument
// (the shape / placement / mesh contract), UnsupportedAxisValue (kernel geometry), std::invalid_argument (grid too
// small), ZeroScale / std::overflow_error (zero scale or fp32 packing overflow). The public entry calls it
// before launching, so a refused input never allocates an output.
void check_support(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& t);

}  // namespace ttnn::operations::swa_halo_attention

namespace ttnn::prim {

Tensor swa_halo_attention(
    const ttnn::operations::swa_halo_attention::SwaHaloAttentionParams& params,
    const ttnn::operations::swa_halo_attention::SwaHaloAttentionInputs& inputs);

}  // namespace ttnn::prim
