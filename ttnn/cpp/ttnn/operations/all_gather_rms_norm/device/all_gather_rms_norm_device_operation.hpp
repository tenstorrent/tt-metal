// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "all_gather_rms_norm_device_operation_types.hpp"
#include "all_gather_rms_norm_program_factory.hpp"

namespace ttnn::operations::all_gather_rms_norm {

// Fused all-gather + RMSNorm / LayerNorm over the fabric, one program per mesh coordinate.
//
// Call order (ttnn/api/ttnn/device_operation.hpp): the public entry checks the support contract, creates the
// per-mesh global semaphores, then allocates the output and (W_local % 32 != 0) the staging scratch, so
// tensor_args always carries both. Then compute_program_hash (which solves the plan against the free L1), and on a
// hit validate_on_program_cache_hit + override_runtime_arguments, on a miss validate_on_program_cache_miss +
// create_descriptor per coordinate.
struct AllGatherRmsNormDeviceOperation {
    using operation_attributes_t = AllGatherRmsNormParams;
    using tensor_args_t = AllGatherRmsNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AllGatherRmsNormMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only the scratch tensor's placement (another mesh, aliasing) is re-checked.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    // Attributes + tensor specs + the plan solved from the free L1 (never the raw free-L1 bytes).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The support contract of ttnn/ttnn/operations/all_gather_rms_norm (validate()), in the Python's order. Throws
// std::invalid_argument (ValueError), UnsupportedAxisValue or ExcludedCell. Returns the usable links per hop.
uint32_t check_support(
    const Tensor& input,
    uint32_t cluster_axis,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    NormType norm_type,
    std::optional<double> epsilon,
    tt::tt_fabric::Topology topology,
    std::optional<uint32_t> num_links,
    bool fp32_dest_acc_en,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor);

// The R_U staging scratch a call on `input` uses: DRAM, TILE, [1, 1, G * R * 32, Wlt * 32] of the output dtype.
tt::tt_metal::TensorSpec scratch_tensor_spec(const Tensor& input, uint32_t cluster_axis);

// The input shard grid's cores (the ports may not take them); empty for an interleaved input.
std::vector<CoreCoord> excluded_port_cores(const Tensor& input);

}  // namespace ttnn::operations::all_gather_rms_norm

namespace ttnn::prim {

Tensor all_gather_rms_norm(
    const Tensor& input,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& scratch_tensor,
    const ttnn::operations::all_gather_rms_norm::AllGatherRmsNormParams& params);

}  // namespace ttnn::prim
