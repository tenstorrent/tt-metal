// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "groupnorm_sc_N_1_HW_C_b_device_operation_types.hpp"
#include "groupnorm_sc_N_1_HW_C_b_program_factory.hpp"

namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b {

// Call order per launch: the entry measures the plan's L1 budget (attrs.l1_budget, before the op's output exists,
// as the Python's did), ttnn::prim checks a given output or allocates one out of place, create_output_tensors (the
// output, or the input in place), compute_program_hash (solves the plan: the key holds the plan, never the free L1
// it was solved from), then a hit (validate_on_program_cache_hit, the mesh workload factory's
// override_runtime_arguments) or a miss (validate_on_program_cache_miss, create_mesh_workload: create_descriptor per
// range).
struct GroupnormScN1HwCbDeviceOperation {
    using operation_attributes_t = GroupnormScN1HwCbParams;
    using tensor_args_t = GroupnormScN1HwCbInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GroupnormScN1HwCbMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The prim checked a given output's spec and the key fixed the plan; a hit only re-checks that the output does
    // not share the input's buffer.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// Python validate() up to the planner: structural ValueErrors (std::invalid_argument), then UnsupportedAxisValue /
// ExcludedCell. Returns the resolved attributes (output memory config, out_l1, the current tuning).
GroupnormScN1HwCbParams check_support(
    const Tensor& input,
    int64_t num_groups,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    double eps,
    bool in_place,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config);

}  // namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b

namespace ttnn::prim {

Tensor groupnorm_sc_N_1_HW_C_b(
    const Tensor& input,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::optional<Tensor>& output,
    const ttnn::operations::groupnorm_sc_N_1_HW_C_b::GroupnormScN1HwCbParams& params);

}  // namespace ttnn::prim
