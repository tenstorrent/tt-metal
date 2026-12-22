// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "groupnorm_v2_device_operation_types.hpp"
#include "groupnorm_program_factory.hpp"

namespace ttnn::operations::normalization::group_norm {

// Call order per launch: the entry measures the plan's L1 budget (attrs.l1_budget, before the op's output exists),
// ttnn::prim checks a given output or allocates one out of place, create_output_tensors (the output, or the input
// in place), compute_program_hash (solves the plan: the key holds the plan, never the free L1
// it was solved from), then a hit (validate_on_program_cache_hit, the factory's override_runtime_arguments) or a miss
// (validate_on_program_cache_miss, the factory's create_program_artifacts).
struct GroupNormDeviceOperation {
    using operation_attributes_t = GroupNormParams;
    using tensor_args_t = GroupNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GroupNormProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The prim checked a given output's spec and the key fixed the plan; a hit only re-checks that the output does
    // not share the input's buffer.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// Validation up to the planner: structural ValueErrors (std::invalid_argument), then UnsupportedAxisValue /
// ExcludedCell. Returns the resolved attributes (output memory config, out_l1). allow_padded_sticks skips only the
// last refusal, rm_shard_sticks_padded, for a caller that runs such an input through the interleaved op instead.
GroupNormParams check_support(
    const Tensor& input,
    int64_t num_groups,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    double eps,
    bool in_place,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    bool allow_padded_sticks = false);

// A ROW_MAJOR sharded input whose shard stick (shard width x element bytes) is not a multiple of its buffer's
// alignment: the buffer stores each stick padded to that alignment, while the sharded kernels read a shard's sticks
// as one contiguous run.
bool rm_shard_sticks_padded(const Tensor& input);

// A ROW_MAJOR sharded input whose shard holds fewer elements than one 32x32 tile: the sharded kernels borrow the shard
// as whole tile-sized pages, so such a shard has none.
bool rm_shard_under_one_tile(const Tensor& input);

// Whether the program cache already holds the program a launch of these arguments would run (the key the launch
// looks up, plan included). False with the cache disabled.
bool program_cached(const GroupNormParams& attrs, const GroupNormInputs& t);

// Whether the plan for attrs.l1_budget, with the output it takes off that budget, fits the free L1 below the lowest
// live L1 buffer now. A budget recorded by a sibling signature (another output placement or shard geometry) can be
// cached without fitting.
bool plan_fits_free_l1(const GroupNormParams& attrs, const GroupNormInputs& t);

}  // namespace ttnn::operations::normalization::group_norm

namespace ttnn::prim {

Tensor group_norm(
    const Tensor& input,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::optional<Tensor>& output,
    const ttnn::operations::normalization::group_norm::GroupNormParams& params,
    const std::optional<Tensor>& mean = std::nullopt,
    const std::optional<Tensor>& rstd = std::nullopt);

}  // namespace ttnn::prim
