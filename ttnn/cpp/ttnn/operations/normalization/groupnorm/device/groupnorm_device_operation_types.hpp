// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::normalization::group_norm {

struct GroupNormParams {
    uint32_t num_groups = 1;
    // Left out of the program key: it reaches compute as the common runtime arg eps_bits (fp32 bits of the double),
    // which override_runtime_arguments rewrites.
    double eps = 1e-5;
    bool in_place = false;
    // The resolved output memory config: the input's own when sharded, else DRAM or L1 interleaved.
    tt::tt_metal::MemoryConfig output_memory_config;
    // Interleaved input with an L1 interleaved output (out_mem = L1_INTERLEAVED).
    bool out_l1 = false;
    // The caller passed output_tensor, so it was live when l1_budget was measured (PlanInputs::output_allocated). The
    // prim hands the program factory an output either way, so tensor_args cannot tell the two apart.
    bool output_supplied = false;
    // planner::l1_cb_budget(), measured by the entry before the prim allocates the output
    // (l1_budget_before_output). A plan input, never hashed: the key holds the plan.
    uint64_t l1_budget = 0;
};

// What an absent optional tensor argument of GroupNormInputs refers to.
inline const std::optional<Tensor> kNoTensor{};

struct GroupNormInputs {
    const Tensor& input;
    const std::optional<Tensor>& gamma;
    const std::optional<Tensor>& beta;
    // Preallocated output; in place is inplace=True, never an aliasing output_tensor.
    const std::optional<Tensor>& output;
    // Preallocated [1, 1, N, num_groups] statistics (interleaved TILE, the input's dtype), filled in place.
    const std::optional<Tensor>& mean = kNoTensor;
    const std::optional<Tensor>& rstd = kNoTensor;
};

// Refusals of the support contract; the binding raises each as the builtin NotImplementedError.
// Structural errors (rank, shape[1], num_groups, gamma / beta shape, in_place on interleaved, memory_config on a
// sharded input out of place) are std::invalid_argument (ValueError).
struct SupportRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct UnsupportedAxisValue : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};
// Reachable: a sharded input whose axes each pass SUPPORTED but whose combination is in EXCLUSIONS, e.g. a bfloat8_b
// input or a TILE gamma / beta, either of which is excluded on HEIGHT_SHARDED and BLOCK_SHARDED alike.
struct ExcludedCell : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};
// The planner's NotImplementedError ("no feasible column-slice count", "sparse grid", static CBs over L1, ...):
// raised in Python as the builtin NotImplementedError.
struct PlanNotImplemented : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::normalization::group_norm
