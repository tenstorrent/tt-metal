// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b {

// The Python package's TUNING_OVERRIDES, read by the binding on every call (tests monkeypatch it). nullopt = the
// derived default. Every value can change the plan, so all of them are structural (hashed through the plan inputs).
struct TuningOverrides {
    std::optional<int64_t> max_resident_chunks;
    std::optional<int64_t> chunk_tiles_target;
    std::optional<int64_t> max_cores;
    std::optional<bool> exact_moments;   // None: a Float32 input only
    std::optional<int64_t> gather_rows;  // 1 or 2 (exact plans only)
    std::optional<bool> chunk_zones;     // profiling: per-chunk device zones
    bool operator==(const TuningOverrides&) const = default;
};

struct GroupnormScN1HwCbParams {
    uint32_t num_groups = 1;
    // Left out of the program key: it reaches compute as the per-core EPS_BITS slot (fp32 bits of the double), which
    // override_runtime_arguments rewrites.
    double eps = 1e-5;
    bool in_place = false;
    // The resolved output memory config: the input's own when sharded, else DRAM or L1 interleaved.
    tt::tt_metal::MemoryConfig output_memory_config;
    // Interleaved input with an L1 interleaved output (out_mem = L1_INTERLEAVED).
    bool out_l1 = false;
    TuningOverrides tuning;
    // planner::l1_cb_budget(), measured by the entry before the prim allocates the output, as the Python measured it
    // (l1_budget_before_output). A plan input, never hashed: the key holds the plan.
    uint64_t l1_budget = 0;
};

struct GroupnormScN1HwCbInputs {
    const Tensor& input;
    const std::optional<Tensor>& gamma;
    const std::optional<Tensor>& beta;
    // Preallocated output (C++ / binding addition); in place is in_place=True, never an aliasing output_tensor.
    const std::optional<Tensor>& output;
};

// Refusals of the support contract, named after ttnn.operations._op_contract; the binding raises each as that type.
// Structural errors (rank, shape[1], num_groups, gamma / beta shape, eps, in_place on interleaved, memory_config on a
// sharded input) are std::invalid_argument (ValueError).
struct SupportRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct UnsupportedAxisValue : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};
// Reachable: e.g. BLOCK_SHARDED with a float32 input passes SUPPORTED and hits EXCLUSIONS.
struct ExcludedCell : SupportRefusal {
    using SupportRefusal::SupportRefusal;
};
// The planner's NotImplementedError ("no feasible column-slice count", "sparse grid", static CBs over L1, ...):
// raised in Python as the builtin NotImplementedError.
struct PlanNotImplemented : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b
