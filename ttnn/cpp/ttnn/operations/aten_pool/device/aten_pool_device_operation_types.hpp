// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include <tt_stl/fmt.hpp>  // the profiler formats the vector attributes through reflection

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_pool {

enum class PoolMode : uint8_t { MAX, AVG, ADAPTIVE_AVG, ADAPTIVE_MAX };

// The canonical geometry the public entry resolved (Python canonical_geometry), plus the caller's choices.
// Every field shapes the compiled program (divisor_override becomes a compile-time reciprocal), so the
// default program key (every attribute + the tensor specs) is exact. The plan is not an attribute: it is
// solved from these by solve_plan (aten_pool_planner.hpp), memoized, and looked up by const&.
struct AtenPoolParams {
    PoolMode mode = PoolMode::MAX;
    // max / avg: one entry per pooled dim (nd = 2 or 3), outermost first; empty for the adaptive modes.
    std::vector<uint32_t> kernel;
    std::vector<uint32_t> stride;
    std::vector<uint32_t> padding;
    std::vector<uint32_t> dilation;
    bool ceil_mode = false;
    bool count_include_pad = true;
    std::optional<int64_t> divisor_override;  // avg only (non-zero)
    // adaptive modes: one entry per pooled dim; empty for max / avg.
    std::vector<uint32_t> output_size;
    bool return_indices = false;
    tt::tt_metal::MemoryConfig output_memory_config;  // memory_config, or DRAM interleaved
};

struct AtenPoolInputs {
    const Tensor& input;
    // Preallocated outputs, in return order: values, then (return_indices) the int32 indices.
    const std::optional<Tensor>& output;
    const std::optional<Tensor>& output_indices;
};

// Refusals of the support contract (the Python contract check). Only SUPPORTED["layout"] is reachable (a ROW_MAJOR x):
// every other SUPPORTED axis is either fully listed or refused earlier as ValueError; EXCLUSIONS is empty, so
// there is no ExcludedCell. Raised in Python as ttnn.operations._op_contract.UnsupportedAxisValue.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// solve_blocks' NotImplementedError: one output tile's footprint does not fit L1 / the gather pitch caps.
// The binding raises it as Python's NotImplementedError. (Python ValueErrors are std::invalid_argument.)
struct FootprintDoesNotFit : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_pool
