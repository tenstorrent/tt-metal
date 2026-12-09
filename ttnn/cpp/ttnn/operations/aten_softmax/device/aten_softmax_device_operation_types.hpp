// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_softmax {

// The softmax family member (values = the kernels' MODE_ID table, aten_softmax_args.hpp mode_id).
enum class SoftmaxMode : uint32_t { SOFTMAX = 0, SAFE_SOFTMAX = 1, LOG_SOFTMAX = 2 };

// One program variant per kernel path (values = the kernels' REGIME_ID table, aten_softmax_args.hpp regime_id).
enum class Regime : uint32_t {
    LAST_RESIDENT = 0,
    LAST_SPLIT_ROW = 1,
    LAST_STREAMING = 2,
    SECOND_LAST_RESIDENT = 3,
    SECOND_LAST_STREAMING = 4,
    OUTER_RESIDENT = 5,
    OUTER_STREAMING = 6,
};

// What the caller chose and the entry resolved. All structural: the default program key hashes them with the
// input / output specs (no compute_program_hash). The plan derived from them is not an attribute: it lives behind
// solve_plan (aten_softmax_planner.hpp), memoized on its inputs.
struct AtenSoftmaxParams {
    uint32_t dim = 0;  // canonical: 0 <= dim < rank
    SoftmaxMode mode = SoftmaxMode::SOFTMAX;
    tt::tt_metal::MemoryConfig output_memory_config;  // resolved: DRAM interleaved when the caller gave none
    // The generic op's private knob overrides (_aten_softmax: tests pin a regime or a geometry); nullopt derives each.
    std::optional<Regime> regime;
    std::optional<uint32_t> group_size;
    std::optional<uint32_t> chunk_tiles;
    std::optional<uint32_t> block_lines;
    std::optional<uint32_t> rows_per_group;
    std::optional<uint32_t> block_tile_rows;
    std::optional<uint32_t> x_depth;
};

struct AtenSoftmaxInputs {
    const Tensor& input;
    // Preallocated output: must equal the spec the op would allocate. In place (sharing input's buffer) is refused.
    const std::optional<Tensor>& output;
};

// The one support refusal the contract can reach (SUPPORTED: dtype / layout; EXCLUSIONS is empty, so no
// ExcludedCell). Raised in Python as ttnn.operations._op_contract.UnsupportedAxisValue. Contract errors
// (mode, half_to_float, rank 0, dim range, sharded x / memory_config) are std::invalid_argument (ValueError).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_softmax
