// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_scatter {

// The call's mode (Python: mode="index_copy" | "scatter").
enum class AtenScatterMode : uint32_t { INDEX_COPY = 0, SCATTER = 1 };

// Python reduce=None | "sum" | "prod" | "mean" | "amax" | "amin"; the values are kernels/reduce_math.hpp::Op.
enum class AtenScatterReduce : uint32_t { NONE = 0, SUM = 1, PROD = 2, MEAN = 3, AMAX = 4, AMIN = 5 };

// src as the Python entry takes it: a tensor of x's dtype, or a Python bool / int / float (value_src). bool first,
// so a Python bool is not taken as an int.
using AtenScatterSource = std::variant<Tensor, bool, int64_t, double>;

// What the public entry resolved. Every field but value_bits is structural (it picks the variant, a compile-time
// arg or a circular-buffer size). value_bits (a number src's bits in x's dtype, 0 for a tensor src) only reaches
// common runtime args: compute_program_hash leaves it out and override_runtime_arguments re-applies it.
struct AtenScatterParams {
    AtenScatterMode mode = AtenScatterMode::INDEX_COPY;
    uint32_t dim = 0;  // canonical: in [0, rank(x))
    AtenScatterReduce reduce = AtenScatterReduce::NONE;
    bool include_self = true;
    bool src_is_value = false;
    uint32_t value_bits = 0;
};

struct AtenScatterInputs {
    const Tensor& x;                      // written in place; the op returns it
    const Tensor& index;                  // int32, TILE
    const std::optional<Tensor>& src;     // absent for a number src (src_is_value)
    const std::optional<Tensor>& output;  // preallocated output: must be x's own buffer (the op writes x in place)
};

// The one support refusal a call can reach: SUPPORTED's layout axis (every other SUPPORTED axis is refused earlier
// by the contract's ValueError checks, thrown as std::invalid_argument). EXCLUSIONS is empty, so no ExcludedCell.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_scatter
