// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_reduce {

// torch's reduction, the Python's `op` string.
enum class ReduceOp : uint8_t { SUM, MEAN, PROD, AMAX, AMIN, MAX, MIN, ARGMAX, ARGMIN, ALL, ANY };

// x's torch dtype, the Python's `src` name (resolved from x's holder when the caller passes none).
enum class SrcDtype : uint8_t { FLOAT32, BFLOAT16, BOOL, INT64, INT32, INT16, INT8, UINT8 };

// Everything the public entry resolved; all structural, so the default program key (attributes + tensor specs)
// is exact and no compute_program_hash is written. The plan is a memoized function of these and x's spec.
struct AtenReduceParams {
    ReduceOp op = ReduceOp::SUM;
    // The reduced dims, canonical (sorted, non-negative, distinct) indices into x's logical shape.
    std::vector<uint32_t> reduced_dims;
    bool keepdim = false;
    SrcDtype src = SrcDtype::FLOAT32;
    // Both outputs' placement (DRAM interleaved when the caller passes none).
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenReduceInputs {
    const Tensor& input;
    // Preallocated outputs, in return order of the op's outputs: values (absent for argmax / argmin), indices
    // (max / min / argmax / argmin only).
    std::optional<Tensor> values_output;
    std::optional<Tensor> indices_output;
};

// Index 0: values (nullopt for argmax / argmin); index 1: indices (nullopt unless the op returns them).
namespace output_slot {
constexpr size_t VALUES = 0;
constexpr size_t INDICES = 1;
}  // namespace output_slot
using AtenReduceSpecs = std::vector<std::optional<tt::tt_metal::TensorSpec>>;
using AtenReduceOutputs = std::vector<std::optional<Tensor>>;

// The one refusal of the support contract a call can reach (a layout outside SUPPORTED; every other axis value
// is a ValueError first, and EXCLUSIONS is empty). Raised in Python as
// ttnn.operations._op_contract.UnsupportedAxisValue. The Python's ValueErrors are std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_reduce
