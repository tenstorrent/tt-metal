// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_unary {

// The op names of the Python contract (OPS), in its order. The compute kernel's define is
// ATEN_UNARY_OP_<NAME upper-cased> (aten_unary_op_define).
enum class AtenUnaryOp : uint32_t {
    NEG,
    ABS,
    RELU,
    SQUARE,
    RSQRT,
    SQRT,
    RECIPROCAL,
    EXP,
    LOG,
    SIGMOID,
    SILU,
    TANH,
    GELU,
    GELU_TANH,
    ERF,
    COS,
    SIN,
};

// Everything structural: the default program hash covers both fields plus the input and output specs.
struct AtenUnaryParams {
    AtenUnaryOp op = AtenUnaryOp::NEG;
    // memory_config if given, else DRAM interleaved (the Python's ttnn.DRAM_MEMORY_CONFIG).
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenUnaryInputs {
    const Tensor& input;
    // Preallocated output: must match the spec the op would allocate exactly.
    const std::optional<Tensor>& output_tensor;
};

// The one refusal of the Python contract that a call can reach: SUPPORTED["layout"] (a non-TILE x). The other
// SUPPORTED axes are refused earlier as ValueError (std::invalid_argument); EXCLUSIONS is empty.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_unary
