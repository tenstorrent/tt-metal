// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <variant>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::ternary {

// Type alias for scalar or tensor values
// Supports float, int32, uint32, and Tensor types. The uint32 alternative holds the Python ints in
// [2^31, 2^32) that int32 cannot, which would otherwise bind as float and be rounded to float32.
using TensorScalarVariant = std::variant<float, std::int32_t, std::uint32_t, Tensor>;

// Scalar variant for addcmul(float, int32, uint32)
using ScalarVariant = std::variant<float, int32_t, uint32_t>;

// Ternary operation types
enum class TernaryOpType {
    WHERE,       // conditional selection: out = predicate ? value_true : value_false
    LERP,        // linear interpolation: out = input + weight * (end - input)
    ADDCMUL,     // fused multiply-add: out = input_a + value * input_b * input_c
    ADDCDIV,     // fused divide-add: out = input_a + value * input_b / input_c
    SNAKE_BETA,  // fused activation: out = a + sin^2(b * a) / c   (a=x, b=alpha, c=beta)
    MAC,         // multiply-accumulate: out = a * b + c
};

// Variant types for ternary operations
enum class TernaryVariant {
    TTT,  // tensor-tensor-tensor
    TTS,  // tensor-tensor-scalar
    TST,  // tensor-scalar-tensor
    TSS,  // tensor-scalar-scalar
};

// Broadcast types for ternary operations
enum class TernaryBroadcastType {
    NONE,
    OUTER_BCAST,     // bcast for outer dims -5, -4, -3, no subtile bcast.
    COL_BCAST,       // bcast for W-dim and outer dims -5, -4, -3.
    ROW_BCAST,       // Row broadcast for H-dim
    SCALAR_BCAST,    // Scalar broadcast for TTT: Either A or B or C can be (1,1)
    ROW_COL_BCAST,   // Mixed row+col broadcast: some tensors broadcast H, others broadcast W
    SCALAR_A_BCAST,  // A = (1,1) B = (H,W )
    SCALAR_B_BCAST,  // A = (H,W) B = (1,1)
    INVALID_BCAST,   // All other unsupported bcast cases go here for now
};

}  // namespace ttnn::operations::ternary
