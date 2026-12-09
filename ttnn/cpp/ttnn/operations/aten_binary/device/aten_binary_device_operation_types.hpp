// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_binary {

// Values are the kernels' op codes (kernels/aten_binary_args.hpp op_code).
enum class BinaryOp : uint32_t { ADD = 0, SUB = 1, MUL = 2, DIV = 3 };

// What the public entry resolved. alpha_word and b_word are the 32-bit runtime words the Python computed
// (alpha_eff_word / scalar_b_word); they are left out of the program hash and rewritten on every hit.
struct AtenBinaryParams {
    BinaryOp op = BinaryOp::ADD;
    // alpha != 1 and not (int32 with a Python-number b): selects the alpha chain (structural, in the key).
    bool has_alpha = false;
    uint32_t alpha_word = 0;  // 0 unless has_alpha
    uint32_t b_word = 0;      // 0 for a tensor b
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct AtenBinaryInputs {
    const Tensor& a;
    // nullopt: b is a Python number (its word is AtenBinaryParams::b_word).
    const std::optional<Tensor>& b;
    // Preallocated output; may share a's or b's buffer (in place).
    const std::optional<Tensor>& output;
};

// The one refusal type of the Python contract (EXCLUSIONS is empty, so no ExcludedCell). Raised in Python as
// ttnn.operations._op_contract.UnsupportedAxisValue. Contract errors are std::invalid_argument (ValueError).
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_binary
