// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_where {

// A value operand of the public entry: a tensor or a Python number (bool, int, float; exact types, in this
// order so nanobind matches bool before int before float).
using Operand = std::variant<Tensor, bool, int64_t, double>;

// The result dtype name of the Python contract (DTYPE_NAMES). bool is held in a bfloat16 tensor as 1.0 / 0.0.
enum class ResultDtype : uint32_t { FLOAT32, BFLOAT16, INT32, BOOL };

// Attributes: what the entry resolved. The key (compute_program_hash) hashes result_dtype, the output memory
// config and whether a / b are numbers; the numbers' DEST words are per-call values left out of the key and
// rewritten by the factory's override_runtime_arguments (compute common args WORD_A / WORD_B).
struct AtenWhereParams {
    ResultDtype result_dtype = ResultDtype::FLOAT32;
    tt::tt_metal::MemoryConfig output_memory_config;  // memory_config, or DRAM interleaved
    // The DEST word of a number operand (number_word(number_bits(v, result), holder, fp32_dest_acc_en));
    // nullopt for a tensor operand. Presence is structural (in the key), the value is not.
    std::optional<uint32_t> word_a;
    std::optional<uint32_t> word_b;
};

struct AtenWhereInputs {
    const Tensor& cond;
    const std::optional<Tensor>& a;  // nullopt: a is a number (word_a)
    const std::optional<Tensor>& b;  // nullopt: b is a number (word_b)
    // Preallocated output (output_tensor); must match the spec the op would allocate.
    const std::optional<Tensor>& output;
};

// The one support refusal the Python reaches (EXCLUSIONS is empty, so no ExcludedCell): raised in Python as
// ttnn.operations._op_contract.UnsupportedAxisValue. The Python's ValueErrors are std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_where
