// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_where {

// A Python argument of a type the contract refuses with ValueError: a cond that is not a ttnn.Tensor, a value that is
// neither a ttnn.Tensor nor an exact Python bool / int / float (None, a torch tensor, a numpy scalar), a dtype that
// is not a str. The binding passes it on unconverted, so the entry raises the contract's ValueError at the point the
// Python raised it (aten_where_nanobind.cpp converts it: it is last in each variant, after the exact types).
struct ForeignArgument {
    std::string type_name;  // repr(type(v)), e.g. "<class 'torch.Tensor'>"
    std::string repr;       // repr(v)
};

// An exact Python int that neither int64 nor uint64 holds: torch takes no such scalar, so the entry refuses it with
// the contract's ValueError once the result dtype is known (number_bits).
struct OutOfRangeInt {
    std::string repr;
};

// A value operand of the public entry: a tensor or a Python number (exact bool, int, float, in this order so
// nanobind matches bool before int before float; an int above int64 is a uint64, as torch takes it).
using Operand = std::variant<Tensor, bool, int64_t, uint64_t, double, OutOfRangeInt, ForeignArgument>;
// The cond argument: a tensor, or what the contract refuses.
using CondArgument = std::variant<Tensor, ForeignArgument>;
// The dtype argument: a str, or what the contract refuses.
using DtypeArgument = std::variant<std::string, ForeignArgument>;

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
