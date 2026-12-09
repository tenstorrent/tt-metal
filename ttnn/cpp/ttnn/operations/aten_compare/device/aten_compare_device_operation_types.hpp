// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::aten_compare {

// The dtype the comparison is done in (aten_compare.py promote()).
enum class CompareDtype : uint8_t { BFLOAT16, FLOAT32, INT32 };

// What the public entry resolved. number_bits / number_class (a Python number b converted on the host) vary per
// call without changing the program: compute_program_hash leaves them out and override_runtime_arguments writes
// them into the compute kernel's common args. Every other field is structural and hashed.
struct AtenCompareParams {
    uint32_t op_code = 0;  // aten_compare::CMP_* / LOGICAL_* (kernels/aten_compare_args.hpp)
    CompareDtype compare_dtype = CompareDtype::BFLOAT16;
    tt::tt_metal::MemoryConfig output_memory_config;  // DRAM interleaved unless the caller gave one
    uint32_t number_bits = 0;   // b is a number: its bits in compare_dtype (bf16: bf16_bits << 16); else 0
    uint32_t number_class = 0;  // aten_compare::NUMBER_*; 0 when b is a tensor
};

struct AtenCompareInputs {
    const Tensor& a;
    const std::optional<Tensor>& b;       // nullopt: b is a Python number (attrs.number_*)
    const std::optional<Tensor>& output;  // preallocated output
};

// The Python op's UnsupportedAxisValue (SUPPORTED's layout axis is the reachable one). EXCLUSIONS is empty, so there
// is no ExcludedCell. Malformed calls (the Python's ValueError) throw std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::aten_compare
