// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// b of aten_compare: a tensor or a Python number. bool comes before int64_t so that the binding's bool caster
// runs before the int one.
using AtenCompareOperand = std::variant<Tensor, bool, int64_t, double>;

// torch.<op>(a, b) (eq / ne / lt / le / gt / ge / logical_and / logical_or / logical_xor) as torch.bool held in
// BFLOAT16 (1.0 / 0.0), the broadcast shape of a and b, TILE layout.
//
//   a              device tensor, BFLOAT16 / FLOAT32 / INT32, TILE, interleaved, rank 1..5
//   b              a tensor like a (broadcastable to it) or a Python number (bool / int / float)
//   op             the comparison or logical op
//   memory_config  the output's placement (interleaved); DRAM interleaved by default
//   output_tensor  preallocated output; must match the spec the op would allocate
//
// Malformed calls throw std::invalid_argument (Python ValueError); a non-TILE operand throws
// operations::aten_compare::UnsupportedAxisValue.
Tensor aten_compare(
    const Tensor& a,
    const AtenCompareOperand& b,
    const std::string& op,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
