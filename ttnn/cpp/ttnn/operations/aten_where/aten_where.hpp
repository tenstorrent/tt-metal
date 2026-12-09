// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/aten_where/device/aten_where_device_operation_types.hpp"

namespace ttnn {

// torch.where(cond != 0, a, b) over the torch broadcast shape, bit-exact; one device program per call.
//
//   cond           tensor, bfloat16 / float32 / int32 holder, interleaved, on device
//   a, b           tensors or Python numbers (bool, int, float)
//   dtype          "float32", "bfloat16", "int32" or "bool"; required when a and b are both numbers
//   memory_config  output placement (interleaved; default DRAM interleaved)
//   output_tensor  preallocated output; must match the spec the op would allocate, never an input's buffer
//
// Contract violations throw std::invalid_argument (Python ValueError), arguments of a type the contract refuses
// (ForeignArgument, OutOfRangeInt) included; inputs outside SUPPORTED throw UnsupportedAxisValue
// (ttnn.operations._op_contract.UnsupportedAxisValue).
Tensor aten_where(
    const operations::aten_where::CondArgument& cond,
    const operations::aten_where::Operand& a,
    const operations::aten_where::Operand& b,
    const std::optional<operations::aten_where::DtypeArgument>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
