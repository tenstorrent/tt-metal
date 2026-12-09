// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch's x.to(dst) on a TILE tensor held in src's holder; returns a new tensor in dst's holder.
//
//   x              TILE tensor holding src's values in src's holder (float32, bfloat16, int32)
//   src, dst       torch dtype names: float32, bfloat16, float8_e4m3fn, bool, int64, int32, int16, int8, uint8
//   memory_config  output placement (default DRAM interleaved)
//   output_tensor  preallocated output matching the spec the op would allocate
//
// An unknown src / dst or an x not in src's holder throws std::invalid_argument (ValueError); a non-TILE x throws
// UnsupportedAxisValue.
Tensor aten_typecast(
    const Tensor& x,
    const std::string& src,
    const std::string& dst,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
