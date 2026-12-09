// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch.gather / torch.index_select / F.embedding (mode "gather" | "index_select" | "embedding") on device tensors,
// bit for bit, as one program.
//
//   x              bfloat16 / float32 / int32, TILE, interleaved, rank 1..8
//   dim            the indexed dim of x (negative counts from the end)
//   index          int32, TILE, interleaved
//   mode           "gather" | "index_select" | "embedding"
//   memory_config  the output's placement (interleaved); default DRAM
//   output_tensor  preallocated output; must match the spec the op allocates; may not share memory with x or index
//
// Contract violations throw std::invalid_argument (ValueError); refusals of the support contract throw
// UnsupportedAxisValue / SupportRefusal (device/aten_gather_device_operation_types.hpp).
Tensor aten_gather(
    const Tensor& x,
    int32_t dim,
    const Tensor& index,
    const std::string& mode,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
