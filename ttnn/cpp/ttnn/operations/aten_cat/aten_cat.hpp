// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch.cat(tensors, dim) on TILE, interleaved device tensors: one program per call, bits moved unchanged, zeros in
// the output's tile padding.
//
//   tensors        the inputs; those without elements are dropped (a 1-D (0,) input may have any rank)
//   dim            the cat dim, in [-rank, rank) of the inputs with elements
//   memory_config  the output's placement (interleaved only); default DRAM interleaved
//   output_tensor  preallocated output; must match the spec the op would allocate, and may not share an input's buffer
//
// Contract violations throw std::invalid_argument (ValueError); inputs outside SUPPORTED throw UnsupportedAxisValue.
Tensor aten_cat(
    const std::vector<Tensor>& tensors,
    int64_t dim,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
