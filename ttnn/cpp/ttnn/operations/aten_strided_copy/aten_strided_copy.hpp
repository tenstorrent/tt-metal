// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch.as_strided(flat(src), size, stride, storage_offset).contiguous(), on device, bit for bit, as a new
// contiguous TILE tensor of src's dtype (memory_config default: DRAM interleaved). output_tensor: a preallocated
// output of exactly that spec, not sharing memory with src.
Tensor aten_strided_copy(
    const Tensor& src,
    const std::vector<int64_t>& size,
    const std::vector<int64_t>& stride,
    int64_t storage_offset = 0,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
