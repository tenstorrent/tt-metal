// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/diagnostics/tile_hash/tile_hash.hpp"

#include "device/tile_hash_device_operation.hpp"

namespace ttnn::operations::experimental {

ttnn::Tensor tile_hash(const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config) {
    return ttnn::prim::tile_hash(input_tensor, memory_config);
}

}  // namespace ttnn::operations::experimental
