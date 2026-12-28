// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental {

// A 32-bit hash of every 32x32 tile of a TILE-layout tensor, over the tile's raw bytes as stored on the device (face
// order, and the packed exponents and mantissas for block-float dtypes). Computed on the SFPU at close to DRAM
// bandwidth; for spotting where two runs' results differ, tile by tile. The hash is defined in the Python binding's
// docstring (tile_hash_nanobind.cpp) and reproduced in tests/ttnn/unit_tests/operations/experimental/test_tile_hash.py.
//
//   input   [*leading, H, W]        TILE, any dtype, interleaved or sharded (ND too); padded shape used
//   output  [*leading, H/32, W/32]  UINT32, ROW_MAJOR, interleaved (DRAM by default)
//
// Blackhole only.
ttnn::Tensor tile_hash(const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::operations::experimental
