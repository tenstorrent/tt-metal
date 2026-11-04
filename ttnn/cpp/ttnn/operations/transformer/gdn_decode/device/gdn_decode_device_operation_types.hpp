// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct GdnDecodeParams {
    tt::tt_metal::MemoryConfig output_mem_config;
};

// All fp32, TILE, interleaved. q and k are already l2-normalized, and q is already scaled.
struct GdnDecodeInputs {
    Tensor q;      // [B, 1, H, K]
    Tensor k;      // [B, 1, H, K]
    Tensor v;      // [B, 1, H, V]
    Tensor beta;   // [B, 1, H]
    Tensor g;      // [B, 1, H]
    Tensor state;  // [B, H, K, V], updated in place
};

}  // namespace ttnn::prim
