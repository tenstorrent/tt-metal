// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct GdnDecodeParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    float scale;  // multiplies q after its l2 norm
    float eps;    // l2 norm epsilon: |x| = sqrt(x . x + eps)
};

// All fp32, TILE, interleaved. q and k are raw; the kernel l2-normalizes both and scales q.
struct GdnDecodeInputs {
    Tensor q;      // [B, 1, H, K]
    Tensor k;      // [B, 1, H, K]
    Tensor v;      // [B, 1, H, V]
    Tensor beta;   // [B, 1, H]
    Tensor g;      // [B, 1, H]
    Tensor state;  // [B, H, K, V], updated in place
    std::optional<Tensor> mask;  // [B, 1, 1]: 0 leaves user b's state unwritten (a user that does not take the step)
};

}  // namespace ttnn::prim
