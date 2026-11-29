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
    // q, k and v are all the conv output qkv [1, B, C] bf16 (gdn_decode_qkv): C = q | k | v, Nk key heads of K
    // channels each for q and k, H value heads of V for v; value head j reads key head j / (H / Nk).
    bool fused_qkv = false;
};

// All fp32, TILE, interleaved (q, k, v: bf16 qkv with fused_qkv). q and k are raw; the kernel l2-normalizes both and
// scales q.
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
