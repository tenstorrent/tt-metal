// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct GdnRmsNormGatedParams {
    tt::tt_metal::MemoryConfig output_mem_config;
    float eps;  // rms = sqrt(mean(o^2) + eps) over one head's V values
};

// TILE, interleaved; B <= 32 (one tile row of users in z and the output).
struct GdnRmsNormGatedInputs {
    Tensor o;       // [B, 1, H, V] fp32, the recurrence output (gdn_decode / gdn_decode_qkv)
    Tensor z;       // [1, B, H * V] bf16, the gate input (the z projection)
    Tensor weight;  // [1, 32, V] fp32, the norm weight in every row (made once at load), the same for every head
};

}  // namespace ttnn::prim
