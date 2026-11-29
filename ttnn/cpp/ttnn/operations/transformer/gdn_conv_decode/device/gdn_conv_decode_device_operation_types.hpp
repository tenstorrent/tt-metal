// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct GdnConvDecodeParams {
    tt::tt_metal::MemoryConfig output_mem_config;
};

// All BFLOAT16, TILE, interleaved; B <= 32 (one tile row of users).
struct GdnConvDecodeInputs {
    Tensor x;                     // [1, B, C], the step's conv input (the qkv projection)
    std::vector<Tensor> window;   // K taps [1, B, C], tap K-1 the newest; updated in place
    std::vector<Tensor> weights;  // K taps [1, 1, C], the depthwise conv weight of each tap
    std::optional<Tensor> mask;   // [1, B, 1]: 0 leaves user b's window unwritten (a user that does not take the step)
};

}  // namespace ttnn::prim
