// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill {

// Copy [1,1,pages,4352] INT32 blocks into each chip's packed table during initialization.
Tensor upload_engram_table(const Tensor& source, const Tensor& table, uint32_t page_offset);

// 8x4 Galaxy, 160 tokens/chip. Each table concatenates 24 hash buckets (2/3/4-grams x 8 heads)
// and is split into 32 contiguous ranges padded to 64-row pages. The two tile outputs are
// caller-owned [1,1,160,6144] BFP8 tensors with standard non-transposed 32x32 tiles.
// preceding is [1,16] UINT32, with three chronological IDs (UINT32_MAX if absent)
// followed by the local valid count in [0,160]. An invalid count yields all zeros.
// Warm up before capture and serialize on one queue.
std::vector<Tensor> engram_lookup(
    const Tensor& tokens,
    const Tensor& preceding,
    const Tensor& token_map,
    const Tensor& table0,
    const Tensor& table1,
    const Tensor& output0,
    const Tensor& output1,
    uint32_t vocab_size,
    uint32_t pad_id,
    const std::vector<uint32_t>& primes,
    const std::vector<uint64_t>& multipliers);

}  // namespace ttnn::operations::experimental::deepseek_prefill
