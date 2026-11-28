// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::deepseek::moe {

// The persistent MoE's router for one decode row, on the requester's chips: the top_k experts of `input` by
// sqrt(softplus(input @ gate)) + bias, best first, and their unbiased scores -- the same math, in the same precision,
// as the persistent fused_experts op's own router -- written as the routing page persistent_moe_request carries (see
// its `routing`): a [1, 1, 1, 16] uint16 ROW_MAJOR page, the ids with bit 15 set, then the scores' bfloat16 bits.
Tensor route_decode(
    const Tensor& input,
    const Tensor& gate,
    const Tensor& bias,
    uint32_t top_k,
    const std::optional<Tensor>& output = std::nullopt);

}  // namespace ttnn::experimental::deepseek::moe
