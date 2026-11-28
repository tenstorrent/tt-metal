// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "route_decode.hpp"

#include "device/route_decode_device_operation.hpp"

namespace ttnn::experimental::deepseek::moe {

Tensor route_decode(
    const Tensor& input, const Tensor& gate, const Tensor& bias, uint32_t top_k, const std::optional<Tensor>& output) {
    return ttnn::prim::route_decode(input, gate, bias, top_k, output);
}

}  // namespace ttnn::experimental::deepseek::moe
