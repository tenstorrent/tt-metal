// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::deepseek::moe {

// One request to the persistent fused_experts op from every chip of the input's mesh that sends on
// request_socket: the [64-byte header with `layer` in word 0 | input row] page, then -- unless `layer`
// is the stop id 0xFFFFFFFF -- the sum of the op's chips' partials, which arrive in `partials`, returned in
// the input's spec. With streams, post and comb, the hyper-connection post step of that sum instead: the new
// streams post[h] * sum + sum_g comb[g, h] * streams[g], in the streams' spec (see PersistentMoeRequestInputs).
// prefetch_*: DRAM weights copied into L1 on this mesh's idle cores while the request is out (see there too).
Tensor persistent_moe_request(
    const Tensor& input_tensor,
    uint32_t layer,
    const tt::tt_metal::distributed::MeshSocket& request_socket,
    const Tensor& partials,
    const std::optional<Tensor>& streams = std::nullopt,
    const std::optional<Tensor>& post = std::nullopt,
    const std::optional<Tensor>& comb = std::nullopt,
    const std::vector<Tensor>& prefetch_src = {},
    const std::vector<Tensor>& prefetch_dst = {},
    const std::vector<std::vector<uint32_t>>& prefetch_order = {});

}  // namespace ttnn::experimental::deepseek::moe
