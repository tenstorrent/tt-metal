// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_decode.hpp"

#include "device/gdn_decode_device_operation.hpp"

namespace ttnn::transformer {

ttnn::Tensor gdn_decode(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& g,
    const ttnn::Tensor& state,
    float scale,
    float eps,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& mask) {
    return ttnn::prim::gdn_decode(q, k, v, beta, g, state, scale, eps, memory_config.value_or(v.memory_config()), mask);
}

ttnn::Tensor gdn_decode_qkv(
    const ttnn::Tensor& qkv,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& g,
    const ttnn::Tensor& state,
    float scale,
    float eps,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& mask,
    const std::optional<ttnn::Tensor>& dt_bias,
    const std::optional<ttnn::Tensor>& neg_exp_A) {
    return ttnn::prim::gdn_decode_qkv(
        qkv, beta, g, state, scale, eps, memory_config.value_or(qkv.memory_config()), mask, dt_bias, neg_exp_A);
}

}  // namespace ttnn::transformer
