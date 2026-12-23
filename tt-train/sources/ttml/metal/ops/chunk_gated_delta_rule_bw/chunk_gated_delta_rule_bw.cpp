// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "chunk_gated_delta_rule_bw.hpp"

#include <cmath>

#include "core/compute_kernel_config.hpp"
#include "core/tt_tensor_utils.hpp"
#include "device/chunk_gated_delta_rule_bw_device_operation.hpp"

namespace ttml::metal {

namespace {

// [G*B, 1, T, X] planes -> [B, 1, T, X] in `dtype`, summing the G copies each key head received.  With G > 1 the
// planes are FLOAT32 and the sum is rounded to `dtype` once.
ttnn::Tensor sum_value_head_planes(const ttnn::Tensor& planes, uint32_t G, tt::tt_metal::DataType dtype) {
    if (G == 1U) {
        return planes;
    }
    const auto& s = planes.logical_shape();
    const uint32_t B = s[0] / G;
    auto grouped = ttnn::reshape(planes, ttnn::Shape({G, B, s[2], s[3]}));
    auto summed = ttnn::sum(
        grouped,
        /* dim_arg */ ttsl::SmallVector<int>{0},
        /* keep_dim */ true,
        /* output_mem_config */ planes.memory_config(),
        /* compute_kernel_config */ core::ComputeKernelConfig::precise());
    return ttnn::reshape(core::as_dtype(summed, dtype), ttnn::Shape({B, 1U, s[2], s[3]}));
}

// The geometry reads q's device, so q has to be on one, and allocated (an unallocated tensor has no device),
// before the device op validates the rest.
void check_q_on_device(const ttnn::Tensor& q) {
    TT_FATAL(
        q.storage_type() == ttnn::StorageType::DEVICE,
        "chunk_gated_delta_rule_bw: q must be on Device. Storage type: {}",
        enchantum::to_string(q.storage_type()));
    TT_FATAL(q.is_allocated(), "chunk_gated_delta_rule_bw: q buffer is null");
}

}  // namespace

void check_chunk_gated_delta_rule_bw_limits(
    const ttnn::Tensor& q, const ttnn::Tensor& g, uint32_t key_head_dim, uint32_t chunk_size) {
    check_q_on_device(q);
    ops::chunk_gated_delta_rule_bw::device::check_limits(
        *q.device(), g.logical_shape()[-1], key_head_dim, chunk_size, q.dtype(), g.dtype());
}

std::vector<std::optional<ttnn::Tensor>> chunk_gated_delta_rule_bw(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& g,
    const ttnn::Tensor& beta,
    const ttnn::Tensor& d_out,
    const ttnn::Tensor& h,
    const ttnn::Tensor& v_new,
    const ttnn::Tensor& a,
    uint32_t key_head_dim,
    const std::optional<ttnn::Tensor>& initial_state,
    const std::optional<ttnn::Tensor>& d_final_state,
    uint32_t chunk_size,
    std::optional<float> scale,
    const ChunkGatedDeltaRuleBwNeeds& needs) {
    using namespace ops::chunk_gated_delta_rule_bw::device;

    check_q_on_device(q);

    const float scale_value = scale.has_value() ? *scale : 1.0F / std::sqrt(static_cast<float>(key_head_dim));
    auto outputs = ttnn::prim::ttml_chunk_gated_delta_rule_bw(
        q, k, v, g, beta, d_out, h, v_new, a, initial_state, d_final_state, chunk_size, key_head_dim, scale_value);

    const uint32_t G = outputs[kDq].logical_shape()[0] / q.logical_shape()[0];
    const auto summed_if = [&](bool needed, const ttnn::Tensor& planes) -> std::optional<ttnn::Tensor> {
        return needed ? std::optional<ttnn::Tensor>(sum_value_head_planes(planes, G, q.dtype())) : std::nullopt;
    };
    return {
        summed_if(needs.dq, outputs[kDq]),
        summed_if(needs.dk, outputs[kDk]),
        outputs[kDv],
        outputs[kDg],
        outputs[kDbeta],
        initial_state.has_value() ? std::optional<ttnn::Tensor>(outputs[kDh0]) : std::nullopt,
    };
}

}  // namespace ttml::metal
