// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_sdpa_bw.hpp"

#include <cmath>
#include <fmt/format.h>

#include "device/relay_layout.hpp"
#include "device/relay_sdpa_bw_device_operation.hpp"
#include "metal/common/tensor_validation.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

namespace ttml::metal {

std::array<ttnn::Tensor, 3> relay_sdpa_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& intermediates,
    std::optional<uint32_t> block_tiles) {
    namespace device = ops::relay_sdpa_bw::device;
    constexpr std::string_view kOp = "RelaySDPABackward";
    device::validate_relay_plan_inputs(query, key, block_tiles);

    const auto& shape = query.logical_shape();
    const auto check_operand = [&](const ttnn::Tensor& tensor, std::string_view name, const ttnn::Shape& expected,
                                   const DeviceTensorRequirements& req = {}) {
        check_device_tensor(tensor, kOp, name, req);
        check_same_device(tensor, query, kOp, name, "query");
        const auto& tile = tensor.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH,
            "{}: {} requires {}x{} tiles, got {}x{}",
            kOp,
            name,
            tt::constants::TILE_HEIGHT,
            tt::constants::TILE_WIDTH,
            tile.get_height(),
            tile.get_width());
        check_shape(tensor, kOp, name, expected);
    };
    const auto [B, H, S, d] = shape.to_array_4D();
    check_operand(value, "value", key.logical_shape());
    check_operand(attn_output, "attn_output", shape);
    check_operand(grad_output, "grad_output", shape);
    check_operand(
        intermediates, "intermediates", ttnn::Shape({B, H, S, tt::constants::TILE_WIDTH}),
        {.dtypes = {tt::tt_metal::DataType::FLOAT32}});

    // D = rowsum(dO * O) in FP32 (value in col 0); score_seed = -(L + 0.5*ln(d)) * sqrt(d).
    const auto row_scalar = ttml::ttnn_fixed::sum_ttnn(
        ttnn::multiply(grad_output, attn_output, ttnn::DataType::FLOAT32), /*dim=*/3, /*keep_dim=*/true);
    const auto head_dim = static_cast<float>(d);
    const auto score_seed = ttnn::multiply(ttnn::add(intermediates, 0.5F * std::log(head_dim)), -std::sqrt(head_dim));

    auto [dq, dk, dv] =
        ttnn::prim::ttml_relay_sdpa_bw(query, key, value, grad_output, score_seed, row_scalar, block_tiles);
    return {std::move(dq), std::move(dk), std::move(dv)};
}

std::optional<std::string> relay_sdpa_bw_unsupported_reason(
    const ttnn::Tensor& query, const ttnn::Tensor& key, const ttnn::Tensor& value) {
    namespace device = ops::relay_sdpa_bw::device;
    if (query.storage_type() != ttnn::StorageType::DEVICE || !query.is_allocated()) {
        return "it needs device-allocated tensors";
    }
    if (query.device()->arch() != tt::ARCH::BLACKHOLE) {
        return "it runs on Blackhole only";
    }
    for (const ttnn::Tensor* t : {&query, &key, &value}) {
        if (t->storage_type() != ttnn::StorageType::DEVICE || !t->is_allocated() ||
            t->dtype() != ttnn::DataType::BFLOAT16 || t->layout() != ttnn::Layout::TILE ||
            t->memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
            return "it needs bf16 interleaved TILE query, key and value";
        }
        if (t->device() != query.device()) {
            return "query, key and value must be on the same device";
        }
        const auto& tile = t->tensor_spec().tile();
        if (tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
            return "it needs 32x32 tiles for query, key and value";
        }
    }
    const auto& shape = query.logical_shape();
    const auto& ks = key.logical_shape();
    if (shape.rank() != 4U || ks.rank() != 4U || value.logical_shape() != ks || shape[0] == 0U || shape[1] == 0U ||
        shape[2] == 0U || shape[3] == 0U || ks[0] != shape[0] || ks[1] == 0U || shape[1] % ks[1] != 0U ||
        ks[2] != shape[2] || ks[3] != shape[3]) {
        return fmt::format(
            "it needs non-empty (B, H, S, d) query and (B, Hk, S, d) key and value with H a multiple of Hk, got {}, "
            "{}, {}", shape, ks, value.logical_shape());
    }
    const auto [B, H, S, d] = shape.to_array_4D();
    if (S % tt::constants::TILE_HEIGHT != 0U || d % tt::constants::TILE_WIDTH != 0U) {
        return fmt::format("S = {}, d = {} fits no relay core layout", S, d);
    }
    for (const ttnn::Tensor* t : {&query, &key, &value}) {
        if (t->padded_shape() != t->logical_shape()) {
            return "it needs query, key and value with tile-only padding";
        }
    }
    const auto plan = device::find_relay_plan(*query.device(), S, d);
    if (!plan) {
        return fmt::format("S = {}, d = {} fits no relay core layout", S, d);
    }
    const uint32_t max_heads = device::relay_max_group_heads(plan->capacity, B, H, ks[1]);
    if (max_heads > device::kMaxHeadsPerGroup) {
        return fmt::format(
            "a core group would run {} query heads, exceeding the {}-head runtime-arg limit",
            max_heads, device::kMaxHeadsPerGroup);
    }
    return std::nullopt;
}

}  // namespace ttml::metal
