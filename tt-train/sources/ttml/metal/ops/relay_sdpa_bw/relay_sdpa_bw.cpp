// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_sdpa_bw.hpp"

#include <cmath>
#include <fmt/format.h>

#include "device/relay_planner.hpp"
#include "device/relay_sdpa_bw_device_operation.hpp"
#include "metal/common/tensor_validation.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

namespace ttml::metal {

namespace {

// (copies * B, Hk, S, d) -> (B, Hk, S, d): copy r of KV head u sits at head r * B * Hk + u.
ttnn::Tensor sum_grad_copies(const ttnn::Tensor& grad, uint32_t batch) {
    const auto [rows, Hk, S, d] = grad.logical_shape().to_array_4D();
    if (rows == batch) {
        return grad;
    }
    const auto copies = ttnn::reshape(grad, ttnn::Shape({rows / batch, batch * Hk, S, d}));
    return ttnn::reshape(
        ttml::ttnn_fixed::sum_ttnn(copies, /*dim=*/0, /*keep_dim=*/true), ttnn::Shape({batch, Hk, S, d}));
}

}  // namespace

std::array<ttnn::Tensor, 3> relay_sdpa_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& intermediates,
    std::optional<uint32_t> block_tiles,
    AttentionMaskType mask_type,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid) {
    namespace device = ops::relay_sdpa_bw::device;
    constexpr std::string_view kOp = "RelaySDPABackward";
    device::validate_relay_plan_inputs(query, key, block_tiles, mask_type, sub_core_grid);

    const auto& shape = query.logical_shape();
    const auto check_operand = [&](const ttnn::Tensor& tensor,
                                   std::string_view name,
                                   const ttnn::Shape& expected,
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
        intermediates,
        "intermediates",
        ttnn::Shape({B, H, S, tt::constants::TILE_WIDTH}),
        {.dtypes = {tt::tt_metal::DataType::FLOAT32}});

    // D = rowsum(dO * O) in FP32, value in column 0; the bf16 multiply writes FP32 directly.
    const auto row_scalar = ttml::ttnn_fixed::sum_ttnn(
        ttnn::multiply(grad_output, attn_output, ttnn::DataType::FLOAT32), /*dim=*/3, /*keep_dim=*/true);

    // Precompute score seed -(L + 0.5 * ln(d)) * sqrt(d) on device to avoid scalar software FP32 on BRISC.
    const auto head_dim = static_cast<float>(d);
    const auto score_seed = ttnn::multiply(ttnn::add(intermediates, 0.5F * std::log(head_dim)), -std::sqrt(head_dim));

    auto [grad_query, grad_key, grad_value] = ttnn::prim::ttml_relay_sdpa_bw(
        query,
        key,
        value,
        grad_output,
        score_seed,
        row_scalar,
        block_tiles,
        mask_type,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sub_core_grid);
    return {std::move(grad_query), sum_grad_copies(grad_key, B), sum_grad_copies(grad_value, B)};
}

std::optional<std::string> relay_sdpa_bw_unsupported_reason(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid) {
    namespace device = ops::relay_sdpa_bw::device;
    if (!device::is_supported_relay_mask_type(mask_type)) {
        return "it does not support an arbitrary attention mask";
    }
    if (query.storage_type() != ttnn::StorageType::DEVICE || !query.is_allocated()) {
        return "it needs device-allocated tensors";
    }
    if (query.device()->arch() != tt::ARCH::BLACKHOLE) {
        return "it runs on Blackhole only";
    }
    for (const ttnn::Tensor* tensor : {&query, &key, &value}) {
        if (tensor->storage_type() != ttnn::StorageType::DEVICE || !tensor->is_allocated() ||
            tensor->dtype() != ttnn::DataType::BFLOAT16 || tensor->layout() != ttnn::Layout::TILE ||
            tensor->memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
            return "it needs bf16 interleaved TILE query, key and value";
        }
        if (tensor->device() != query.device()) {
            return "query, key and value must be on the same device";
        }
        const auto& tile = tensor->tensor_spec().tile();
        if (tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
            return "it needs 32x32 tiles for query, key and value";
        }
    }
    const auto& shape = query.logical_shape();
    const auto& key_shape = key.logical_shape();
    if (shape.rank() != 4U || key_shape.rank() != 4U || value.logical_shape() != key_shape || shape[0] == 0U ||
        shape[1] == 0U || shape[2] == 0U || shape[3] == 0U || key_shape[0] != shape[0] || key_shape[1] == 0U ||
        shape[1] % key_shape[1] != 0U || key_shape[2] != shape[2] || key_shape[3] != shape[3]) {
        return fmt::format(
            "it needs non-empty (B, H, S, d) query and (B, Hk, S, d) key and value with H a multiple of Hk, got {}, "
            "{}, {}",
            shape,
            key_shape,
            value.logical_shape());
    }
    const auto [B, H, S, d] = shape.to_array_4D();
    const uint32_t Hk = key_shape[1];
    if (S % tt::constants::TILE_HEIGHT != 0U || d % tt::constants::TILE_WIDTH != 0U) {
        return fmt::format("S = {}, d = {} fits no relay core layout", S, d);
    }
    for (const ttnn::Tensor* tensor : {&query, &key, &value}) {
        if (tensor->padded_shape() != tensor->logical_shape()) {
            return "it needs query, key and value with tile-only padding";
        }
    }
    const auto plan = device::find_relay_plan(*query.device(), S, d, B * H, mask_type, sub_core_grid, B * Hk);
    if (!plan.has_value()) {
        return fmt::format("S = {}, d = {} fits no relay core layout", S, d);
    }
    const auto summary = device::relay_summarize_head_load(plan->capacity, B, H, Hk);
    const uint32_t max_heads = device::relay_max_heads_per_group(plan->multi_pass());
    if (summary.max_heads_per_group > max_heads) {
        return fmt::format(
            "a core group would run {} query heads, exceeding the {}-head runtime-arg limit",
            summary.max_heads_per_group,
            max_heads);
    }
    return std::nullopt;
}

}  // namespace ttml::metal
