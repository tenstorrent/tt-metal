// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_sdpa_bw_device_operation.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

#include "metal/common/tensor_validation.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

namespace {

constexpr std::string_view kOp = "RelaySDPABackward";

DeviceTensorRequirements fp32_req() {
    return {.dtypes = {tt::tt_metal::DataType::FLOAT32}};
}

void check_standard_tile(const ttnn::Tensor& tensor, std::string_view name) {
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
}

void check_operand(
    const ttnn::Tensor& tensor,
    const ttnn::Tensor& query,
    std::string_view name,
    const ttnn::Shape& expected,
    const DeviceTensorRequirements& req = {}) {
    check_device_tensor(tensor, kOp, name, req);
    check_same_device(tensor, query, kOp, name, "query");
    check_standard_tile(tensor, name);
    check_shape(tensor, kOp, name, expected);
}

void validate_preallocated(
    const std::optional<ttnn::Tensor>& output,
    const ttnn::Tensor& query,
    std::string_view name,
    const ttnn::Shape& expected) {
    if (output.has_value()) {
        check_operand(*output, query, name, expected, fp32_req());
    }
}

tt::tt_metal::TensorSpec gradient_spec(const std::optional<ttnn::Tensor>& preallocated, const ttnn::Shape& shape) {
    return preallocated.has_value()
               ? preallocated->tensor_spec()
               : tt::tt_metal::TensorSpec(
                     shape,
                     tt::tt_metal::TensorLayout(
                         tt::tt_metal::DataType::FLOAT32,
                         tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                         ttnn::DRAM_MEMORY_CONFIG));
}

ttnn::Tensor gradient_tensor(
    const std::optional<ttnn::Tensor>& preallocated, const tt::tt_metal::TensorSpec& spec, const ttnn::Tensor& query) {
    return preallocated.has_value() ? preallocated.value() : ttnn::create_device_tensor(spec, query.device());
}

}  // namespace

RelayLoadSummary validate_relay_plan_inputs(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    std::optional<uint32_t> block_tiles,
    AttentionMaskType mask_type,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid) {
    TT_FATAL(
        is_supported_relay_mask_type(mask_type),
        "{}: only Causal and None attention masks are supported (Arbitrary mask is not supported)",
        kOp);
    check_device_tensor(query, kOp, "query");
    check_standard_tile(query, "query");
    TT_FATAL(query.device()->arch() == tt::ARCH::BLACKHOLE, "{} is only supported on Blackhole.", kOp);

    const auto& shape = query.logical_shape();
    TT_FATAL(
        shape.rank() == 4U && shape[0] > 0U && shape[1] > 0U && shape[2] > 0U && shape[3] > 0U,
        "{}: query must be non-empty (B, H, S, d), got {}",
        kOp,
        shape);
    TT_FATAL(
        shape[2] % tt::constants::TILE_HEIGHT == 0U && shape[3] % tt::constants::TILE_WIDTH == 0U,
        "{}: S and d must be multiples of 32, got query {}",
        kOp,
        shape);
    check_tile_padding(query, kOp, "query");

    check_device_tensor(key, kOp, "key");
    check_same_device(key, query, kOp, "key", "query");
    check_standard_tile(key, "key");
    const auto& key_shape = key.logical_shape();
    TT_FATAL(
        key_shape.rank() == 4U && key_shape[0] == shape[0] && key_shape[1] > 0U && shape[1] % key_shape[1] == 0U &&
            key_shape[2] == shape[2] && key_shape[3] == shape[3],
        "{}: key must be (B, Hk, S, d) with query heads a multiple of Hk, for query {} got {}",
        kOp,
        shape,
        key_shape);
    check_tile_padding(key, kOp, "key");

    const auto [B, H, S, d] = shape.to_array_4D();
    const uint32_t Hk = key_shape[1];
    const auto plan =
        plan_relay_layout(*query.device(), S, d, block_tiles, B * H, mask_type, sub_core_grid, B * Hk);
    const auto summary = relay_summarize_head_load(plan.capacity, B, H, Hk);
    check_relay_head_load(summary.max_heads_per_group, plan.multi_pass());
    return summary;
}

void RelaySDPABackwardDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& t) {
    const auto summary = validate_relay_plan_inputs(t.query, t.key, args.block_tiles, args.mask_type, args.sub_core_grid);
    const auto& shape = t.query.logical_shape();
    const auto& key_shape = t.key.logical_shape();
    const auto [B, H, S, d] = shape.to_array_4D();
    const ttnn::Shape stat_shape({B, H, S, tt::constants::TILE_WIDTH});

    check_operand(t.value, t.query, "value", key_shape);
    check_operand(t.grad_output, t.query, "grad_output", shape);
    check_operand(t.score_seed, t.query, "score_seed", stat_shape, fp32_req());

    check_device_tensor(t.row_scalar, kOp, "row_scalar", fp32_req());
    check_same_device(t.row_scalar, t.query, kOp, "row_scalar", "query");
    check_standard_tile(t.row_scalar, "row_scalar");
    const auto& rs = t.row_scalar.logical_shape();
    TT_FATAL(
        rs == ttnn::Shape({B, H, S, 1U}) || rs == stat_shape,
        "{}: row_scalar must be (B, H, S, 1) or (B, H, S, {}), got {}",
        kOp,
        tt::constants::TILE_WIDTH,
        rs);
    check_tile_padding(t.row_scalar, kOp, "row_scalar");

    validate_preallocated(t.preallocated_grad_query, t.query, "preallocated_grad_query", shape);
    if (t.preallocated_grad_key.has_value() || t.preallocated_grad_value.has_value()) {
        const ttnn::Shape grad_shape({summary.copies * B, key_shape[1], S, d});
        validate_preallocated(t.preallocated_grad_key, t.query, "preallocated_grad_key", grad_shape);
        validate_preallocated(t.preallocated_grad_value, t.query, "preallocated_grad_value", grad_shape);
    }
}

RelaySDPABackwardDeviceOperation::spec_return_value_t RelaySDPABackwardDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& t) {
    // dK, dV hold one (B, Hk, S, d) copy per (copy, KV head) unit of relay_assign_heads.
    // Validate here too since create_output_tensors runs before validate_on_program_cache_miss.
    const auto summary = validate_relay_plan_inputs(t.query, t.key, args.block_tiles, args.mask_type, args.sub_core_grid);
    const auto [B, H, S, d] = t.query.logical_shape().to_array_4D();
    const ttnn::Shape grad_shape({summary.copies * B, t.key.logical_shape()[1], S, d});
    return {
        gradient_spec(t.preallocated_grad_query, t.query.logical_shape()),
        gradient_spec(t.preallocated_grad_key, grad_shape),
        gradient_spec(t.preallocated_grad_value, grad_shape)};
}

// Not zero-filled: a copy's first query head overwrites every tile it visits, before any seeded one reads it.
RelaySDPABackwardDeviceOperation::tensor_return_value_t RelaySDPABackwardDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto [grad_query_spec, grad_key_spec, grad_value_spec] = compute_output_specs(args, tensor_args);
    const auto& query = tensor_args.query;
    return {
        gradient_tensor(tensor_args.preallocated_grad_query, grad_query_spec, query),
        gradient_tensor(tensor_args.preallocated_grad_key, grad_key_spec, query),
        gradient_tensor(tensor_args.preallocated_grad_value, grad_value_spec, query)};
}

}  // namespace ttml::metal::ops::relay_sdpa_bw::device

namespace ttnn::prim {

ttml::metal::ops::relay_sdpa_bw::device::RelaySDPABackwardDeviceOperation::tensor_return_value_t ttml_relay_sdpa_bw(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& score_seed,
    const ttnn::Tensor& row_scalar,
    std::optional<uint32_t> block_tiles,
    ttml::metal::AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& preallocated_grad_query,
    const std::optional<ttnn::Tensor>& preallocated_grad_key,
    const std::optional<ttnn::Tensor>& preallocated_grad_value,
    std::optional<tt::tt_metal::CoreRange> sub_core_grid) {
    using OperationType = ttml::metal::ops::relay_sdpa_bw::device::RelaySDPABackwardDeviceOperation;

    const auto operation_attributes = OperationType::operation_attributes_t{
        .block_tiles = block_tiles, .mask_type = mask_type, .sub_core_grid = sub_core_grid};
    const auto tensor_args = OperationType::tensor_args_t{
        .query = query,
        .key = key,
        .value = value,
        .grad_output = grad_output,
        .score_seed = score_seed,
        .row_scalar = row_scalar,
        .preallocated_grad_query = preallocated_grad_query,
        .preallocated_grad_key = preallocated_grad_key,
        .preallocated_grad_value = preallocated_grad_value,
    };
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
