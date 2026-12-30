// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw_kv_device_operation.hpp"

#include <cstdint>
#include <ttnn/tensor/tensor_utils.hpp>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/sdpa_bw_grouping.hpp"
#include "metal/common/sdpa_kv_units.hpp"
#include "metal/common/tensor_validation.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::sdpa_bw::device {

using namespace tt::tt_metal;
using namespace ttnn;

SDPABackwardKVDeviceOperation::program_factory_t SDPABackwardKVDeviceOperation::select_program_factory(
    const operation_attributes_t& args, const tensor_args_t&) {
    if (args.query_tile_ranges.size() > 1U) {
        return SDPABackwardKVPerDeviceProgramFactory{};
    }
    return SDPABackwardKVProgramFactory{};
}

void SDPABackwardKVDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& grad_output = tensor_args.grad_output;
    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;

    // Validate that input and output tensor shapes are compatible
    const auto grad_output_shape = grad_output.logical_shape();
    const auto query_shape = query.logical_shape();
    const auto key_shape = key.logical_shape();
    const auto value_shape = value.logical_shape();

    TT_FATAL(
        grad_output_shape[0] == query_shape[0] && grad_output_shape[1] == query_shape[1] &&
            grad_output_shape[2] == query_shape[2] && grad_output_shape[3] == value_shape[3],
        "Grad output must match query in B, H, S and value in D. Got grad_output={}, query={}, value={}",
        grad_output_shape,
        query_shape,
        value_shape);

    TT_FATAL(
        key_shape[0] == value_shape[0] && key_shape[1] == value_shape[1] && key_shape[2] == value_shape[2],
        "Key and Value must have matching B, H, S (inner dim can differ). Got Key={}, Value={}",
        key_shape,
        value_shape);

    // The sequence lengths may differ (checked against the mask type below).
    TT_FATAL(
        query_shape[0] == key_shape[0],
        "Batch dimensions must match between query {} and key {}",
        query_shape,
        key_shape);

    const uint32_t kv_rows_per_item = operation_attributes.kv_rows_per_item;
    const uint32_t Kt = key.padded_shape()[2] / tt::constants::TILE_HEIGHT;
    TT_FATAL(
        kv_rows_per_item <= 1U || ttml::metal::sdpa_bw_grouping::valid_kv_rows_per_item(kv_rows_per_item, Kt),
        "SDPABackwardKV: kv_rows_per_item {} must divide the {} key sequence tiles into an even number of items",
        kv_rows_per_item,
        Kt);

    // Validate data formats. The program factory sizes every input CB for BFLOAT16 tiles,
    // so any other dtype would overrun CB pages and silently corrupt gradients.
    // Activations and the mask go through TensorAccessor and were never required to be interleaved; only the
    // intermediates are.
    const DeviceTensorRequirements any_memory_layout{.memory_layout = std::nullopt};
    check_device_tensor(grad_output, "SDPABackwardKV", "grad_output", any_memory_layout);
    check_device_tensor(query, "SDPABackwardKV", "query", any_memory_layout);
    check_device_tensor(key, "SDPABackwardKV", "key", any_memory_layout);
    check_device_tensor(value, "SDPABackwardKV", "value", any_memory_layout);

    // Validate device placement
    TT_FATAL(
        grad_output.device() == query.device() && query.device() == key.device() && key.device() == value.device(),
        "All input tensors must be on the same device");

    // Requested outputs. Only grad_K consumes u_scaler (through dS).
    TT_FATAL(
        operation_attributes.outputs.grad_key || operation_attributes.outputs.grad_value,
        "SDPABackwardKV: at least one of outputs.grad_key and outputs.grad_value must be set");
    TT_FATAL(
        operation_attributes.outputs.grad_key || !tensor_args.preallocated_grad_key.has_value(),
        "SDPABackwardKV: preallocated_grad_key given but outputs.grad_key is false");
    TT_FATAL(
        operation_attributes.outputs.grad_value || !tensor_args.preallocated_grad_value.has_value(),
        "SDPABackwardKV: preallocated_grad_value given but outputs.grad_value is false");
    TT_FATAL(
        !operation_attributes.outputs.grad_key || tensor_args.u_scaler.has_value(),
        "SDPABackwardKV: u_scaler is required when outputs.grad_key is set");

    const auto [qB, qH, qS, qE] = query_shape.to_array_4D();

    if (tensor_args.u_scaler.has_value()) {
        const auto& u_scaler = tensor_args.u_scaler.value();
        TT_FATAL(u_scaler.device() == query.device(), "u_scaler must be on the same device as query");
        check_device_tensor(
            u_scaler,
            "SDPABackwardKV",
            "u_scaler",
            {.dtypes = {tt::tt_metal::DataType::FLOAT32}, .memory_layout = std::nullopt});

        const auto u_shape = u_scaler.padded_shape();
        const auto expected_rows = qB * qH * qS;
        TT_FATAL(
            u_shape[-2] == expected_rows && u_shape[-1] == tt::constants::TILE_WIDTH,
            "u_scaler shape mismatch: expected (*, {}, {}), got {}",
            expected_rows,
            tt::constants::TILE_WIDTH,
            u_shape);
    }

    // Extract and validate heads from tensor shapes
    const auto [kB, kH, kS, kE] = key_shape.to_array_4D();
    const auto [vB, vH, vS, vE] = value_shape.to_array_4D();

    // The softmax scaler is 1/sqrt(head_dim) computed from the padded shape and kernels
    // iterate the padded sequence, so tile padding on S or head_dim would silently
    // mis-scale attention instead of erroring out.
    // V's head_dim never feeds the softmax scaler and non-tile-aligned vdim is a
    // supported configuration (DiffVDim), so V is only checked on the sequence dim.
    const auto check_tile_aligned = [](const ttnn::Tensor& tensor, const char* name, bool check_last_dim) {
        const auto& logical = tensor.logical_shape();
        const auto& padded = tensor.padded_shape();
        TT_FATAL(
            (!check_last_dim || logical[-1] == padded[-1]) && logical[-2] == padded[-2],
            "Tensor '{}' must be tile-aligned in sequence{} (padded shape == logical shape). "
            "Got logical={}, padded={}",
            name,
            check_last_dim ? " and head_dim" : "",
            logical,
            padded);
    };
    check_tile_aligned(query, "Query", /*check_last_dim=*/true);
    check_tile_aligned(key, "Key", /*check_last_dim=*/true);
    check_tile_aligned(value, "Value", /*check_last_dim=*/false);

    // The reader streams `intermediates` (forward-pass logsumexp) as FP32 tiles via a
    // TensorAccessor, which handles DRAM and L1 interleaved buffers alike; a wrong tensor
    // here would produce garbage gradients with no error. sdpa_fw allocates it with query's
    // memory config, so an L1-interleaved query legitimately yields L1-interleaved
    // intermediates — only sharded layouts are unsupported.
    const auto& intermediates = tensor_args.intermediates;
    TT_FATAL(intermediates.device() == query.device(), "intermediates must be on the same device as query");
    check_device_tensor(
        intermediates, "SDPABackwardKV", "intermediates", {.dtypes = {tt::tt_metal::DataType::FLOAT32}});
    {
        constexpr uint32_t kIntermediateWidth = 32U;  // one logsumexp tile per query row
        const auto interm_shape = intermediates.logical_shape();
        TT_FATAL(
            interm_shape[0] == qB && interm_shape[1] == qH && interm_shape[2] == qS &&
                interm_shape[3] == kIntermediateWidth,
            "intermediates shape must be (B, q_heads, S, 32) = ({}, {}, {}, {}). Got {}",
            qB,
            qH,
            qS,
            kIntermediateWidth,
            interm_shape);
    }

    // Dropout backward is not implemented; accepting a nonzero probability would silently
    // return gradients of the dropout-free forward.
    TT_FATAL(
        operation_attributes.dropout_probability == 0.0F,
        "Dropout is not supported in SDPA backward. Got dropout_probability={}, expected 0.0.",
        operation_attributes.dropout_probability);

    TT_FATAL(
        qH > 0 && kH > 0 && vH > 0,
        "Number of heads must be greater than zero. Got q_heads={}, kv_heads={}, v_heads={}",
        qH,
        kH,
        vH);

    TT_FATAL(
        qH % kH == 0,
        "Number of query heads ({}) must be divisible by number of key/value heads ({}) for grouped attention.",
        qH,
        kH);

    TT_FATAL(kH == vH, "Key and Value must have the same number of heads. Got key_heads={}, value_heads={}", kH, vH);
    // Queries may attend keys of another length unless the mask is causal (its diagonal pairs row i of Q with row i of
    // K).
    TT_FATAL(
        qS == kS || operation_attributes.mask_type != AttentionMaskType::Causal,
        "A causal mask needs equal query and key lengths; got {} and {}. Pass an arbitrary mask instead.",
        qS,
        kS);

    TT_FATAL(qE == kE, "Query and Key must have the same embedding dimension. Got qEmbd={}, kEmbd={}", qE, kE);

    // Validate mask shape if provided - must be (1, 1, Sq, Sk)
    if (tensor_args.attn_mask.has_value()) {
        const auto& mask = tensor_args.attn_mask.value();
        check_device_tensor(mask, "SDPABackwardKV", "attn_mask", any_memory_layout);
        TT_FATAL(mask.device() == query.device(), "Attention mask must be on the same device as query");
        auto mask_shape = mask.logical_shape();
        auto [mB, mH, mS1, mS2] = mask_shape.to_array_4D();

        TT_FATAL(
            mB == 1 && mH == 1,
            "Attention mask must have shape (1, 1, Sq, Sk) for broadcasting. "
            "Got mask shape ({}, {}, {}, {}). "
            "Full (B, H, Sq, Sk) masks will be supported in a future PR.",
            mB,
            mH,
            mS1,
            mS2);

        TT_FATAL(
            mS1 == qS && mS2 == kS,
            "Attention mask must be (1, 1, query length, key length). "
            "Got mask shape ({}, {}, {}, {}), expected (1, 1, {}, {})",
            mB,
            mH,
            mS1,
            mS2,
            qS,
            kS);
    }

    if (!operation_attributes.query_tile_ranges.empty()) {
        TT_FATAL(
            operation_attributes.mask_type == AttentionMaskType::Arbitrary,
            "query_tile_ranges need an arbitrary mask: the kernels mask every visited tile with it");
        ttml::metal::validate_device_tile_ranges(
            operation_attributes.query_tile_ranges,
            tensor_args.query.device()->num_devices(),
            kS / tt::constants::TILE_HEIGHT,
            qS / tt::constants::TILE_HEIGHT,
            "SDPABackwardKV");
    }
    const uint32_t slots = operation_attributes.partial_slots;
    const uint32_t max_slots = operation_attributes.query_tile_ranges.empty()
                                   ? 1U
                                   : ttml::metal::max_kv_partial_slots(
                                         tensor_args.query.logical_shape()[1] / tensor_args.key.logical_shape()[1]);
    TT_FATAL(
        slots > 0U && max_slots % slots == 0U,
        "SDPABackwardKV: partial_slots must divide {} for this call, got {}",
        max_slots,
        slots);
    TT_FATAL(
        slots == 1U ||
            (!tensor_args.preallocated_grad_key.has_value() && !tensor_args.preallocated_grad_value.has_value()),
        "SDPABackwardKV: with partial_slots {} the op writes fp32 partial sums (summed by sdpa_bw), not into "
        "preallocated gradients",
        slots);

    // Validate mask type and mask tensor consistency
    TT_FATAL(
        !(operation_attributes.mask_type == AttentionMaskType::Arbitrary && !tensor_args.attn_mask.has_value()),
        "AttentionMaskType::Arbitrary requires a mask tensor to be provided.");

    TT_FATAL(
        !(operation_attributes.mask_type != AttentionMaskType::Arbitrary && tensor_args.attn_mask.has_value()),
        "Mask tensor provided but mask_type is not Arbitrary. "
        "Use AttentionMaskType::Arbitrary to apply a custom mask, "
        "or remove the mask tensor for None/Causal modes.");
}

SDPABackwardKVDeviceOperation::spec_return_value_t SDPABackwardKVDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (const uint32_t slots = operation_attributes.partial_slots; slots > 1U) {
        // fp32 partial sums, [B, kNH * slots, S, D], for each requested output; sdpa_bw sums each head's slots.
        auto partial = [&](const ttnn::Tensor& t) {
            const auto& s = t.logical_shape();
            return tt::tt_metal::TensorSpec(
                ttnn::Shape({s[0], s[1] * slots, s[2], s[3]}),
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, t.memory_config()));
        };
        return {
            operation_attributes.outputs.grad_key ? std::make_optional(partial(tensor_args.key)) : std::nullopt,
            operation_attributes.outputs.grad_value ? std::make_optional(partial(tensor_args.value)) : std::nullopt};
    }
    // Handle grad_key spec
    std::optional<tt::tt_metal::TensorSpec> grad_key_spec = std::nullopt;
    if (operation_attributes.outputs.grad_key) {
        grad_key_spec =
            tensor_args.preallocated_grad_key.has_value()
                ? tensor_args.preallocated_grad_key->tensor_spec()
                : tt::tt_metal::TensorSpec(
                      tensor_args.key.logical_shape(),
                      tt::tt_metal::TensorLayout(
                          tensor_args.key.dtype(), tt::tt_metal::Layout::TILE, tensor_args.key.memory_config()));
    }

    // Handle grad_value spec
    std::optional<tt::tt_metal::TensorSpec> grad_value_spec = std::nullopt;
    if (operation_attributes.outputs.grad_value) {
        grad_value_spec =
            tensor_args.preallocated_grad_value.has_value()
                ? tensor_args.preallocated_grad_value->tensor_spec()
                : tt::tt_metal::TensorSpec(
                      tensor_args.value.logical_shape(),
                      tt::tt_metal::TensorLayout(
                          tensor_args.value.dtype(), tt::tt_metal::Layout::TILE, tensor_args.value.memory_config()));
    }

    return {grad_key_spec, grad_value_spec};
}

// Every attribute and tensor spec except the range values, which are runtime arguments of the cached program.
ttsl::hash::hash_t SDPABackwardKVDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto keyed = args;
    keyed.query_tile_ranges = ttml::metal::hashed_tile_ranges(args.query_tile_ranges);
    return tt::tt_metal::operation::hash_operation<SDPABackwardKVDeviceOperation>(keyed, tensor_args);
}

SDPABackwardKVDeviceOperation::tensor_return_value_t SDPABackwardKVDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto [grad_key_spec, grad_value_spec] = compute_output_specs(operation_attributes, tensor_args);

    return {
        create_optional_output_tensor(grad_key_spec, tensor_args.preallocated_grad_key, tensor_args.key.device()),
        create_optional_output_tensor(
            grad_value_spec, tensor_args.preallocated_grad_value, tensor_args.value.device())};
}

}  // namespace ttml::metal::ops::sdpa_bw::device

namespace ttnn::prim {

ttml::metal::ops::sdpa_bw::device::SDPABackwardKVDeviceOperation::tensor_return_value_t ttml_sdpa_kv_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& key_tensor,
    const ttnn::Tensor& value_tensor,
    ttml::metal::AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& attn_mask,
    const ttnn::Tensor& intermediates,
    const std::optional<ttnn::Tensor>& u_scaler,
    const float dropout_probability,
    const ttml::metal::ops::sdpa_bw::device::kv::SDPABackwardKVOutputs& outputs,
    const std::optional<ttnn::Tensor>& preallocated_grad_key,
    const std::optional<ttnn::Tensor>& preallocated_grad_value,
    uint32_t kv_rows_per_item,
    const ttml::metal::DeviceTileRanges& query_tile_ranges,
    uint32_t partial_slots) {
    using OperationType = ttml::metal::ops::sdpa_bw::device::SDPABackwardKVDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .mask_type = mask_type,
        .dropout_probability = dropout_probability,
        .outputs = outputs,
        .kv_rows_per_item = kv_rows_per_item,
        .query_tile_ranges = query_tile_ranges,
        .partial_slots = partial_slots};

    auto tensor_args = OperationType::tensor_args_t{
        .grad_output = grad_output,
        .query = query_tensor,
        .key = key_tensor,
        .value = value_tensor,
        .attn_mask = attn_mask,
        .intermediates = intermediates,
        .u_scaler = u_scaler,
        .preallocated_grad_key = preallocated_grad_key,
        .preallocated_grad_value = preallocated_grad_value,
    };

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
