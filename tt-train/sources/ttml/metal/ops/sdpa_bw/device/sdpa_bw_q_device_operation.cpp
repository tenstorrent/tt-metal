// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw_q_device_operation.hpp"

#include <cstdint>
#include <ttnn/tensor/tensor_utils.hpp>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/tensor_validation.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::sdpa_bw::device {

using namespace tt::tt_metal;
using namespace ttnn;

SDPABackwardQDeviceOperation::program_factory_t SDPABackwardQDeviceOperation::select_program_factory(
    const operation_attributes_t& args, const tensor_args_t&) {
    if (args.key_tile_ranges.size() > 1U) {
        return SDPABackwardQPerDeviceProgramFactory{};
    }
    return SDPABackwardQProgramFactory{};
}

void SDPABackwardQDeviceOperation::validate_on_program_cache_miss(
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

    // Validate data formats. The program factory sizes every input CB for BFLOAT16 tiles,
    // so any other dtype would overrun CB pages and silently corrupt gradients.
    // Activations and the mask go through TensorAccessor and were never required to be interleaved; only the
    // intermediates are.
    const DeviceTensorRequirements any_memory_layout{.memory_layout = std::nullopt};
    check_device_tensor(grad_output, "SDPABackwardQ", "grad_output", any_memory_layout);
    check_device_tensor(tensor_args.attn_output, "SDPABackwardQ", "attn_output", any_memory_layout);
    check_device_tensor(query, "SDPABackwardQ", "query", any_memory_layout);
    check_device_tensor(key, "SDPABackwardQ", "key", any_memory_layout);
    check_device_tensor(value, "SDPABackwardQ", "value", any_memory_layout);

    // Validate device placement
    TT_FATAL(
        grad_output.device() == query.device() && tensor_args.attn_output.device() == query.device() &&
            query.device() == key.device() && key.device() == value.device(),
        "All input tensors must be on the same device");

    // Extract and validate heads from tensor shapes
    const auto [qB, qH, qS, qE] = query_shape.to_array_4D();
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
    check_device_tensor(intermediates, "SDPABackwardQ", "intermediates", {.dtypes = {tt::tt_metal::DataType::FLOAT32}});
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

    const uint32_t heads_per_item = operation_attributes.heads_per_item;
    TT_FATAL(
        heads_per_item == 0U || (qH / kH) % heads_per_item == 0U,
        "SDPABackwardQ: heads_per_item {} must divide the {} query heads per key/value head",
        heads_per_item,
        qH / kH);

    TT_FATAL(qE == kE, "Query and Key must have the same embedding dimension. Got qEmbd={}, kEmbd={}", qE, kE);

    // Validate attn_output shape: must match grad_output (B, H, S, vE)
    const auto attn_output_shape = tensor_args.attn_output.logical_shape();
    TT_FATAL(
        attn_output_shape[0] == grad_output_shape[0] && attn_output_shape[1] == grad_output_shape[1] &&
            attn_output_shape[2] == grad_output_shape[2] && attn_output_shape[3] == vE,
        "attn_output must match grad_output shape (B, H, S) and value in D. "
        "Got attn_output={}, grad_output={}, value={}",
        attn_output_shape,
        grad_output_shape,
        value_shape);

    // Validate mask shape if provided - must be (1, 1, Sq, Sk)
    if (tensor_args.attn_mask.has_value()) {
        const auto& mask = tensor_args.attn_mask.value();
        check_device_tensor(mask, "SDPABackwardQ", "attn_mask", any_memory_layout);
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

    if (!operation_attributes.key_tile_ranges.empty()) {
        TT_FATAL(
            operation_attributes.mask_type == AttentionMaskType::Arbitrary,
            "key_tile_ranges need an arbitrary mask: the kernels mask every visited tile with it");
        ttml::metal::validate_device_tile_ranges(
            operation_attributes.key_tile_ranges,
            tensor_args.query.device()->num_devices(),
            qS / tt::constants::TILE_HEIGHT,
            kS / tt::constants::TILE_HEIGHT,
            "SDPABackwardQ");
    }

    // Validate mask type and mask tensor consistency
    TT_FATAL(
        !(operation_attributes.mask_type == AttentionMaskType::Arbitrary && !tensor_args.attn_mask.has_value()),
        "AttentionMaskType::Arbitrary requires a mask tensor to be provided.");

    TT_FATAL(
        !(operation_attributes.mask_type != AttentionMaskType::Arbitrary && tensor_args.attn_mask.has_value()),
        "Mask tensor provided but mask_type is not Arbitrary. "
        "Use AttentionMaskType::Arbitrary to apply a custom mask, "
        "or remove the mask tensor for None/Causal modes.");

    // Validate gate input. The program factory keys CB creation and kernel defines off
    // `has_gate`, so it must agree with whether a gate tensor was actually passed.
    TT_FATAL(
        operation_attributes.has_gate == tensor_args.gate.has_value(),
        "has_gate ({}) must match whether a gate tensor was provided ({}).",
        operation_attributes.has_gate,
        tensor_args.gate.has_value());

    if (tensor_args.gate.has_value()) {
        const auto& gate = tensor_args.gate.value();
        check_device_tensor(gate, "SDPABackwardQ", "gate", any_memory_layout);
        TT_FATAL(gate.device() == query.device(), "Gate must be on the same device as query");
        // The forward gates the attention output elementwise, so the gate has the same (B, H, S, vE) shape as
        // grad_output.
        TT_FATAL(
            gate.logical_shape() == grad_output_shape,
            "Gate shape must match grad_output shape (B, H, S, vE). Got gate={}, grad_output={}",
            gate.logical_shape(),
            grad_output_shape);
    }

    // A preallocated grad_gate only makes sense when the gate is present.
    TT_FATAL(
        tensor_args.gate.has_value() || !tensor_args.preallocated_grad_gate.has_value(),
        "preallocated_grad_gate requires a gate tensor.");

    // Requested outputs.
    TT_FATAL(
        operation_attributes.outputs.grad_query || operation_attributes.outputs.u_scaler ||
            operation_attributes.outputs.grad_gate || operation_attributes.outputs.gated_grad_output,
        "SDPABackwardQ: at least one output must be requested");
    TT_FATAL(
        operation_attributes.has_gate ||
            (!operation_attributes.outputs.grad_gate && !operation_attributes.outputs.gated_grad_output),
        "SDPABackwardQ: outputs.grad_gate and outputs.gated_grad_output require a gate tensor");
    TT_FATAL(
        operation_attributes.outputs.grad_query || !tensor_args.preallocated_grad_query.has_value(),
        "SDPABackwardQ: preallocated_grad_query given but outputs.grad_query is false");
    TT_FATAL(
        operation_attributes.outputs.u_scaler || !tensor_args.preallocated_u_scaler.has_value(),
        "SDPABackwardQ: preallocated_u_scaler given but outputs.u_scaler is false");
    TT_FATAL(
        operation_attributes.outputs.grad_gate || !tensor_args.preallocated_grad_gate.has_value(),
        "SDPABackwardQ: preallocated_grad_gate given but outputs.grad_gate is false");

    // The writer fills grad_gate with (B, H, S, vE) BFLOAT16 tiles, so a caller-provided buffer of another shape
    // or dtype would be overrun or misread.
    if (tensor_args.preallocated_grad_gate.has_value()) {
        const auto& grad_gate = tensor_args.preallocated_grad_gate.value();
        check_device_tensor(grad_gate, "SDPABackwardQ", "preallocated_grad_gate", any_memory_layout);
        TT_FATAL(grad_gate.device() == query.device(), "preallocated_grad_gate must be on the same device as query");
        TT_FATAL(
            grad_gate.logical_shape() == grad_output_shape,
            "preallocated_grad_gate shape must match grad_output shape (B, H, S, vE). Got preallocated_grad_gate={}, "
            "grad_output={}",
            grad_gate.logical_shape(),
            grad_output_shape);
    }
}

SDPABackwardQDeviceOperation::spec_return_value_t SDPABackwardQDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // grad_query spec
    std::optional<tt::tt_metal::TensorSpec> grad_query_spec = std::nullopt;
    if (operation_attributes.outputs.grad_query) {
        grad_query_spec =
            tensor_args.preallocated_grad_query.has_value()
                ? tensor_args.preallocated_grad_query->tensor_spec()
                : tt::tt_metal::TensorSpec(
                      tensor_args.query.logical_shape(),
                      tt::tt_metal::TensorLayout(
                          tensor_args.query.dtype(), tt::tt_metal::Layout::TILE, tensor_args.query.memory_config()));
    }

    // u_scaler spec: one tile per query row, shape = (B*NH*St, 1) in tiles = (B*NH*S, 32) in elements
    // stored as Float32 DRAM interleaved
    std::optional<tt::tt_metal::TensorSpec> u_scaler_spec = std::nullopt;
    if (operation_attributes.outputs.u_scaler) {
        u_scaler_spec =
            tensor_args.preallocated_u_scaler.has_value() ? tensor_args.preallocated_u_scaler->tensor_spec() : [&]() {
                const auto [B, NH, S, E] = tensor_args.query.padded_shape().to_array_4D();
                auto u_scaler_shape = ttnn::Shape({1, 1, B * NH * S, tt::constants::TILE_WIDTH});
                auto mem_config = tt::tt_metal::MemoryConfig(
                    tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM);
                return tt::tt_metal::TensorSpec(
                    u_scaler_shape,
                    tt::tt_metal::TensorLayout(
                        tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, mem_config));
            }();
    }

    // Gate outputs: grad_gate = dY * Y * (1 - sigmoid(G)) and the gated upstream gradient
    // dO = dY * sigmoid(G) that the KV kernel consumes in place of grad_output. Both have
    // grad_output's shape (B, H, S, vE) and are only produced when a gate is present and they are requested.
    std::optional<tt::tt_metal::TensorSpec> grad_gate_spec = std::nullopt;
    std::optional<tt::tt_metal::TensorSpec> gated_grad_output_spec = std::nullopt;
    if (operation_attributes.has_gate) {
        const auto& grad_output = tensor_args.grad_output;
        const auto grad_output_like_spec = tt::tt_metal::TensorSpec(
            grad_output.logical_shape(),
            tt::tt_metal::TensorLayout(grad_output.dtype(), tt::tt_metal::Layout::TILE, grad_output.memory_config()));

        if (operation_attributes.outputs.grad_gate) {
            grad_gate_spec = tensor_args.preallocated_grad_gate.has_value()
                                 ? tensor_args.preallocated_grad_gate->tensor_spec()
                                 : grad_output_like_spec;
        }
        if (operation_attributes.outputs.gated_grad_output) {
            gated_grad_output_spec = grad_output_like_spec;
        }
    }

    return {grad_query_spec, u_scaler_spec, grad_gate_spec, gated_grad_output_spec};
}

// Every attribute and tensor spec except the range values, which are runtime arguments of the cached program.
ttsl::hash::hash_t SDPABackwardQDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto keyed = args;
    keyed.key_tile_ranges = ttml::metal::hashed_tile_ranges(args.key_tile_ranges);
    return tt::tt_metal::operation::hash_operation<SDPABackwardQDeviceOperation>(keyed, tensor_args);
}

SDPABackwardQDeviceOperation::tensor_return_value_t SDPABackwardQDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto [grad_query_spec, u_scaler_spec, grad_gate_spec, gated_grad_output_spec] =
        compute_output_specs(operation_attributes, tensor_args);

    auto* device = tensor_args.query.device();

    return {
        create_optional_output_tensor(grad_query_spec, tensor_args.preallocated_grad_query, device),
        create_optional_output_tensor(u_scaler_spec, tensor_args.preallocated_u_scaler, device),
        create_optional_output_tensor(grad_gate_spec, tensor_args.preallocated_grad_gate, device),
        create_optional_output_tensor(gated_grad_output_spec, /*preallocated=*/std::nullopt, device)};
}

}  // namespace ttml::metal::ops::sdpa_bw::device

namespace ttnn::prim {

ttml::metal::ops::sdpa_bw::device::SDPABackwardQDeviceOperation::tensor_return_value_t ttml_sdpa_q_bw(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& attn_output,
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& key_tensor,
    const ttnn::Tensor& value_tensor,
    ttml::metal::AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& attn_mask,
    const ttnn::Tensor& intermediates,
    const float dropout_probability,
    const std::optional<ttml::metal::ops::sdpa_bw::device::q::SDPABackwardQOutputs>& outputs,
    const std::optional<ttnn::Tensor>& preallocated_grad_query,
    const std::optional<ttnn::Tensor>& preallocated_u_scaler,
    const std::optional<ttnn::Tensor>& gate,
    const std::optional<ttnn::Tensor>& preallocated_grad_gate,
    uint32_t heads_per_item,
    const ttml::metal::DeviceTileRanges& key_tile_ranges) {
    using OperationType = ttml::metal::ops::sdpa_bw::device::SDPABackwardQDeviceOperation;
    using Outputs = ttml::metal::ops::sdpa_bw::device::q::SDPABackwardQOutputs;

    // An unset `outputs` follows the gate: a gated caller gets grad_gate and the gated dO, which the KV op must then
    // consume in place of grad_output. A gate output requested without a gate is rejected by validation rather than
    // dropped.
    auto operation_attributes = OperationType::operation_attributes_t{
        .mask_type = mask_type,
        .dropout_probability = dropout_probability,
        .has_gate = gate.has_value(),
        .outputs = outputs.value_or(Outputs{
            .grad_query = true,
            .u_scaler = true,
            .grad_gate = gate.has_value(),
            .gated_grad_output = gate.has_value()}),
        .heads_per_item = heads_per_item,
        .key_tile_ranges = key_tile_ranges};

    auto tensor_args = OperationType::tensor_args_t{
        .grad_output = grad_output,
        .attn_output = attn_output,
        .query = query_tensor,
        .key = key_tensor,
        .value = value_tensor,
        .attn_mask = attn_mask,
        .intermediates = intermediates,
        .preallocated_grad_query = preallocated_grad_query,
        .preallocated_u_scaler = preallocated_u_scaler,
        .gate = gate,
        .preallocated_grad_gate = preallocated_grad_gate,
    };
    // With more query tile rows per core than the runtime arguments hold, visit every key tile: the mask gives the same
    // gradient.
    const auto& query_shape = query_tensor.padded_shape();
    const auto grid = query_tensor.device()->compute_with_storage_grid_size();
    const uint32_t rows = query_shape[0] * query_shape[1] * (query_shape[2] / tt::constants::TILE_HEIGHT);
    if (tt::div_up(rows, static_cast<uint32_t>(grid.x * grid.y)) > ttml::metal::kMaxRangeRows) {
        operation_attributes.key_tile_ranges.clear();
    }

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
