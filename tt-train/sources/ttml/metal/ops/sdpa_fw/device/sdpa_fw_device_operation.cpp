// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fw_device_operation.hpp"

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/tensor_validation.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_device_operation_types.hpp"
#include "sdpa_fw_config.hpp"
#include "sdpa_fw_program_factory.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::sdpa_fw::device {

SDPAForwardDeviceOperation::program_factory_t SDPAForwardDeviceOperation::select_program_factory(
    const operation_attributes_t& args, const tensor_args_t&) {
    if (args.key_tile_ranges.size() > 1U) {
        return SDPAForwardPerDeviceProgramFactory{};
    }
    return SDPAForwardProgramFactory{};
}

void SDPAForwardDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    const auto& preallocated_output = tensor_args.preallocated_output;

    const auto check_tensor = [](const ttnn::Tensor& tensor,
                                 const std::string& name,
                                 const tt::tt_metal::Layout required_layout,
                                 const tt::tt_metal::DataType required_dtype) {
        check_device_tensor(tensor, "SDPAForward", name, {.dtypes = {required_dtype}, .layout = required_layout});

        TT_FATAL(
            tensor.padded_shape().rank() == 4U,
            "Tensor '{}' must have rank 4, but got rank {}",
            name,
            tensor.padded_shape().rank());
    };
    check_tensor(query, "Query", tt::tt_metal::Layout::TILE, tt::tt_metal::DataType::BFLOAT16);
    check_tensor(key, "Key", tt::tt_metal::Layout::TILE, tt::tt_metal::DataType::BFLOAT16);
    check_tensor(value, "Value", tt::tt_metal::Layout::TILE, tt::tt_metal::DataType::BFLOAT16);

    // The softmax scaler is 1/sqrt(head_dim) computed from the padded shape and kernels
    // iterate the padded sequence, so tile padding on S or Q/K head_dim would silently
    // mis-scale attention instead of erroring out. V's head_dim never feeds the scaler
    // and non-tile-aligned vdim is a supported configuration (DiffVDim), so V is only
    // checked on the sequence dim.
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

    auto query_shape = query.logical_shape();
    auto key_shape = key.logical_shape();
    auto value_shape = value.logical_shape();

    auto [qBt, qHt, qSt, qEt] = query_shape.to_array_4D();
    auto [kBt, kHt, kSt, kEt] = key_shape.to_array_4D();
    auto [vBt, vHt, vSt, vEt] = value_shape.to_array_4D();

    TT_FATAL(
        qHt > 0 && kHt > 0 && vHt > 0, "Number of heads must be greater than zero. Got heads={}, groups={}", qHt, kHt);
    TT_FATAL(
        qHt % kHt == 0,
        "Number of query heads ({}) must be divisible by number of key/value heads ({}) for grouped attention. "
        "This ensures each key/value group serves an integer number of query heads.",
        qHt,
        kHt);

    TT_FATAL(
        qBt == kBt && qBt == vBt && qEt == kEt,
        "Query, Key and Value must have the same batch size, and Query and Key the same inner dimension. Got "
        "shapes: Query={}, Key={}, Value={}",
        query_shape,
        key_shape,
        value_shape);
    // Queries may attend a key sequence of another length (for example a context plus the queries' own rows), unless
    // the mask is causal: the causal diagonal assumes row i of Q and row i of K sit at the same position.
    TT_FATAL(
        qSt == kSt || args.mask_type != AttentionMaskType::Causal,
        "A causal mask needs equal query and key lengths; got Query={}, Key={}. Pass an arbitrary mask instead.",
        query_shape,
        key_shape);

    TT_FATAL(
        kBt == vBt && kHt == vHt && kSt == vSt,
        "Key and Value must have the same batch size, number of heads, and sequence length "
        "(inner dimension can differ). Got Key={}, Value={}",
        key_shape,
        value_shape);

    // Validate mask shape if provided - must be (1, 1, Sq, Sk)
    if (tensor_args.mask.has_value()) {
        const auto& mask = tensor_args.mask.value();
        check_tensor(mask, "Attention Mask", tt::tt_metal::Layout::TILE, tt::tt_metal::DataType::BFLOAT16);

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
            mS1 == qSt && mS2 == kSt,
            "Attention mask must be (1, 1, query length, key length). "
            "Got mask shape ({}, {}, {}, {}), expected (1, 1, {}, {})",
            mB,
            mH,
            mS1,
            mS2,
            qSt,
            kSt);
    }

    if (!args.key_tile_ranges.empty()) {
        const uint32_t q_tiles = qSt / tt::constants::TILE_HEIGHT;
        const uint32_t k_tiles = kSt / tt::constants::TILE_HEIGHT;
        TT_FATAL(
            args.mask_type == AttentionMaskType::Arbitrary,
            "key_tile_ranges need an arbitrary mask: the kernels mask every visited tile with it");
        ttml::metal::validate_device_tile_ranges(
            args.key_tile_ranges, query.device()->num_devices(), q_tiles, k_tiles, "SDPAForward");
    }

    // Validate mask type and mask tensor consistency
    TT_FATAL(
        !(args.mask_type == AttentionMaskType::Arbitrary && !tensor_args.mask.has_value()),
        "AttentionMaskType::Arbitrary requires a mask tensor to be provided.");

    TT_FATAL(
        !(args.mask_type != AttentionMaskType::Arbitrary && tensor_args.mask.has_value()),
        "Mask tensor provided but mask_type is not Arbitrary. "
        "Use AttentionMaskType::Arbitrary to apply a custom mask, "
        "or remove the mask tensor for None/Causal modes.");

    // Validate gate input shape if provided
    if (tensor_args.gate.has_value()) {
        const auto& gate = tensor_args.gate.value();
        check_tensor(gate, "Gate", tt::tt_metal::Layout::TILE, tt::tt_metal::DataType::BFLOAT16);
        TT_FATAL(gate.device() == query.device(), "Gate must be on the same device as query");
        const auto gate_shape = gate.logical_shape();
        // Gate shape (B, H, S, vE) - heads NOT fused, inner dim matches V
        TT_FATAL(
            gate_shape[0] == query_shape[0] &&      // B
                gate_shape[1] == qHt &&             // H (heads NOT fused)
                gate_shape[2] == query_shape[2] &&  // S
                gate_shape[3] == vEt,               // D (matches V inner dim)
            "Invalid gate shape. Expected (B, H, S, vE) = ({}, {}, {}, {}), got {}. "
            "Query shape={}, Value shape={}",
            query_shape[0],
            qHt,
            query_shape[2],
            vEt,
            gate_shape,
            query_shape,
            value_shape);
    }

    if (preallocated_output.has_value()) {
        check_tensor(
            preallocated_output.value(),
            "Preallocated Output",
            tt::tt_metal::Layout::TILE,
            tt::tt_metal::DataType::BFLOAT16);

        const auto output_shape = preallocated_output->padded_shape();
        // Output shape (B, H, S, vE) - heads NOT fused, inner dim matches V
        TT_FATAL(
            output_shape[0] == query_shape[0] &&      // B
                output_shape[1] == qHt &&             // H (heads NOT fused)
                output_shape[2] == query_shape[2] &&  // S
                output_shape[3] == vEt,               // D (matches V inner dim)
            "Invalid preallocated output shape. Expected (B, H, S, vE) = ({}, {}, {}, {}), got {}. "
            "Query shape={}, Value shape={}",
            query_shape[0],
            qHt,
            query_shape[2],
            vEt,
            output_shape,
            query_shape,
            value_shape);
    }

    // TODO(vmelnykov): #28205 - Implement dropout support in SDPA forward operation
    // Currently dropout is not implemented
    TT_FATAL(
        args.dropout_probability == 0.0F,
        "Dropout is not currently supported in SDPA forward operation. "
        "Got dropout_probability={}, expected 0.0. "
        "See ticket #28205 for implementation status.",
        args.dropout_probability);

    if (args.return_intermediates && tensor_args.preallocated_intermediate.has_value()) {
        const auto& preallocated_intermediate = tensor_args.preallocated_intermediate.value();
        check_tensor(
            preallocated_intermediate,
            "Preallocated Intermediate",
            tt::tt_metal::Layout::TILE,
            tt::tt_metal::DataType::FLOAT32);

        auto interm_shape = preallocated_intermediate.padded_shape();
        // intermediate shape: (B, q_heads, S, 32) - 1 FP32 tile: logsumexp = max + log(sum_exp)
        constexpr uint32_t kIntermediateWidth = 32U;
        TT_FATAL(
            interm_shape[0] == qBt && interm_shape[1] == qHt && interm_shape[2] == qSt &&
                interm_shape[3] == kIntermediateWidth,
            "Preallocated intermediate shape must be (B, q_heads, S, 32). Got preallocated intermediate shape={}, "
            "q_heads={}",
            interm_shape,
            qHt);
    }

    // Program config: knob checks and the L1 budget of a fully specified config. The unset knobs are picked
    // by the program factory on a cache miss (this validator also runs on cache hits).
    check_chunks(
        args.program_config,
        shape_of(query, key, value, args.mask_type, args.has_gate, args.return_intermediates),
        available_l1_bytes(*query.device()));
}

spec_return_value_t SDPAForwardDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    spec_return_value_t output_specs;
    output_specs.reserve(1U + static_cast<uint32_t>(args.return_intermediates));

    if (tensor_args.preallocated_output.has_value()) {
        output_specs.push_back(tensor_args.preallocated_output->tensor_spec());
    } else {
        // Output shape is (B, qNH, S, vE) - batch/heads/seq from query, inner dim from value
        auto shape = tensor_args.query.logical_shape();
        shape[-1] = tensor_args.value.logical_shape()[-1];
        output_specs.emplace_back(
            shape,
            tt::tt_metal::TensorLayout(
                tensor_args.query.dtype(), tt::tt_metal::Layout::TILE, tensor_args.query.memory_config()));
    }

    if (args.return_intermediates) {
        if (tensor_args.preallocated_intermediate.has_value()) {
            output_specs.push_back(tensor_args.preallocated_intermediate->tensor_spec());
        } else {
            auto shape = tensor_args.query.logical_shape();
            // intermediate shape: (B, q_heads, S, 32) - 1 FP32 tile: logsumexp = max + log(sum_exp)
            shape[-1] = 32U;
            output_specs.emplace_back(
                shape,
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, tensor_args.query.memory_config()));
        }
    }

    return output_specs;
}

// Every attribute and tensor spec except the range values: they change per call and are runtime arguments of the
// cached program (the program factory rewrites them), so only whether ranges are given selects a program.
ttsl::hash::hash_t SDPAForwardDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto keyed = args;
    keyed.key_tile_ranges = ttml::metal::hashed_tile_ranges(args.key_tile_ranges);
    return tt::tt_metal::operation::hash_operation<SDPAForwardDeviceOperation>(keyed, tensor_args);
}

tensor_return_value_t SDPAForwardDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    tensor_return_value_t output_tensors;
    output_tensors.reserve(1U + static_cast<uint32_t>(args.return_intermediates));

    spec_return_value_t output_specs = compute_output_specs(args, tensor_args);

    if (tensor_args.preallocated_output.has_value()) {
        output_tensors.push_back(tensor_args.preallocated_output.value());
    } else {
        output_tensors.push_back(ttnn::create_device_tensor(output_specs[0], tensor_args.query.device()));
    }

    if (args.return_intermediates) {
        if (tensor_args.preallocated_intermediate.has_value()) {
            output_tensors.push_back(tensor_args.preallocated_intermediate.value());
        } else {
            output_tensors.push_back(ttnn::create_device_tensor(output_specs[1], tensor_args.query.device()));
        }
    }

    return output_tensors;
}

}  // namespace ttml::metal::ops::sdpa_fw::device

namespace ttnn::prim {

ttml::metal::ops::sdpa_fw::device::SDPAForwardDeviceOperation::tensor_return_value_t ttml_sdpa_fw(
    const ttnn::Tensor& query_tensor,
    const ttnn::Tensor& key_tensor,
    const ttnn::Tensor& value_tensor,
    ttml::metal::AttentionMaskType mask_type,
    const std::optional<ttnn::Tensor>& mask,
    const float dropout_probability,
    const bool return_intermediates,
    const ttml::metal::SDPAForwardProgramConfig& program_config,
    const std::optional<ttnn::Tensor>& preallocated_intermediate,
    const std::optional<ttnn::Tensor>& preallocated_output,
    const std::optional<ttnn::Tensor>& gate,
    const ttml::metal::DeviceTileRanges& key_tile_ranges) {
    using OperationType = ttml::metal::ops::sdpa_fw::device::SDPAForwardDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .return_intermediates = return_intermediates,
        .mask_type = mask_type,
        .dropout_probability = dropout_probability,
        .has_gate = gate.has_value(),
        .program_config = program_config,
        .key_tile_ranges = key_tile_ranges};
    auto tensor_args = OperationType::tensor_args_t{
        .query = query_tensor,
        .key = key_tensor,
        .value = value_tensor,
        .mask = mask,
        .preallocated_intermediate = preallocated_intermediate,
        .preallocated_output = preallocated_output,
        .gate = gate,
    };
    // With more items per core than the runtime arguments hold, visit every key tile: the mask gives the same output.
    if (!key_tile_ranges.empty() && !ttml::metal::ops::sdpa_fw::device::SDPAForwardProgramFactory::fits_tile_ranges(
                                        operation_attributes, tensor_args)) {
        operation_attributes.key_tile_ranges.clear();
    }

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
