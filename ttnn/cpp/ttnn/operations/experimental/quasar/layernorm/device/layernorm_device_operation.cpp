// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "layernorm_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile.hpp>

#include "ttnn/device_operation.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::prim::qsr {

namespace {
// True when the padded shape is the logical shape with only the last two dims rounded up to whole tiles.
bool layernorm_is_minimally_tile_padded(const Tensor& t) {
    const auto& logical = t.logical_shape();
    const auto& padded = t.padded_shape();
    const auto& tile = t.tensor_spec().tile();
    // A rank-1 TILE tensor carries an implicit tile-height dim: logical [W] pads to [tile_h, round_up(W)].
    if (logical.rank() == 1) {
        return padded.rank() == 2 && padded[0] == tile.get_height() &&
               padded[1] == tt::round_up(logical[0], tile.get_width());
    }
    if (logical.rank() != padded.rank()) {
        return false;
    }
    for (int d = 0; d < static_cast<int>(logical.rank()); ++d) {
        uint32_t expected = logical[d];
        if (d == static_cast<int>(logical.rank()) - 1) {
            expected = tt::round_up(expected, tile.get_width());
        } else if (d == static_cast<int>(logical.rank()) - 2) {
            expected = tt::round_up(expected, tile.get_height());
        }
        if (padded[d] != expected) {
            return false;
        }
    }
    return true;
}
}  // namespace

LayerNormDeviceOperation::program_factory_t LayerNormDeviceOperation::select_program_factory(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& /*tensor_args*/) {
    return LayerNormWelfordProgramFactory{};
}

void LayerNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.input;
    const auto& b = tensor_args.residual_input_tensor;
    const auto& gamma = tensor_args.weight;
    const auto& beta = tensor_args.bias;
    // layer_norm and rms_norm share this validator: the messages name the op that was called.
    const bool rms = operation_attributes.norm_type == ttnn::prim::LayerNormType::RMSNORM;
    const char* const op = rms ? "rms_norm" : "layer_norm";

    // Scope of this port: interleaved TILE input, standard Welford.
    TT_FATAL(
        std::holds_alternative<ttnn::prim::LayerNormDefaultProgramConfig>(operation_attributes.program_config),
        "Quasar {} only supports LayerNormDefaultProgramConfig (interleaved, non-sharded).",
        op);
    // rms_norm has no Welford / non-Welford choice: its statistics are a sum of squares either way.
    TT_FATAL(
        rms || std::get<ttnn::prim::LayerNormDefaultProgramConfig>(operation_attributes.program_config).use_welford,
        "Quasar {} only implements the Welford path; set use_welford=True.",
        op);
    TT_FATAL(!a.is_sharded(), "Quasar {} does not support sharded input.", op);
    TT_FATAL(!operation_attributes.output_mem_config.is_sharded(), "Quasar {} does not support sharded output.", op);
    TT_FATAL(a.layout() == Layout::TILE, "Input tensor must have TILE layout, got: {}", a.layout());
    // The factory derives the tile-row count from the padded width, so an empty input has no valid geometry.
    TT_FATAL(
        a.logical_volume() > 0, "Quasar {} does not support empty tensors (logical shape {})", op, a.logical_shape());
    // BFLOAT16 only: Quasar has no BFLOAT8_B, and the pass-1 transpose_tile cannot unpack fp32 to DEST
    // (tt-llk#1559), so FLOAT32 input is not supported yet.
    TT_FATAL(a.dtype() == DataType::BFLOAT16, "Quasar {}: input must be BFLOAT16, got: {}", op, a.dtype());
    TT_FATAL(a.storage_type() == StorageType::DEVICE, "Operands to layernorm need to be on device!");
    TT_FATAL(a.buffer() != nullptr, "Operands to layernorm need to be allocated in buffers on device!");
    TT_FATAL(
        a.tensor_spec().tile() == Tile{},
        "Quasar {} requires standard 32x32 tiles, got {}x{}",
        op,
        a.tensor_spec().tile().get_height(),
        a.tensor_spec().tile().get_width());
    // The kernel masks only the last tile of a row (W % 32) and the factory schedules every physical tile, so
    // the padded shape must be the logical shape rounded up to whole tiles and nothing more.
    TT_FATAL(
        layernorm_is_minimally_tile_padded(a),
        "Quasar {} does not support padding beyond the last logical tile (logical {}, padded {})",
        op,
        a.logical_shape(),
        a.padded_shape());

    // Scope of the current kernels: no residual add yet, and no reciprocal LUT (the Welford LLK calculates
    // in-line), so a recip_tensor would be silently ignored.
    TT_FATAL(!b.has_value(), "Quasar {} does not support residual_input_tensor yet.", op);
    TT_FATAL(
        !tensor_args.recip_tensor.has_value(),
        "Quasar {} does not support recip_tensor (the kernels use no reciprocal table).",
        op);

    // TILE-layout, standard-tile gamma/beta that cover the input row.
    for (const auto* affine : {&gamma, &beta}) {
        if (!affine->has_value()) {
            continue;
        }
        const auto& t = affine->value();
        TT_FATAL(t.layout() == Layout::TILE, "Quasar {} requires TILE-layout gamma/beta, got: {}", op, t.layout());
        // Only bf16 affine tiles are validated (fp32 would take the untested UnpackToSrc path; integer formats
        // reach the FPU as garbage).
        TT_FATAL(t.dtype() == DataType::BFLOAT16, "Quasar {}: gamma/beta must be BFLOAT16, got: {}", op, t.dtype());
        TT_FATAL(t.buffer() != nullptr, "Operands to layernorm need to be allocated in buffers on device!");
        TT_FATAL(a.device() == t.device(), "Input and gamma/beta tensors must be on same device");
        TT_FATAL(
            t.tensor_spec().tile() == Tile{},
            "Quasar {} requires standard 32x32 gamma/beta tiles, got {}x{}",
            op,
            t.tensor_spec().tile().get_height(),
            t.tensor_spec().tile().get_width());
        TT_FATAL(
            t.padded_shape()[-1] == a.padded_shape()[-1] && t.logical_shape()[-1] >= a.logical_shape()[-1],
            "gamma/beta padded width ({}) must match the input padded width ({}) and the logical width ({}) must "
            "cover the input logical width ({})",
            t.padded_shape()[-1],
            a.padded_shape()[-1],
            t.logical_shape()[-1],
            a.logical_shape()[-1]);
    }
    if (gamma.has_value() && beta.has_value()) {
        TT_FATAL(gamma->layout() == beta->layout(), "Gamma and beta must have the same layout!");
    }
}

TensorSpec LayerNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Keep the input's page config and alignment: the factory schedules the input's physical tiles.
    const auto& input = tensor_args.input;
    const auto& in_layout = input.tensor_spec().tensor_layout();
    return TensorSpec(
        input.logical_shape(),
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            operation_attributes.dtype.value_or(input.dtype()),
            in_layout.get_page_config(),
            operation_attributes.output_mem_config,
            in_layout.get_alignment()));
}

Tensor LayerNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

Tensor layer_norm(
    const Tensor& input_tensor,
    float epsilon,
    const std::optional<const Tensor>& weight,
    const std::optional<const Tensor>& bias,
    const std::optional<const Tensor>& residual_input_tensor,
    const MemoryConfig& output_mem_config,
    const ttnn::prim::LayerNormProgramConfig& program_config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<const Tensor>& recip_tensor,
    const std::optional<DataType>& dtype,
    const ThreadPlan& threads,
    ttnn::prim::LayerNormType norm_type) {
    return ttnn::device_operation::launch<LayerNormDeviceOperation>(
        LayerNormParams{
            .eps = epsilon,
            .output_mem_config = output_mem_config,
            .program_config = program_config,
            .compute_kernel_config = compute_kernel_config,
            .dtype = dtype,
            .threads = threads,
            .norm_type = norm_type,
        },
        LayerNormInputs{
            .input = input_tensor,
            .residual_input_tensor = residual_input_tensor,
            .weight = weight,
            .bias = bias,
            .recip_tensor = recip_tensor,
        });
}

}  // namespace ttnn::prim::qsr
