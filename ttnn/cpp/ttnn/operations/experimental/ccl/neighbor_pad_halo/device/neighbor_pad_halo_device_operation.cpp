// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_halo_device_operation.hpp"
#include "neighbor_pad_halo_device_operation_types.hpp"
#include "neighbor_pad_halo_program_factory.hpp"

#include <array>
#include <cstdint>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

void NpHaloDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& input_shape = input_tensor.logical_shape();

    TT_FATAL(
        input_shape.size() == 5,
        "NpHalo: Activation tensor must have 5 dimensions (BTHWC). got {}",
        input_shape.size());
    TT_FATAL(input_tensor.layout() == Layout::ROW_MAJOR, "NpHalo: Activation tensor must be row-major.");
    TT_FATAL(
        input_tensor.dtype() == DataType::BFLOAT16 || input_tensor.dtype() == DataType::FLOAT32,
        "NpHalo: Activation tensor must be bfloat16 or float32. got {}",
        input_tensor.dtype());

    TT_FATAL(
        args.padding_mode == "zeros" || args.padding_mode == "replicate",
        "NpHalo: Padding mode must be zeros or replicate. got {}",
        args.padding_mode);

    TT_FATAL(args.np_padding_h > 0, "NpHalo: np_padding_h must be > 0 (H-halo must be needed).");

    // Only the 2D (H+W) compact-buffer path is implemented (the deployed VAE always pads both H and W).
    TT_FATAL(args.np_pad_dim2.has_value(), "NpHalo: requires 2D padding (H+W); np_pad_dim2 must be set.");
    TT_FATAL(args.np_num_links > 0, "NpHalo: np_num_links must be > 0");
    TT_FATAL(args.np_pad2_num_links > 0, "NpHalo: np_pad2_num_links must be > 0");

    // The halo_buffer is pre-allocated by the caller and written in place
    const auto& halo_buffer = tensor_args.halo_buffer;
    TT_FATAL(
        halo_buffer.dtype() == input_tensor.dtype(),
        "NpHalo: halo_buffer dtype ({}) must match input dtype ({}).",
        halo_buffer.dtype(),
        input_tensor.dtype());

    const auto& padded_shape = input_tensor.padded_shape();
    constexpr uint32_t np_dim = 2;  // BTHWC
    uint32_t outer_dim_size = 1;
    for (size_t d = 0; d < np_dim; d++) {
        outer_dim_size *= padded_shape[d];
    }
    uint32_t w_dev = 1;
    for (size_t d = np_dim + 1; d < padded_shape.size() - 1; d++) {
        w_dev *= padded_shape[d];
    }
    uint32_t h_dev = padded_shape[np_dim];
    if (args.input_pad_h > 0 || args.input_pad_w > 0) {
        w_dev -= 2 * args.input_pad_w;
        h_dev -= 2 * args.input_pad_h;
    }
    const uint64_t h_total = h_dev + (2 * static_cast<uint64_t>(args.np_padding_h));
    const uint64_t required_pages = static_cast<uint64_t>(outer_dim_size) *
                                    ((2 * static_cast<uint64_t>(args.np_padding_h) * w_dev) +
                                     (static_cast<uint64_t>(args.np_pad2_left + args.np_pad2_right) * h_total));
    TT_FATAL(
        halo_buffer.mesh_buffer().num_pages() >= required_pages,
        "NpHalo: halo_buffer holds {} pages but the [Htop|Hbot|Wleft|Wright] sections need {} (outer={}, H_dev={}, "
        "W_dev={}, pH={}, pad2_left={}, pad2_right={}).",
        halo_buffer.mesh_buffer().num_pages(),
        required_pages,
        outer_dim_size,
        h_dev,
        w_dev,
        args.np_padding_h,
        args.np_pad2_left,
        args.np_pad2_right);
    TT_FATAL(
        halo_buffer.mesh_buffer().aligned_page_size() == input_tensor.mesh_buffer().aligned_page_size(),
        "NpHalo: halo_buffer page size ({} B) must match the input's ({} B); the exchange moves whole sticks.",
        halo_buffer.mesh_buffer().aligned_page_size(),
        input_tensor.mesh_buffer().aligned_page_size());
}

TensorSpec NpHaloDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // Fused padded-output mode returns the padded buffer; compact mode returns the compact halo buffer.
    if (args.output_padded) {
        return tensor_args.padded_output.value().tensor_spec();
    }
    return tensor_args.halo_buffer.tensor_spec();
}

Tensor NpHaloDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (args.output_padded) {
        return tensor_args.padded_output.value();
    }
    return tensor_args.halo_buffer;
}

ttsl::hash::hash_t NpHaloDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    operation::Hash hash = operation::hash_operation<NpHaloDeviceOperation>(
        args,
        input_tensor.dtype(),
        input_tensor.memory_config(),
        input_tensor.logical_shape(),
        tensor_args.halo_buffer.tensor_spec(),
        args.output_padded ? tensor_args.padded_output : std::nullopt);
    return hash;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor neighbor_pad_halo(
    const Tensor& input,
    const Tensor& halo_buffer,
    const ttnn::experimental::prim::NpHaloParams& params,
    const std::optional<Tensor>& padded_output) {
    using OperationType = ttnn::experimental::prim::NpHaloDeviceOperation;

    auto tensor_args =
        OperationType::tensor_args_t{.input_tensor = input, .halo_buffer = halo_buffer, .padded_output = padded_output};

    return ttnn::device_operation::launch<OperationType>(params, tensor_args);
}

}  // namespace ttnn::prim
