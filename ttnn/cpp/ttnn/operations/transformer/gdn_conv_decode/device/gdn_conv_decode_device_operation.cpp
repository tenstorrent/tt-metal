// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_conv_decode_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

GdnConvDecodeDeviceOperation::program_factory_t GdnConvDecodeDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return GdnConvDecodeProgramFactory{};
}

void GdnConvDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& in) {
    using namespace tt::constants;
    auto check = [](const Tensor& t, const char* name) {
        TT_FATAL(t.buffer() != nullptr, "gdn_conv_decode: {} must be on device", name);
        TT_FATAL(t.layout() == Layout::TILE, "gdn_conv_decode: {} must be TILE layout", name);
        TT_FATAL(t.dtype() == DataType::BFLOAT16, "gdn_conv_decode: {} must be BFLOAT16", name);
        TT_FATAL(!t.memory_config().is_sharded(), "gdn_conv_decode: {} must be interleaved", name);
        TT_FATAL(t.logical_shape().rank() == 3, "gdn_conv_decode: {} must have rank 3", name);
    };
    check(in.x, "x");
    const auto& xs = in.x.logical_shape();
    const uint32_t B = xs[1], C = xs[2];
    TT_FATAL(xs[0] == 1, "gdn_conv_decode: x must be [1, B, C], got {}", xs);
    TT_FATAL(B <= TILE_HEIGHT, "gdn_conv_decode: at most {} users (one tile row), got {}", TILE_HEIGHT, B);
    TT_FATAL(C % TILE_WIDTH == 0, "gdn_conv_decode: C ({}) must be a multiple of {}", C, TILE_WIDTH);

    const size_t K = in.window.size();
    TT_FATAL(K >= 2, "gdn_conv_decode: the window needs at least 2 taps, got {}", K);
    TT_FATAL(in.weights.size() == K, "gdn_conv_decode: {} weight taps for {} window taps", in.weights.size(), K);
    for (size_t j = 0; j < K; j++) {
        check(in.window[j], "window tap");
        check(in.weights[j], "weight tap");
        TT_FATAL(
            in.window[j].logical_shape() == xs,
            "gdn_conv_decode: window tap {} shape {} must match x {}",
            j,
            in.window[j].logical_shape(),
            xs);
        TT_FATAL(
            in.weights[j].logical_shape() == ttnn::Shape({1, 1, C}),
            "gdn_conv_decode: weight tap {} must be [1, 1, {}], got {}",
            j,
            C,
            in.weights[j].logical_shape());
        // The kernels address every tap through tap 0's accessor args, so the taps must sit in the same memory.
        TT_FATAL(
            in.window[j].memory_config() == in.window[0].memory_config(),
            "gdn_conv_decode: every window tap must have tap 0's memory config");
        TT_FATAL(
            in.weights[j].memory_config() == in.weights[0].memory_config(),
            "gdn_conv_decode: every weight tap must have tap 0's memory config");
    }
    if (in.mask.has_value()) {
        check(*in.mask, "mask");
        TT_FATAL(
            in.mask->logical_shape() == ttnn::Shape({1, B, 1}),
            "gdn_conv_decode: mask must be [1, B, 1], got {}",
            in.mask->logical_shape());
    }
}

GdnConvDecodeDeviceOperation::spec_return_value_t GdnConvDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return TensorSpec(
        in.x.logical_shape(), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), attrs.output_mem_config));
}

GdnConvDecodeDeviceOperation::tensor_return_value_t GdnConvDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return create_device_tensor(compute_output_specs(attrs, in), in.x.device());
}

Tensor gdn_conv_decode(
    const Tensor& x,
    const std::vector<Tensor>& window,
    const std::vector<Tensor>& weights,
    const std::optional<Tensor>& mask,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    using OperationType = GdnConvDecodeDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{.output_mem_config = output_mem_config};
    auto tensor_args = OperationType::tensor_args_t{.x = x, .window = window, .weights = weights, .mask = mask};
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
