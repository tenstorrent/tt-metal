// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "residual_mix_device_operation.hpp"

#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

ttsl::hash::hash_t ResidualMixDeviceOperation::compute_program_hash(
    const operation_attributes_t& a, const tensor_args_t& in) {
    return tt::tt_metal::operation::hash_operation<ResidualMixDeviceOperation>(
        a.second.has_value(), a.read.has_value(), a.memory, in);
}

void ResidualMixDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& a, const tensor_args_t& in) {
    const auto check = [&](const Tensor& tensor, uint32_t planes) {
        const auto& shape = tensor.logical_shape();
        TT_FATAL(
            tensor.storage_type() == StorageType::DEVICE && tensor.device() == in.streams.device() &&
                tensor.dtype() == DataType::BFLOAT16 && tensor.layout() == Layout::TILE &&
                tensor.tensor_spec().tile() == Tile() &&
                (tensor.memory_config() == ttnn::DRAM_MEMORY_CONFIG ||
                 tensor.memory_config() == ttnn::L1_MEMORY_CONFIG),
            "residual_mix: expected tiled BF16 in interleaved DRAM or L1 on the same device");
        TT_FATAL(
            shape.rank() == 4 && shape[0] == 1 && shape[1] == planes && shape[2] > 0 && shape[3] > 0 &&
                shape == tensor.padded_shape() && shape[2] == in.streams.logical_shape()[2] &&
                shape[3] == in.streams.logical_shape()[3],
            "residual_mix: expected unpadded [1, {}, T, D] with matching T and D",
            planes);
    };
    check(in.streams, 3);
    TT_FATAL(in.streams.device()->arch() == tt::ARCH::BLACKHOLE, "residual_mix requires Blackhole");
    TT_FATAL(!a.read || in.update, "residual_mix: read_coefficients requires an update");
    if (in.update) {
        TT_FATAL(a.second.has_value(), "residual_mix: second_coefficients required for an update");
        check(*in.update, 1);
    }
    TT_FATAL(
        a.memory == ttnn::DRAM_MEMORY_CONFIG || a.memory == ttnn::L1_MEMORY_CONFIG,
        "residual_mix: expected interleaved DRAM or L1 output");
}

ResidualMixDeviceOperation::spec_return_value_t ResidualMixDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& in) {
    auto shape = in.streams.logical_shape();
    shape[1] = in.update ? 3 : 1;
    spec_return_value_t specs(
        a.second && !in.update ? 2 : 1,
        TensorSpec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), a.memory)));
    if (a.read) {
        shape[1] = 1;
        specs.emplace_back(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG));
    }
    return specs;
}

ResidualMixOutputs ResidualMixDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& in) {
    ResidualMixOutputs outputs;
    const auto specs = compute_output_specs(a, in);
    outputs.reserve(specs.size());
    for (const auto& spec : specs) {
        outputs.push_back(create_device_tensor(spec, in.streams.device(), in.streams.tensor_topology()));
    }
    return outputs;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<Tensor> residual_mix(
    const experimental::prim::ResidualMixParams& params, const experimental::prim::ResidualMixInputs& inputs) {
    return ttnn::device_operation::launch<ttnn::experimental::prim::ResidualMixDeviceOperation>(params, inputs);
}

}  // namespace ttnn::prim
