// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_wo_device_operation.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/device_operation_detail.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek::mla {

void MatmulWODeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    TT_FATAL(
        tensor_args.input_tensor.logical_shape().rank() >= 2,
        "Input tensor must be at least rank 2, got {}",
        tensor_args.input_tensor.logical_shape().rank());
}

MatmulWODeviceOperation::spec_return_value_t MatmulWODeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // Use the output tensor's spec since it's passed in with the correct sharded memory config
    const auto& output_tensor = tensor_args.output_tensor;
    return output_tensor.tensor_spec();
}

MatmulWODeviceOperation::tensor_return_value_t MatmulWODeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    const auto& output_tensor = tensor_args.output_tensor;
    TT_FATAL(output_tensor.is_sharded(), "matmul_wo output tensor must be sharded on the collector cores");

    // The partials are allocated per call like the outputs, so they hold L1 only while the op runs. A command list
    // would replay their address after they are freed.
    ttnn::device_operation::detail::throw_if_recording_command_list("matmul_wo (per-call L1 partials tensor)");
    const auto& output_shard_spec = output_tensor.shard_spec().value();
    const uint32_t num_collectors = output_shard_spec.grid.num_cores();
    const auto& tile = output_tensor.tensor_spec().tile();
    const uint32_t tile_height = tile.get_height();
    const uint32_t tile_width = tile.get_width();
    const uint32_t partials_shard_width = kPartialTilesPerCollector * tile_width;
    const tt::tt_metal::ShardSpec partials_shard_spec(
        output_shard_spec.grid, {tile_height, partials_shard_width}, output_shard_spec.orientation);
    const tt::tt_metal::TensorSpec partials_spec(
        ttnn::Shape({tile_height, num_collectors * partials_shard_width}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16,
            tt::tt_metal::PageConfig(Layout::TILE, tile),
            tt::tt_metal::MemoryConfig(
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1, partials_shard_spec)));
    return {output_tensor, create_device_tensor(partials_spec, output_tensor.device())};
}

std::tuple<MatmulWODeviceOperation::operation_attributes_t, MatmulWODeviceOperation::tensor_args_t>
MatmulWODeviceOperation::invoke(
    const Tensor& input_tensor, const Tensor& w_tensor, const Tensor& output_tensor, uint32_t layer_id) {
    return {
        operation_attributes_t{.layer_id = layer_id},
        tensor_args_t{.input_tensor = input_tensor, .w_tensor = w_tensor, .output_tensor = output_tensor}};
}

}  // namespace ttnn::operations::experimental::deepseek::mla

namespace ttnn::prim {

ttnn::Tensor matmul_wo(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& w_tensor,
    const ttnn::Tensor& output_tensor,
    uint32_t layer_id) {
    using OperationType = ttnn::operations::experimental::deepseek::mla::MatmulWODeviceOperation;
    auto operation_attributes = OperationType::operation_attributes_t{.layer_id = layer_id};
    auto tensor_args = OperationType::tensor_args_t{
        .input_tensor = input_tensor, .w_tensor = w_tensor, .output_tensor = output_tensor};
    return std::get<0>(ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args));
}

}  // namespace ttnn::prim
